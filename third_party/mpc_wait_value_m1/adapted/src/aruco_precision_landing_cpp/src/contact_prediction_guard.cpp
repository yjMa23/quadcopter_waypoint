// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_prediction_guard.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
bool clock_valid(ContactPredictionClock c)
{
  return c == ContactPredictionClock::kSynthetic || c == ContactPredictionClock::kRos;
}
bool nonnegative(double v) {return std::isfinite(v) && v >= 0.0;}
bool positive(double v) {return std::isfinite(v) && v > 0.0;}
bool unit(const Eigen::Quaterniond & q)
{
  return q.coeffs().allFinite() && std::isfinite(q.norm()) &&
         std::abs(q.norm() - 1.0) <= 64.0 * std::numeric_limits<double>::epsilon();
}
bool envelope_valid(const ContactMotionEnvelope & m)
{
  return nonnegative(m.speed_mps) && nonnegative(m.acceleration_mps2) &&
         nonnegative(m.angular_speed_radps) && nonnegative(m.angular_acceleration_radps2);
}
// p相对冻结B，但twist已经是NED惯性量；不做额外UAV速度补偿。
bool convert(
  const ContactPredictionPacket & packet, const ContactPredictionPoint & point,
  TerminalDeckNode * deck, ContactRigidBodyErrorBounds * error)
{
  *deck = TerminalDeckNode{};
  const auto & m = point.mean;
  const auto & b = point.error;
  if (!m.position_ned_m.allFinite() || !m.velocity_ned_mps.allFinite() ||
    !m.acceleration_ned_mps2.allFinite() || !unit(m.orientation_deck_to_ned) ||
    !m.angular_velocity_ned_radps.allFinite() || !m.angular_acceleration_ned_radps2.allFinite() ||
    point.required_channels != 0x0f || !nonnegative(b.position_ned_m) ||
    !nonnegative(b.velocity_ned_mps) || !nonnegative(b.orientation_rad) ||
    b.orientation_rad > kPi || !nonnegative(b.angular_velocity_ned_radps))
  {
    return false;
  }
  deck->position_ned_m = m.position_ned_m;
  error->position_m = b.position_ned_m;
  if (packet.position_frame == ContactPredictionFrame::kFrozenUavBodyOriginNed) {
    deck->position_ned_m += packet.frozen_origin.position_body_origin_ned_m;
    error->position_m += packet.frozen_origin.position_error_m;
  }
  deck->velocity_ned_mps = m.velocity_ned_mps;
  deck->orientation_deck_up_to_ned = m.orientation_deck_to_ned;
  deck->angular_velocity_deck_radps =
    m.orientation_deck_to_ned.toRotationMatrix().transpose() * m.angular_velocity_ned_radps;
  error->velocity_mps = b.velocity_ned_mps;
  error->orientation_rad = b.orientation_rad;
  // NED角速度误差转成各自deck坐标数值误差，必须包含姿态球转动mean omega的项。
  error->angular_velocity_radps = b.angular_velocity_ned_radps +
    2.0 * std::sin(0.5 * b.orientation_rad) * m.angular_velocity_ned_radps.norm();
  return nonnegative(error->position_m) && nonnegative(error->angular_velocity_radps) &&
         TerminalNominalModel::validate_deck_node(*deck) &&
         packet.deck_motion.speed_mps >= m.velocity_ned_mps.norm() + error->velocity_mps &&
         packet.deck_motion.acceleration_mps2 >= m.acceleration_ned_mps2.norm() &&
         packet.deck_motion.angular_speed_radps >=
         deck->angular_velocity_deck_radps.norm() + error->angular_velocity_radps &&
         packet.deck_motion.angular_acceleration_radps2 >= m.angular_acceleration_ned_radps2.norm();
}
ContactPredictionUseResult failed(ContactPredictionStatus status, const std::string & reason)
{
  ContactPredictionUseResult r; r.status = status; r.reason = reason; return r;
}
}  // namespace

ContactPredictionGuard::ContactPredictionGuard(
  std::uint64_t epoch, ContactPredictionClock clock, ContactPredictionPurpose purpose,
  std::string expected_derived_proof_sha256, ContactOfflinePredictionValidator offline_validator)
: purpose_(purpose), expected_derived_proof_sha256_(std::move(expected_derived_proof_sha256)),
  offline_validator_(std::move(offline_validator))
{
  if (purpose != ContactPredictionPurpose::kOfflineKnownSynthetic &&
    purpose != ContactPredictionPurpose::kRuntime &&
    !contact_prediction_uses_simulation_source(purpose))
  {
    throw std::invalid_argument("invalid contact prediction purpose");
  }
  const bool bounded = purpose == ContactPredictionPurpose::kOfflineObservedBounded;
  if ((bounded && (clock != ContactPredictionClock::kSynthetic ||
    !expected_derived_proof_sha256_.empty() || !offline_validator_)) ||
    (!bounded && static_cast<bool>(offline_validator_)))
  {
    throw std::invalid_argument("bounded offline source requires its own dynamic receipt validator");
  }
  if (!bounded && ((contact_prediction_uses_simulation_source(purpose) &&
    (clock != ContactPredictionClock::kSynthetic ||
    !registered_simulation_derived_proof(expected_derived_proof_sha256_))) ||
    (!contact_prediction_uses_simulation_source(purpose) &&
    !expected_derived_proof_sha256_.empty())))
  {
    throw std::invalid_argument("unregistered simulation derived proof or purpose/clock mismatch");
  }
  reset(epoch, clock);
}

bool ContactPredictionGuard::mean_matches_deck_node(
  const ContactPredictionPoint & point, const TerminalDeckNode & node,
  ContactPredictionPurpose purpose)
{
  const auto & mean = point.mean;
  const auto & q = node.orientation_deck_up_to_ned;
  if (mean.position_ned_m != node.position_ned_m || mean.velocity_ned_mps != node.velocity_ned_mps ||
    (!(mean.orientation_deck_to_ned.coeffs() == q.coeffs()) &&
    !(mean.orientation_deck_to_ned.coeffs() == -q.coeffs()))) {return false;}
  if (contact_prediction_uses_simulation_source(purpose)) {
    // 同一mean和同一逆变换保持精确身份，避免要求R*R^T在浮点数中逐bit为I。
    const Eigen::Vector3d deck_omega =
      mean.orientation_deck_to_ned.toRotationMatrix().transpose() * mean.angular_velocity_ned_radps;
    return deck_omega == node.angular_velocity_deck_radps;
  }
  return purpose == ContactPredictionPurpose::kOfflineKnownSynthetic &&
         mean.angular_velocity_ned_radps == q.toRotationMatrix() * node.angular_velocity_deck_radps;
}

void ContactPredictionGuard::reset(std::uint64_t epoch, ContactPredictionClock clock)
{
  if (epoch == 0 || !clock_valid(clock)) {throw std::invalid_argument("invalid prediction epoch/clock");}
  if (generation_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("prediction generation exhausted");
  }
  epoch_ = epoch; clock_ = clock; ++generation_;
  highest_seen_sequence_ = 0; last_now_s_ = 0.0; clock_fault_ = false; packet_.reset();
}

ContactPredictionStatus ContactPredictionGuard::reject(
  ContactPredictionStatus status, const std::string & reason, std::string * output_reason,
  bool clock_fault)
{
  packet_.reset(); clock_fault_ = clock_fault_ || clock_fault;
  if (output_reason != nullptr) {*output_reason = reason;}
  return status;
}

ContactPredictionStatus ContactPredictionGuard::ingest(
  const ContactPredictionPacket & p, double now, std::string * reason)
{
  // 任何失败（包括后续copy异常）均不能继续消费上一帧有效预测。
  packet_.reset();
  if (clock_fault_) {return reject(ContactPredictionStatus::kClockFault, "clock fault latched", reason);}
  if (!positive(now) || now < last_now_s_) {
    return reject(ContactPredictionStatus::kClockFault, "invalid/regressed ingest clock", reason, true);
  }
  last_now_s_ = now;
  if (p.epoch != epoch_ || p.clock != clock_ || !positive(p.observation_time_s) ||
    !positive(p.origin_time_s) || !positive(p.publish_time_s) || !positive(p.receive_time_s) ||
    p.observation_time_s > p.origin_time_s || p.origin_time_s > p.publish_time_s ||
    p.publish_time_s > p.receive_time_s || p.receive_time_s > now)
  {
    return reject(ContactPredictionStatus::kClockFault, "epoch/domain/future/order mismatch", reason, true);
  }
  if (p.sequence == 0 || p.sequence <= highest_seen_sequence_) {
    return reject(ContactPredictionStatus::kSequenceRegression, "prediction sequence not increasing", reason);
  }
  highest_seen_sequence_ = p.sequence;
  if (!p.prediction_valid) {return reject(ContactPredictionStatus::kInvalidInput, "prediction invalid", reason);}
  if (p.tail_or_ood) {return reject(ContactPredictionStatus::kTailOrOod, "prediction tail/OOD", reason);}
  if (p.position_frame != ContactPredictionFrame::kLocalNed &&
    p.position_frame != ContactPredictionFrame::kFrozenUavBodyOriginNed)
  {
    return reject(ContactPredictionStatus::kInvalidInput, "position frame missing/unsupported", reason);
  }
  if (p.position_frame == ContactPredictionFrame::kFrozenUavBodyOriginNed &&
    (!p.frozen_origin.valid || !p.frozen_origin.position_body_origin_ned_m.allFinite() ||
    !nonnegative(p.frozen_origin.position_error_m) || p.frozen_origin.sample_time_s != p.origin_time_s ||
    p.frozen_origin.epoch != epoch_ || p.frozen_origin.clock != clock_))
  {
    return reject(ContactPredictionStatus::kInvalidInput, "frozen B origin snapshot invalid/mismatched", reason);
  }
  if (!nonnegative(p.maximum_observation_age_s) || !nonnegative(p.maximum_transport_age_s) ||
    !envelope_valid(p.deck_motion) || p.points.empty() || p.points.size() > kMaximumPoints ||
    p.artifact_id.empty() || p.artifact_sha256.size() != 64 ||
    p.artifact_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
  {
    return reject(ContactPredictionStatus::kInvalidInput, "invalid age/envelope/points/artifact identity", reason);
  }
  for (std::size_t k = 0; k < p.points.size(); ++k) {
    const double t = p.points[k].mean.relative_time_s;
    TerminalDeckNode deck; ContactRigidBodyErrorBounds bounds;
    if (!nonnegative(t) || !positive(p.origin_time_s + t) ||
      (k > 0 && p.origin_time_s + t <= p.origin_time_s + p.points[k - 1].mean.relative_time_s) ||
      (k == 0 && t != 0.0) ||
      (k > 0 && t <= p.points[k - 1].mean.relative_time_s) ||
      !convert(p, p.points[k], &deck, &bounds))
    {
      return reject(ContactPredictionStatus::kInvalidInput, "point/time/channel/bound/envelope invalid", reason);
    }
  }
  if (purpose_ == ContactPredictionPurpose::kRuntime) {
    return reject(ContactPredictionStatus::kScopeNotQualified, "runtime joint/execution qualification is empty", reason);
  }
  if (purpose_ == ContactPredictionPurpose::kOfflineObservedBounded) {
    if (p.simulation_domain != ContactPredictionDomain::kCanonicalSimulationExactOdometry ||
      p.position_frame != ContactPredictionFrame::kLocalNed ||
      !p.simulation_qualification_sha256.empty() || !p.simulation_derived_proof_sha256.empty())
    {
      return reject(ContactPredictionStatus::kScopeNotQualified,
        "bounded offline source cannot reuse statistical proof or another input domain", reason);
    }
    std::string receipt_reason;
    try {
      if (!offline_validator_(p, &receipt_reason)) {
        return reject(ContactPredictionStatus::kScopeNotQualified,
          receipt_reason.empty() ? "current bounded source receipt rejected" : receipt_reason, reason);
      }
    } catch (const std::exception & error) {
      return reject(ContactPredictionStatus::kScopeNotQualified,
        std::string("bounded source receipt verification failed: ") + error.what(), reason);
    } catch (...) {
      return reject(ContactPredictionStatus::kScopeNotQualified,
        "bounded source receipt verification raised an unknown exception", reason);
    }
  } else if (contact_prediction_uses_simulation_source(purpose_)) {
    const bool singer = expected_derived_proof_sha256_ == kSingerJointDerivedProofSha256;
    const bool selected = expected_derived_proof_sha256_ == kSelectedProcessNoiseDerivedProofSha256;
    if ((singer || selected) && purpose_ != ContactPredictionPurpose::kOfflineSimulationJoint) {
      return reject(ContactPredictionStatus::kScopeNotQualified,
        "Singer source is qualified only for explicit offline joint consumption", reason);
    }
    // 每个统计源绑定独立四球下界；既有域和52mm门保持，不能交叉套用proof。
    const std::array<double, 4> floor = selected ?
      std::array<double, 4>{0.041574988864853495, 0.11989290353566628,
        0.017066594689297117, 0.04533633961407236} : singer ?
      std::array<double, 4>{0.04432600250407435, 0.10965282894929722,
        0.016400138622775583, 0.041489143510263525} :
      std::array<double, 4>{kSimulationJointMinimumPositionRadiusM, 0., 0., 0.};
    for (const auto & point : p.points) {
      if (point.error.position_ned_m < floor[0] || point.error.velocity_ned_mps < floor[1] ||
        point.error.orientation_rad < floor[2] || point.error.angular_velocity_ned_radps < floor[3]) {
        return reject(ContactPredictionStatus::kScopeNotQualified,
          "simulation position ball is below sealed proof floor", reason);
      }
    }
    if (p.simulation_domain != ContactPredictionDomain::kCanonicalSimulationExactOdometry ||
      p.artifact_sha256 != (selected ? kSelectedProcessNoiseArtifactSha256 : singer ? kSingerJointArtifactSha256 : kSimulationJointArtifactSha256) ||
      p.simulation_qualification_sha256 != (selected ? kSelectedProcessNoiseQualificationSha256 : singer ? kSingerJointQualificationSha256 : kSimulationJointQualificationSha256) ||
      p.simulation_derived_proof_sha256 != expected_derived_proof_sha256_ ||
      p.position_frame != ContactPredictionFrame::kLocalNed || p.clock != ContactPredictionClock::kSynthetic ||
      p.observation_time_s != p.origin_time_s || p.origin_time_s != p.publish_time_s ||
      p.publish_time_s != p.receive_time_s || p.maximum_observation_age_s != 0.0 || p.maximum_transport_age_s != 0.0 ||
      p.deck_motion.speed_mps != 2.0 || p.deck_motion.acceleration_mps2 != 5.0 ||
      p.deck_motion.angular_speed_radps != 3.0 || p.deck_motion.angular_acceleration_radps2 != 1.0 ||
      p.points.back().mean.relative_time_s > 1.0)
    {
      return reject(ContactPredictionStatus::kScopeNotQualified,
        "simulation domain/proof/age0/whole-motion identity mismatch", reason);
    }
  } else if (p.simulation_domain != ContactPredictionDomain::kUnknown ||
    !p.simulation_qualification_sha256.empty() || !p.simulation_derived_proof_sha256.empty() ||
    p.artifact_sha256 == kSimulationJointArtifactSha256 || p.artifact_sha256 == kSingerJointArtifactSha256 ||
    p.artifact_sha256 == kSelectedProcessNoiseArtifactSha256)
  {
    return reject(ContactPredictionStatus::kScopeNotQualified,
      "simulation statistical artifact cannot be relabeled deterministic", reason);
  }
  for (const auto & q : p.channels) {
    if (!positive(q.trusted_horizon_s) || q.scope == ContactPredictionScope::kNotCalibrated) {
      return reject(ContactPredictionStatus::kNotCalibrated, "required channel H=0/NOT_CALIBRATED", reason);
    }
    const bool simulation = contact_prediction_uses_simulation_source(purpose_);
    const auto expected_scope = purpose_ == ContactPredictionPurpose::kOfflineObservedBounded ?
      ContactPredictionScope::kOfflineBoundedContinuous : simulation ?
      ContactPredictionScope::kSimulationJointContinuous : ContactPredictionScope::kKnownSyntheticDeterministic;
    if (q.scope != expected_scope || (simulation && q.trusted_horizon_s > 1.0)) {
      return reject(ContactPredictionStatus::kScopeNotQualified, simulation ?
        "required channel is not simulation joint continuous or H exceeds proof" :
        "marginal/unknown scope is not deterministic joint set", reason);
    }
  }
  if (now - p.observation_time_s > p.maximum_observation_age_s ||
    now - p.origin_time_s > p.maximum_transport_age_s)
  {
    return reject(ContactPredictionStatus::kStale, "prediction observation/transport stale", reason);
  }
  packet_ = p;
  if (reason != nullptr) {reason->clear();}
  return ContactPredictionStatus::kAccepted;
}

ContactPredictionUseResult ContactPredictionGuard::prepare(const ContactPredictionUse & u)
{
  const auto fail = [this](ContactPredictionStatus status, const std::string & reason) {
      auto result = failed(status, reason); result.purpose = purpose_; return result;
    };
  if (clock_fault_) {return fail(ContactPredictionStatus::kClockFault, "clock fault latched");}
  if (!positive(u.now_s) || u.now_s < last_now_s_ || u.epoch != epoch_ || u.clock != clock_) {
    reject(ContactPredictionStatus::kClockFault, "request clock/epoch invalid or regressed", nullptr, true);
    return fail(ContactPredictionStatus::kClockFault, "request clock/epoch invalid or regressed");
  }
  last_now_s_ = u.now_s;
  if (!packet_) {return fail(ContactPredictionStatus::kNoPrediction, "no eligible immutable packet");}
  const auto & p = *packet_;
  if (u.expected_generation != generation_ || u.source_sequence != p.sequence) {
    return fail(ContactPredictionStatus::kPredictionChanged, "generation/source sequence mismatch");
  }
  if (!positive(u.execution_anchor_time_s) || !positive(u.interval_begin_s) || !positive(u.interval_end_s) ||
    u.interval_begin_s < u.now_s || u.interval_end_s < u.interval_begin_s ||
    !nonnegative(u.relative_clock_error_s) || !nonnegative(u.contact_time_error_s) ||
    u.execution.time_error_s != 0.0)
  {
    return fail(ContactPredictionStatus::kInvalidInput, "invalid interval/time radius or prefilled execution time error");
  }
  const double uncertainty = u.relative_clock_error_s + u.contact_time_error_s;
  const double age = u.now_s - p.observation_time_s + u.relative_clock_error_s;
  const double transport = u.now_s - p.origin_time_s + u.relative_clock_error_s;
  if (!std::isfinite(uncertainty) || !std::isfinite(age) || !std::isfinite(transport)) {
    return fail(ContactPredictionStatus::kInvalidInput, "time/age algebra overflow");
  }
  if (age > p.maximum_observation_age_s || transport > p.maximum_transport_age_s) {
    return fail(ContactPredictionStatus::kStale, "prediction stale at worst clock offset");
  }
  if (u.point_index >= p.points.size()) {
    return fail(ContactPredictionStatus::kCoverageMissing, "selected point missing");
  }
  double horizon = p.points.back().mean.relative_time_s;
  for (const auto & q : p.channels) {horizon = std::min(horizon, q.trusted_horizon_s);}
  const double lower = u.interval_begin_s - p.origin_time_s - uncertainty;
  const double upper = u.interval_end_s - p.origin_time_s + uncertainty;
  if (!std::isfinite(lower) || !std::isfinite(upper)) {
    return fail(ContactPredictionStatus::kInvalidInput, "horizon arithmetic overflow");
  }
  // 不用正tolerance延长H；误差支持必须完整落在所有required channel及实际points coverage内。
  if (lower < 0.0 || upper > horizon) {
    return fail(ContactPredictionStatus::kUntrustedHorizon, "full uncertain interval exceeds trusted coverage");
  }
  const double anchor = p.origin_time_s + p.points[u.point_index].mean.relative_time_s;
  const double mismatch = std::abs(u.execution_anchor_time_s - anchor);
  const double equality_budget = std::max(1e-10, 8.0 * std::numeric_limits<double>::epsilon() *
    std::max({1.0, std::abs(anchor), std::abs(u.execution_anchor_time_s)}));
  if (!std::isfinite(anchor) || !std::isfinite(mismatch) || mismatch > equality_budget) {
    return fail(ContactPredictionStatus::kAnchorMismatch, "execution and forecast anchor times mismatch");
  }
  ContactUncertaintyInput input = u.execution;
  if (!convert(p, p.points[u.point_index], &input.deck, &input.deck_error)) {
    return fail(ContactPredictionStatus::kInvalidInput, "immutable point conversion invalid");
  }
  // 原源先按完整统计球验收；名义对照仅去预测误差，不去执行/时间/运动误差。
  if (purpose_ == ContactPredictionPurpose::kOfflineObservedNominal) {
    input.deck_error = ContactRigidBodyErrorBounds{};
  }
  input.deck_motion = p.deck_motion;
  input.time_error_s = std::max(std::abs(u.interval_begin_s - anchor),
    std::abs(u.interval_end_s - anchor)) + uncertainty + mismatch;
  ContactUncertaintyResult margins = ContactUncertaintyTightening::evaluate(input);
  if (!margins.valid) {return fail(ContactPredictionStatus::kInvalidInput, "contact tube invalid: " + margins.failure_reason);}
  ContactPredictionUseResult r;
  r.purpose = purpose_;
  r.statistical_prediction_set_used = purpose_ == ContactPredictionPurpose::kOfflineSimulationJoint;
  r.status = ContactPredictionStatus::kAccepted; r.contact_input = input; r.margins = margins;
  r.epoch = epoch_; r.generation = generation_; r.source_sequence = p.sequence; r.point_index = u.point_index;
  return r;
}
}  // namespace aruco_precision_landing_cpp
