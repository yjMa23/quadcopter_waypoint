// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_terminal_candidate.hpp"
#ifdef CONTACT_CANDIDATE_RESERVATION
#include "aruco_precision_landing_cpp/contact_candidate_reservation.hpp"
#endif
#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <iterator>
#include <stdexcept>

namespace aruco_precision_landing_cpp
{
#ifdef CONTACT_ADJACENT_RESERVATION_TEST_CONTROL
// 仅原history诊断构建提供；普通构建始终采用当前预留策略。
extern bool contact_adjacent_reservation_repair_enabled_for_test;
extern bool contact_gap_floor_cold_scope_for_test;
#endif
namespace
{
bool nonnegative(double x) {return std::isfinite(x) && x >= 0;}
ContactPredictionPurpose offline_purpose(ContactPredictionPurpose purpose)
{
  if (purpose != ContactPredictionPurpose::kOfflineKnownSynthetic &&
    !contact_prediction_uses_simulation_source(purpose))
  {throw std::invalid_argument("candidate requires explicit offline prediction purpose");}
  return purpose;
}
double up(double x) {return std::nextafter(x, INFINITY);}
double add(double a, double b) {return a == 0 ? b : (b == 0 ? a : up(a + b));}
double mul(double a, double b) {return a == 0 || b == 0 ? 0 : up(a * b);}
double norm_up(const Eigen::Vector3d & v)
{
  double s = 0; for (int i = 0; i < 3; ++i) {s = add(s, mul(std::abs(v(i)), std::abs(v(i))));}
  return s == 0 ? 0 : up(std::sqrt(s));
}
bool state_same(const TerminalNominalState & a, const TerminalNominalState & b)
{
  return (TerminalNominalModel::pack_state(a).array() == TerminalNominalModel::pack_state(b).array()).all();
}
bool control_same(const TerminalNominalControl & a, const TerminalNominalControl & b)
{
  return (TerminalNominalModel::pack_control(a).array() == TerminalNominalModel::pack_control(b).array()).all();
}
bool parameters_same(const TerminalNominalParameters & a, const TerminalNominalParameters & b)
{
  return a.evidence == b.evidence &&
         (TerminalNominalModel::pack_parameters(a).array() == TerminalNominalModel::pack_parameters(b).array()).all();
}
bool packet_same(const ContactPredictionPacket & a, const ContactPredictionPacket & b)
{
  const auto & x = a.frozen_origin; const auto & y = b.frozen_origin;
  const auto & m = a.deck_motion; const auto & n = b.deck_motion;
  if (a.clock != b.clock || a.position_frame != b.position_frame || a.epoch != b.epoch || a.sequence != b.sequence ||
    a.observation_time_s != b.observation_time_s || a.origin_time_s != b.origin_time_s || a.publish_time_s != b.publish_time_s ||
    a.receive_time_s != b.receive_time_s || a.maximum_observation_age_s != b.maximum_observation_age_s ||
    a.maximum_transport_age_s != b.maximum_transport_age_s || a.artifact_id != b.artifact_id || a.artifact_sha256 != b.artifact_sha256 ||
    a.simulation_domain != b.simulation_domain || a.simulation_qualification_sha256 != b.simulation_qualification_sha256 ||
    a.simulation_derived_proof_sha256 != b.simulation_derived_proof_sha256 ||
    a.prediction_valid != b.prediction_valid || a.tail_or_ood != b.tail_or_ood || a.points.size() != b.points.size() ||
    x.position_body_origin_ned_m != y.position_body_origin_ned_m || x.position_error_m != y.position_error_m ||
    x.sample_time_s != y.sample_time_s || x.epoch != y.epoch || x.clock != y.clock || x.valid != y.valid ||
    m.speed_mps != n.speed_mps || m.acceleration_mps2 != n.acceleration_mps2 ||
    m.angular_speed_radps != n.angular_speed_radps || m.angular_acceleration_radps2 != n.angular_acceleration_radps2)
  {
    return false;
  }
  for (std::size_t k = 0; k < a.channels.size(); ++k) {
    if (a.channels[k].scope != b.channels[k].scope || a.channels[k].trusted_horizon_s != b.channels[k].trusted_horizon_s) {return false;}
  }
  for (std::size_t k = 0; k < a.points.size(); ++k) {
    const auto & p = a.points[k]; const auto & q = b.points[k]; const auto & u = p.mean; const auto & v = q.mean;
    if (p.required_channels != q.required_channels || u.relative_time_s != v.relative_time_s || u.trusted != v.trusted ||
      u.position_ned_m != v.position_ned_m || u.velocity_ned_mps != v.velocity_ned_mps || u.acceleration_ned_mps2 != v.acceleration_ned_mps2 ||
      u.orientation_deck_to_ned.coeffs() != v.orientation_deck_to_ned.coeffs() || u.angular_velocity_ned_radps != v.angular_velocity_ned_radps ||
      u.angular_acceleration_ned_radps2 != v.angular_acceleration_ned_radps2 || p.error.position_ned_m != q.error.position_ned_m ||
      p.error.velocity_ned_mps != q.error.velocity_ned_mps || p.error.orientation_rad != q.error.orientation_rad ||
      p.error.angular_velocity_ned_radps != q.error.angular_velocity_ned_radps)
    {
      return false;
    }
  }
  return true;
}
bool numeric_domain()
{
#ifdef __FAST_MATH__
  return false;
#endif
  return std::numeric_limits<double>::is_iec559 && std::fegetround() == FE_TONEAREST;
}
}  // namespace

ContactReachabilityResult ContactTerminalCandidate::screen(
  const ContactUncertaintyInput & a, const ContactUncertaintyInput & b, double tau)
{
  ContactReachabilityResult r;
  if (!numeric_domain() || !std::isfinite(tau) || tau <= 0 ||
    !TerminalNominalModel::validate_state(a.state) || !TerminalNominalModel::validate_parameters(a.parameters) ||
    !parameters_same(a.parameters, b.parameters) || !b.deck.position_ned_m.allFinite() ||
    !nonnegative(a.uav.position_m) || !nonnegative(a.uav.velocity_mps) ||
    !nonnegative(b.deck_error.position_m) || !nonnegative(b.deck_motion.speed_mps) || !nonnegative(b.time_error_s))
  {
    r.reason = "invalid reachability state/geometry/time/ball/numeric domain"; return r;
  }
  const auto & p = a.parameters; const double dt = add(tau, b.time_error_s);
  const double acceleration = add(p.gravity_mps2, up(TerminalNominalModel::kThrustMaxN / p.mass_kg));
  double lever = 0;
  for (const auto & foot : p.support_points_body_m) {
    // subtraction也用long-double上界，避免杆臂抵消令半径不足。
    Eigen::Vector3d d;
    for (int i = 0; i < 3; ++i) {
      d(i) = up(static_cast<double>(std::abs(static_cast<long double>(foot(i)) - p.r_bg_body_m(i))));
    }
    lever = std::max(lever, norm_up(d));
  }
  const double capture = add(norm_up({p.deck_half_length_x_m, p.deck_half_width_y_m, .01}), lever);
  double radius = add(a.uav.position_m, mul(a.uav.velocity_mps, dt));
  radius = add(radius, mul(norm_up(a.state.velocity_com_ned_mps), b.time_error_s));
  radius = add(radius, mul(mul(acceleration, mul(dt, dt)), .5));
  radius = add(add(add(radius, capture), b.deck_error.position_m), mul(b.deck_motion.speed_mps, b.time_error_s));
  long double squared = 0;
  for (int i = 0; i < 3; ++i) {
    const long double d = static_cast<long double>(b.deck.position_ned_m(i)) -
      (static_cast<long double>(a.state.position_com_ned_m(i)) + static_cast<long double>(a.state.velocity_com_ned_mps(i)) * tau);
    squared += d * d;
  }
  const double distance = std::nextafter(static_cast<double>(std::sqrt(squared)), -INFINITY);
  const double budget = add(1e-9, mul(2e-12, std::abs(distance)));
  const double separation = std::nextafter(distance - radius - budget, -INFINITY);
  if (!std::isfinite(radius) || !std::isfinite(distance) || !std::isfinite(separation)) {
    r.reason = "reachability arithmetic overflow"; return r;
  }
  r.valid = true; r.not_excluded = separation <= 0; r.distance_lower_m = distance;
  r.radius_upper_m = radius; r.separation_lower_m = separation; return r;
}

ContactVerticalReachabilityResult ContactTerminalCandidate::screen_vertical(
  const ContactUncertaintyInput & a, const ContactUncertaintyInput & b, int steps,double terminal_thrust_upper_n)
{
  ContactVerticalReachabilityResult r;
  if (!numeric_domain() || steps < 1 || steps > 20 || !std::isfinite(terminal_thrust_upper_n) ||
    terminal_thrust_upper_n < 0 || terminal_thrust_upper_n > TerminalNominalModel::kThrustMaxN ||
    !TerminalNominalModel::validate_state(a.state) || !TerminalNominalModel::validate_parameters(a.parameters) ||
    !parameters_same(a.parameters, b.parameters) || !TerminalNominalModel::validate_deck_node(b.deck) ||
    !TerminalNominalModel::validate_control(a.previous_control) || !nonnegative(a.previous_thrust_error_n) ||
    !nonnegative(a.previous_rate_error_radps) ||
    a.previous_control.collective_thrust_n < 0 || a.previous_control.collective_thrust_n > TerminalNominalModel::kThrustMaxN ||
    !nonnegative(a.uav.position_m) || !nonnegative(a.uav.velocity_mps) || !nonnegative(a.uav.orientation_rad) ||
    !nonnegative(b.deck_error.position_m) || !nonnegative(b.deck_error.velocity_mps) ||
    !nonnegative(b.deck_error.orientation_rad) || !nonnegative(b.deck_error.angular_velocity_radps) ||
    !nonnegative(b.time_error_s))
  {r.reason = "invalid vertical capture state/geometry/ball/numeric domain"; return r;}
  r.valid = true;
  const long double dt = TerminalNominalModel::kNominalDtS, h = steps * dt;
  const auto q = a.state.orientation_body_frd_to_ned.normalized();
  const long double tilt = 2 * std::atan2(std::hypot(q.x(), q.y()), std::hypot(q.w(), q.z()));
  // Bound the actual FRD rate over each sampled update, starting at its observed error ball.
  // When the rate loop can saturate, the upright-only exclusion proof is inapplicable.
  constexpr long double thrust_max = TerminalNominalModel::kThrustMaxN;
  constexpr long double thrust_slew = .1L * thrust_max;
  constexpr long double rate_max[3]{6.,6.,4.}, gain[3]{12.,12.,8.};
  std::array<long double, 3> rate{};
  const auto inertia = a.parameters.inertia_com_body_kgm2.diagonal();
  for (int i = 0; i < 3; ++i) {
    rate[i] = std::abs(a.state.body_rate_frd_radps[i]) + a.uav.angular_velocity_radps;
  }
  std::array<long double, 20> angle_upper{};
  long double angle = tilt + a.uav.orientation_rad;
  for (int stage = 0; stage < steps; ++stage) {
    for (int tick = 0; tick < 5; ++tick) {
      auto next = rate;
      long double mid_squared = 0.;
      for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const long double command = std::min(rate_max[i] + 1.e-7L,
          std::abs(static_cast<long double>(a.previous_control.body_rate_sp_frd_radps[i])) +
          a.previous_rate_error_radps + (stage + 1) * (.1L * rate_max[i] + 1.e-7L));
        const long double torque = inertia[i] * gain[i] * (rate[i] + command) +
          std::abs(inertia[j] - inertia[k]) * rate[j] * rate[k];
        if (torque >= .01L - 1.e-12L) {
          r.reason = "saturation outside upright vertical exclusion proof"; return r;
        }
        next[i] = (1.L - .01L * gain[i]) * rate[i] + .01L * gain[i] * command + 1.e-8L;
        mid_squared += std::pow(std::max(rate[i], next[i]), 2);
      }
      angle += .01L * std::sqrt(mid_squared) + 1.e-8L;
      rate = next;
    }
    angle_upper[stage] = angle;
  }
  if (b.time_error_s != 0 || angle > 1.0L) {
    r.reason = "vertical capture bound outside zero-time-ball upright sampled-wrench domain"; return r;
  }
  const auto & p = a.parameters;
  const auto & centroid = p.support_points_body_m.front();
  const long double lever = norm_up(centroid - p.r_bg_body_m);
  const long double horizontal = std::hypot(p.r_dc_deck_m.x(), p.r_dc_deck_m.y()) +
    .15L + norm_up(centroid - p.r_bc_body_m);
  const Eigen::Matrix3d rd = b.deck.orientation_deck_up_to_ned.normalized().toRotationMatrix();
  const long double deck_tilt = std::atan2(std::hypot(rd(2, 0), rd(2, 1)), std::abs(rd(2, 2)));
  const long double sideways = std::sin(std::min(std::acos(-1.0L) / 2,
    deck_tilt + b.deck_error.orientation_rad));
  const long double omega = norm_up(b.deck.angular_velocity_deck_radps) + b.deck_error.angular_velocity_radps;
  const long double low = p.gravity_mps2 - thrust_max / p.mass_kg, high = p.gravity_mps2;
  // 外扩原1e-8动力学残差及每步wire容差；不是放宽原候选或物理验收门。
  const long double arithmetic = 1e-9L + 2e-12L * (1 + std::abs(a.state.position_com_ned_m.z()) +
    std::abs(b.deck.position_ned_m.z()) + horizontal + lever);
  const long double velocity_allowance = steps * 1e-8L + std::max(std::abs(low), high) * steps * 1e-10L + arithmetic;
  const long double position_allowance = steps * (1 + h) * 1e-8L +
    (norm_up(a.state.velocity_com_ned_mps) + std::max(std::abs(low), high) * h) * steps * 1e-10L +
    16e-8L * (horizontal + lever) + arithmetic;
  const long double required = b.deck.position_ned_m.z() - b.deck_error.position_m -
    horizontal * sideways - .01L - lever - position_allowance;
  const long double terminal_v = b.deck.velocity_ned_mps.z() + b.deck_error.velocity_mps +
    .15L * sideways + .05L + omega * (horizontal + lever) + .20L * lever + velocity_allowance;
  const long double v_min = a.state.velocity_com_ned_mps.z() - a.uav.velocity_mps;
  const long double v0 = std::min(static_cast<long double>(a.state.velocity_com_ned_mps.z()) +
    a.uav.velocity_mps, terminal_v - low * h);
  long double velocity_separation = v_min + low * h - terminal_v;
  long double reachable = a.state.position_com_ned_m.z() + a.uav.position_m + h * v0 + low * h * h / 2;
  long double budget = std::max(0.0L, terminal_v - v0 - low * h);
  // Five held-wrench acceleration samples 进一步独立放松；按早时刻分配速度预算给位置最大的LP顶点。
  constexpr long double fractions[5] = {.1L, .3L, .5L, .7L, .9L};
  constexpr long double weights[5] = {.2L, .2L, .2L, .2L, .2L};
  for (int stage = 0; stage < steps; ++stage) {
    for (int k = 0; k < 5; ++k) {
      const long double extra = std::min(budget, dt * weights[k] * (high - low));
      reachable += (h - (stage + fractions[k]) * dt) * extra; budget -= extra;
    }
  }
  reachable += position_allowance;
  long double free_position = static_cast<long double>(a.state.position_com_ned_m.z()) + a.uav.position_m +
    h * (static_cast<long double>(a.state.velocity_com_ned_mps.z()) + a.uav.velocity_mps);
  for (int stage = 0; stage < steps; ++stage) {
    // 原slew/memory容差及四元数残差只外扩必要集合，不改变候选验收门。
    const long double thrust = std::max(0.0L, static_cast<long double>(a.previous_control.collective_thrust_n) -
      a.previous_thrust_error_n - (stage + 1) * (thrust_slew + 4e-8L));
    const long double angle = angle_upper[stage];
    const long double acceleration = high - thrust * std::nextafter(std::cos(angle), -INFINITY) / p.mass_kg;
    free_position += dt * (h - (stage + .5L) * dt) * acceleration;
  }
  free_position += position_allowance;
  std::array<long double, 20> stage_low{}, stage_high{};
  long double velocity_base = 0, position_base = 0;
  for (int stage = 0; stage < steps; ++stage) {
    const long double change = (stage + 1) * (thrust_slew + 4e-8L);
    const long double minimum = std::max(0.0L,
      static_cast<long double>(a.previous_control.collective_thrust_n) - a.previous_thrust_error_n - change);
    const long double maximum = std::min({thrust_max,
      static_cast<long double>(a.previous_control.collective_thrust_n) + a.previous_thrust_error_n + change,
      static_cast<long double>(terminal_thrust_upper_n) + (2.L * thrust_max * 1e-8L) + (steps - 1 - stage) * (thrust_slew + 4e-8L)});
    stage_low[stage] = high - maximum / p.mass_kg;
    stage_high[stage] = high - minimum * std::nextafter(std::cos(angle_upper[stage]), -INFINITY) / p.mass_kg;
    velocity_base += dt * stage_low[stage];
    position_base += dt * (h - (stage + .5L) * dt) * stage_low[stage];
  }
  velocity_separation = std::max(velocity_separation, v_min + velocity_base - terminal_v);
  const long double stage_v0 = std::min(static_cast<long double>(a.state.velocity_com_ned_mps.z()) +
    a.uav.velocity_mps, terminal_v - velocity_base);
  long double stage_reachable = a.state.position_com_ned_m.z() + a.uav.position_m +
    h * stage_v0 + position_base;
  long double stage_budget = std::max(0.0L, terminal_v - stage_v0 - velocity_base);
  // 丢弃跨步耦合的必要LP；早采样单位速度带来的位移最大，不能当实际控制序列。
  for (int stage = 0; stage < steps; ++stage) {
    for (int k = 0; k < 5; ++k) {
      const long double extra = std::min(stage_budget,
        dt * weights[k] * (stage_high[stage] - stage_low[stage]));
      stage_reachable += (h - (stage + fractions[k]) * dt) * extra; stage_budget -= extra;
    }
  }
  stage_reachable += position_allowance;
  // 保留跨步推力slew：末速度的非负乘子给位置对偶，正负推力系数用原slew配对。
  constexpr long double thrust_epsilon = thrust_max * 1e-8L, slew = thrust_slew + 4e-8L;
  std::array<long double, 20> thrust_low{}, thrust_high{}, cosine{};
  for (int k = 0; k < steps; ++k) {
    const long double previous = a.previous_control.collective_thrust_n + thrust_epsilon;
    thrust_low[k] = std::max(0.0L, previous - a.previous_thrust_error_n - (k + 1) * slew);
    thrust_high[k] = std::min({thrust_max + 2 * thrust_epsilon,
      previous + a.previous_thrust_error_n + (k + 1) * slew,
      static_cast<long double>(terminal_thrust_upper_n) + 2 * thrust_epsilon + (steps - 1 - k) * slew});
    if (thrust_low[k] > thrust_high[k]) {
      r = {};r.reason = "terminal thrust and held-control slew intersection empty";return r;
    }
    cosine[k] = std::nextafter(std::cos(angle_upper[k]), -INFINITY);
  }
  long double coupled_reachable = stage_reachable;
  for (int grid = 0; grid <= 4 * steps; ++grid) {
    const long double lambda = grid * dt / 4;
    std::array<long double, 20> coefficient{};
    long double offset = 0, support = 0, magnitude = 0;
    for (int stage = 0; stage < steps; ++stage) {
      for (int k = 0; k < 5; ++k) {
        const long double weight = dt * weights[k] * (h - (stage + fractions[k]) * dt - lambda);
        const long double constant = weight * (high + (weight >= 0 ? thrust_epsilon / p.mass_kg : 0));
        offset += constant; magnitude += std::abs(constant);
        coefficient[stage] -= weight * (weight >= 0 ? cosine[stage] : 1) / p.mass_kg;
      }
      const long double term = coefficient[stage] *
        (coefficient[stage] >= 0 ? thrust_high[stage] : thrust_low[stage]);
      support += term; magnitude += std::abs(term);
    }
    for (int i = steps - 1; i >= 0; --i) {
      for (int j = i + 1; coefficient[i] < 0 && j < steps; ++j) {
        const long double saving = thrust_high[j] - thrust_low[i] - (j - i) * slew;
        if (coefficient[j] <= 0 || saving <= 0) {continue;}
        const long double paired = std::min(-coefficient[i], coefficient[j]);
        support -= paired * saving; magnitude += std::abs(paired * saving);
        coefficient[i] += paired; coefficient[j] -= paired;
      }
    }
    const long double base = a.state.position_com_ned_m.z() + a.uav.position_m + lambda * terminal_v +
      (h - lambda) * (static_cast<long double>(a.state.velocity_com_ned_mps.z()) + a.uav.velocity_mps);
    const long double bound = base + offset + support + position_allowance +
      1e-9L + 2e-12L * (1 + magnitude + std::abs(base));
    if (!std::isfinite(static_cast<double>(bound))) {
      r = {}; r.reason = "coupled vertical capture arithmetic overflow"; return r;
    }
    coupled_reachable = std::min(coupled_reachable, bound);
  }
  if (!std::isfinite(static_cast<double>(required)) || !std::isfinite(static_cast<double>(terminal_v)) ||
    !std::isfinite(static_cast<double>(reachable)) || !std::isfinite(static_cast<double>(free_position)) ||
    !std::isfinite(static_cast<double>(stage_reachable)) ||
    !std::isfinite(static_cast<double>(velocity_separation))) {
    r = {}; r.reason = "vertical capture arithmetic overflow"; return r;
  }
  reachable = std::min({reachable, free_position, stage_reachable, coupled_reachable});
  r.applicable = true;
  r.required_position_lower_m = std::nextafter(static_cast<double>(required), -INFINITY);
  r.terminal_velocity_upper_mps = up(static_cast<double>(terminal_v));
  r.velocity_separation_lower_mps = std::nextafter(static_cast<double>(velocity_separation), -INFINITY);
  if (velocity_separation <= 0) {
    r.reachable_position_upper_m = up(static_cast<double>(reachable));
    r.separation_lower_m = std::nextafter(r.required_position_lower_m - r.reachable_position_upper_m, -INFINITY);
  }
  r.not_excluded = !(r.velocity_separation_lower_mps > 0 || r.separation_lower_m > 0);
  r.reason = r.not_excluded ? "vertical capture relaxation not excluded" : "necessary vertical capture reachability excluded";
  return r;
}

ContactTerminalCandidate::ContactTerminalCandidate(std::uint64_t epoch,
  ContactPredictionPurpose purpose, std::string expected_derived_proof_sha256,
  ContactOfflinePredictionValidator offline_validator)
: purpose_(offline_purpose(purpose)), expected_derived_proof_sha256_(std::move(expected_derived_proof_sha256)),
  guard_(epoch, ContactPredictionClock::kSynthetic, purpose_, expected_derived_proof_sha256_,
    std::move(offline_validator)) {}
void ContactTerminalCandidate::clear() {witness_.reset(); solver_.reset();}
void ContactTerminalCandidate::reset(std::uint64_t epoch)
{
  guard_.reset(epoch, ContactPredictionClock::kSynthetic); clear(); diagnostics_.reset(); source_.reset(); highest_request_sequence_ = 0;
}

ContactTerminalEvaluation ContactTerminalCandidate::evaluate(
  const ContactTerminalCandidateInput & source, TerminalSolveDeadline deadline)
{
  auto donor = std::move(witness_);
  witness_.reset(); diagnostics_.reset(); const auto start = std::chrono::steady_clock::now();
  ContactTerminalEvaluation result;
  const auto reject = [&](ContactTerminalStatus status, const std::string & reason) {
      if (diagnostics_) {diagnostics_->candidate.reset();}
      clear(); result.status = status; result.reason = reason;
      result.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      return result;
    };
  const auto expired = [&]() {
      return deadline && terminal_solve_deadline_reached(deadline, std::chrono::steady_clock::now());
    };
  const char * const deadline_reason = "delayed adoption wall deadline reached";
  try {
    if (expired()) {return reject(ContactTerminalStatus::kSolverRejected, deadline_reason);}
    const auto in = source; const auto & req = in.request; const auto & seed = in.initial;
    const auto & packet = in.packet; const int n = TerminalNmpcSolver::active_horizon_steps(req);
    // 策略切换不继承另一策略的warm/donor lower；默认false保持原请求行为。
    if (terminal_thrust_release_ != in.require_terminal_thrust_release) {donor.reset();solver_.reset();}
    terminal_thrust_release_ = in.require_terminal_thrust_release;
    double terminal_thrust_upper=TerminalNominalModel::kThrustMaxN;
    std::string reason;
    const std::string estimated_contract = purpose_ == ContactPredictionPurpose::kOfflineObservedBounded ?
      TerminalSyntheticDeckTrajectory::kObservedBoundedPredictionContract :
      std::string("OFFLINE_SIMULATION_JOINT_DERIVED_ESTIMATED_NODES:") + expected_derived_proof_sha256_;
    if ((contact_prediction_uses_simulation_source(purpose_) &&
      (req.trajectory.known_synthetic || req.trajectory.prediction_contract != estimated_contract)) ||
      (purpose_ == ContactPredictionPurpose::kOfflineKnownSynthetic &&
      (!req.trajectory.known_synthetic || req.trajectory.prediction_contract != "EXACT_SYNTHETIC_NODES")))
    {return reject(ContactTerminalStatus::kInvalidInput, "trajectory contract differs from offline prediction purpose");}
    if (req.observed_clock_grid && purpose_ != ContactPredictionPurpose::kOfflineObservedBounded) {
      return reject(ContactTerminalStatus::kInvalidInput, "observed clock grid requires independently admitted bounded source");
    }
    if (in.use_delayed_validated_history &&
      (req.initial_node_index != 1 || !in.reserve_constraint_margins)) {
      return reject(ContactTerminalStatus::kInvalidInput, "delayed validated history requires offset1 and explicit reservation");
    }
    if (in.extrapolate_reservation_increments && !in.reserve_constraint_margins) {
      return reject(ContactTerminalStatus::kInvalidInput, "increment extrapolation requires explicit margin reservation");
    }
    if (in.require_terminal_thrust_release) {
      const double weight=req.parameters.mass_kg*req.parameters.gravity_mps2;
      if (!in.reserve_constraint_margins || purpose_ != ContactPredictionPurpose::kOfflineObservedBounded ||
        !std::isfinite(weight) || weight <= 0.) {
        return reject(ContactTerminalStatus::kInvalidInput,"terminal thrust release requires valid bounded-observed reservation");
      }
      terminal_thrust_upper=std::min(TerminalNominalModel::kThrustMaxN,weight);
    }
    if (in.use_fixed_step_validated_refinement && !in.reserve_constraint_margins) {
      return reject(ContactTerminalStatus::kInvalidInput, "fixed-step validated refinement requires explicit margin reservation");
    }
    if (in.use_cold_gap_reservation && (!in.reserve_constraint_margins ||
      (req.variant != TerminalNmpcVariant::kCenterRelative && req.variant != TerminalNmpcVariant::kZeroOrderHoldPrediction) || req.initial_node_index != 0)) {
      return reject(ContactTerminalStatus::kInvalidInput, "cold gap reservation requires explicit Center or held-prediction offset0 reservation");
    }
#ifndef CONTACT_CANDIDATE_RESERVATION
    if (in.extrapolate_reservation_increments || in.use_delayed_validated_history || in.use_fixed_step_validated_refinement || in.use_cold_gap_reservation || in.require_terminal_thrust_release) {
      return reject(ContactTerminalStatus::kInvalidInput, "increment extrapolation or delayed history requires reservation build");
    }
#endif
    if (!numeric_domain() || !req.fixed_terminal_time_s || req.request_sequence <= highest_request_sequence_ ||
      !TerminalNmpcSolver::validate_request(req, &reason) || seed.clock != ContactPredictionClock::kSynthetic ||
      packet.clock != seed.clock || packet.position_frame != ContactPredictionFrame::kLocalNed ||
      seed.epoch != req.expected_epoch || packet.epoch != req.expected_epoch ||
      seed.expected_generation != guard_.generation() || seed.source_sequence != packet.sequence || packet.artifact_id != req.trajectory.provenance ||
      packet.origin_time_s != req.trajectory.source_time_s || seed.now_s != req.request_time_s ||
      seed.execution_anchor_time_s != seed.now_s || seed.interval_begin_s != seed.now_s || seed.interval_end_s != seed.now_s ||
      !state_same(seed.execution.state, req.x0) || !control_same(seed.execution.previous_control, req.previous_control) ||
      !parameters_same(seed.execution.parameters, req.parameters) || !nonnegative(in.thrust_error_n) ||
      !nonnegative(in.rate_error_radps) || in.points.size() < 2 || in.points.size() > ContactPredictionGuard::kMaximumPoints ||
      in.points.front().point_index != seed.point_index || in.points.front().time_s != req.request_time_s ||
      in.points.back().time_s != *req.fixed_terminal_time_s)
    {
      return reject(ContactTerminalStatus::kInvalidInput, "request/source/initial identity invalid: " + reason);
    }
    highest_request_sequence_ = req.request_sequence;
    // 同一私有不可变source可支持多个候选请求；标签/hash相同不能代替payload逐值相等。
    if (!source_ || !packet_same(packet, *source_)) {
      source_.reset();
      if (guard_.ingest(packet, seed.now_s, &reason) != ContactPredictionStatus::kAccepted) {
        return reject(ContactTerminalStatus::kPredictionRejected, reason);
      }
      source_ = packet;
    }
    if (req.observed_clock_grid) {
      const auto & grid = *req.observed_clock_grid;
      const std::size_t first = static_cast<std::size_t>(req.initial_node_index) * 10;
      const std::size_t last = static_cast<std::size_t>(req.initial_node_index + n) * 10;
      if (packet.sequence != grid.source_tick + 1 || packet.points.size() != 201 ||
        !contact_observed_grid_start(grid, packet.origin_time_s, seed.now_s, req.initial_node_index) ||
        seed.point_index != first || in.points.size() != last - first + 1)
      {return reject(ContactTerminalStatus::kInvalidInput, "observed source/grid/suffix identity invalid");}
      for (std::size_t j = 0; j < packet.points.size(); ++j) {
        if (packet.points[j].mean.relative_time_s != static_cast<double>(j) / 200.0) {
          return reject(ContactTerminalStatus::kInvalidInput, "observed source dense grid changed");
        }
      }
      for (std::size_t k = 0; k < in.points.size(); ++k) {
        const auto & point = in.points[k]; const auto index = first + k;
        // Tc保留Window最初锁定的标量；其来源另由私有witness/Window及独立reader绑定。
        const bool time_valid = k + 1 == in.points.size() ? contact_observed_time_covered(
          packet.origin_time_s, packet.points[index].mean.relative_time_s, point.time_s) :
          contact_observed_grid_point(grid, packet.origin_time_s, index, point.time_s);
        if (point.point_index != index || !time_valid) {
          return reject(ContactTerminalStatus::kInvalidInput, "observed execution point is not covered by original dense index");
        }
      }
    }
    std::vector<double> times;
    for (int k = 0; k <= n; ++k) {
      const int source_node = k + req.initial_node_index;
      const double canonical = req.trajectory.epoch_origin_s + req.trajectory.node_times_s[source_node];
      const auto & node = req.trajectory.nodes[source_node];
      const auto point = req.observed_clock_grid ? std::find_if(in.points.begin(), in.points.end(),
        [source_node](const auto & p) {return p.point_index == static_cast<std::size_t>(source_node) * 10;}) :
        std::find_if(in.points.begin(), in.points.end(), [canonical](const auto & p) {return p.time_s == canonical;});
      const double t = point == in.points.end() ? canonical : point->time_s; times.push_back(t);
      if ((k == 0 && t != seed.now_s) || (k == n && t != *req.fixed_terminal_time_s) ||
        point == in.points.end() || point->point_index >= packet.points.size() ||
        !node.desired_contact_position_deck_m.isZero(0) || !node.desired_contact_velocity_deck_mps.isZero(0))
      {
        return reject(ContactTerminalStatus::kInvalidInput, "coarse time/reference not present in dense source");
      }
      const auto & mean = packet.points[point->point_index].mean;
      if (packet.origin_time_s + mean.relative_time_s != canonical ||
        !ContactPredictionGuard::mean_matches_deck_node(packet.points[point->point_index], node, purpose_))
      {
        return reject(ContactTerminalStatus::kInvalidInput, "coarse prediction mean differs from canonical source");
      }
      auto use = seed; use.point_index = point->point_index; use.execution_anchor_time_s = t;
      use.interval_begin_s = k == n ? in.terminal_interval_begin_s : t; use.interval_end_s = t;
      const auto prepared = guard_.prepare(use);
      if (!prepared.contact_input) {return reject(ContactTerminalStatus::kPredictionRejected, prepared.reason);}
      if (k == n) {
        // 固定姿态的deck位置球沿normal有±rho两个成员；gap幅宽2rho不能放入原[0,.01]。
        if (purpose_ == ContactPredictionPurpose::kOfflineSimulationJoint &&
          prepared.contact_input->deck_error.position_m > 0.005)
        {
          return reject(ContactTerminalStatus::kUnreachable, "ROBUST_GAP_NECESSARY_SET_EMPTY");
        }
        result.reachability = screen(seed.execution, *prepared.contact_input, t - seed.now_s);
        if (!result.reachability.valid) {return reject(ContactTerminalStatus::kInvalidInput, result.reachability.reason);}
        if (!result.reachability.not_excluded) {return reject(ContactTerminalStatus::kUnreachable, "necessary capture reachability excluded");}
        result.vertical_reachability = screen_vertical(seed.execution, *prepared.contact_input, n,terminal_thrust_upper);
        if (!result.vertical_reachability.valid) {return reject(ContactTerminalStatus::kInvalidInput, result.vertical_reachability.reason);}
        if (!result.vertical_reachability.not_excluded) {
          return reject(ContactTerminalStatus::kUnreachable, result.vertical_reachability.reason);
        }
      }
    }
    // 默认50ms仍每请求cold；显式策略只由原warm_eligible许可，失败迭代不保留。
    if (req.initial_node_index >= 1 && !in.use_delayed_validated_history) {solver_.reset();}
#ifdef CONTACT_CANDIDATE_RESERVATION
    TerminalConstraintLowerBounds lower;
    if (in.use_cold_gap_reservation) {
      bool retarget = true;
      bool respect_cold_scope = true;
#ifdef CONTACT_ADJACENT_RESERVATION_TEST_CONTROL
      retarget = contact_adjacent_reservation_repair_enabled_for_test;
      respect_cold_scope = contact_gap_floor_cold_scope_for_test;
#endif
      const auto seed_lower = ContactCandidateReservation::cold_gap_seed(req, packet, seed.execution, in.thrust_error_n, in.rate_error_radps);
      if (!seed_lower) {return reject(ContactTerminalStatus::kInvalidInput, "invalid noncertifying cold gap seed input");}
      // 当前seed始终重算；原warm_eligible自行决定合法相邻donor，不丢实际已验证history。
      lower = *seed_lower;
      if (req.variant == TerminalNmpcVariant::kZeroOrderHoldPrediction && donor &&
        donor->generation == guard_.generation() && donor->purpose == purpose_ &&
        donor->request.variant == req.variant && donor->request.initial_node_index == 0 &&
        donor->request.expected_epoch == req.expected_epoch &&
        donor->request.fixed_terminal_time_s == req.fixed_terminal_time_s &&
        donor->solve.active_steps == n + 1 &&
        donor->request.request_sequence + 1 == req.request_sequence &&
        donor->packet.sequence + 1 == packet.sequence &&
        std::abs(req.request_time_s - donor->request.request_time_s - TerminalNominalModel::kNominalDtS) <= 1e-10 &&
        donor->request.trajectory.provenance == req.trajectory.provenance &&
        donor->request.trajectory.prediction_contract == req.trajectory.prediction_contract &&
        donor->request.trajectory.epoch_origin_s == req.trajectory.epoch_origin_s &&
        parameters_same(donor->request.parameters, req.parameters) &&
        !donor->solve.attempts.empty() && donor->solve.attempts.back().constraint_lower_bounds)
      {
        // 只转移非认证lower，不植入donor控制；actual previous仍由原warm门检查。
        const auto & prior = *donor->solve.attempts.back().constraint_lower_bounds;
        if (retarget && !donor->solve.candidate) {
          return reject(ContactTerminalStatus::kInvalidInput, "adjacent reservation donor has no validated candidate");
        }
        for (int k = 0; k < n; ++k) {
          Eigen::Matrix<double, 39, 1> delta = Eigen::Matrix<double, 39, 1>::Zero();
          if (retarget) {
            const auto & z = donor->solve.candidate->z[k + 1];
            const auto & control = donor->solve.candidate->u[k + 1];
            Eigen::Matrix<double, 39, 1> old_margin, current_margin;
            if (!TerminalNominalModel::path_margins(z.state, z.previous_control, control,
                donor->request.trajectory.nodes.front(), req.parameters, &old_margin) ||
              !TerminalNominalModel::path_margins(z.state, z.previous_control, control,
                req.trajectory.nodes.front(), req.parameters, &current_margin))
            {return reject(ContactTerminalStatus::kInvalidInput, "adjacent reservation path frame conversion failed");}
            delta = current_margin - old_margin;
            if (!delta.allFinite()) {
              return reject(ContactTerminalStatus::kInvalidInput, "nonfinite adjacent reservation path frame difference");
            }
          }
          for (int j = 0; j < 39; ++j) {
            // 当前入口纯状态不可调整，不能从另一held参考继承额外下界。
            if (retarget && k == 0 && (j < 20 || j >= 36)) {continue;}
            const double translated = prior.path[k + 1][j] + delta[j];
            if (!std::isfinite(translated) || translated > 1e12) {
              return reject(ContactTerminalStatus::kInvalidInput, "adjacent reservation path lower outside numeric domain");
            }
            lower.path[k][j] = std::max(lower.path[k][j], std::max(0.0, translated));
          }
        }
        Eigen::Matrix<double, 42, 1> delta = Eigen::Matrix<double, 42, 1>::Zero();
        if (retarget) {
          const auto & z = donor->solve.candidate->z[n + 1];
          Eigen::Matrix<double, 42, 1> old_margin, current_margin;
          if (!TerminalNmpcSolver::variant_terminal_margins(z.state, z.previous_control,
              donor->request.trajectory.nodes.front(), req.parameters, req.variant, &old_margin) ||
            !TerminalNmpcSolver::variant_terminal_margins(z.state, z.previous_control,
              req.trajectory.nodes.front(), req.parameters, req.variant, &current_margin))
          {return reject(ContactTerminalStatus::kInvalidInput, "adjacent reservation terminal frame conversion failed");}
          delta = current_margin - old_margin;
          if (!delta.allFinite()) {
            return reject(ContactTerminalStatus::kInvalidInput, "nonfinite adjacent reservation terminal frame difference");
          }
        }
        for (int j = 0; j < 42; ++j) {
          const double translated = prior.terminal[j] + delta[j];
          if (!std::isfinite(translated) || translated > 1e12) {
            return reject(ContactTerminalStatus::kInvalidInput, "adjacent reservation terminal lower outside numeric domain");
          }
          lower.terminal[j] = std::max(lower.terminal[j], std::max(0.0, translated));
        }
      }
      if (retarget && req.variant == TerminalNmpcVariant::kZeroOrderHoldPrediction) {
        // 严格raw gap门不变；未来节点用既有正余量避开零面浮点符号退化。
        for (int foot = 0; foot < 1; ++foot) {
          // 原零预留分支不能被数值floor变成首次增量外推，制造比原gap上界更大的lower。
          if (respect_cold_scope && seed_lower->path[0][5 * foot] <= 0.0) {continue;}
          for (int k = 1; k < n; ++k) {
            lower.path[k][5 * foot] = std::max(lower.path[k][5 * foot], ContactCandidateReservation::kPositiveReserve);
          }
          lower.terminal[5 * foot] = std::max(lower.terminal[5 * foot], ContactCandidateReservation::kPositiveReserve);
        }
      }
    }
#endif
    // 同步评价期间直接积累诊断，最终只为私有witness复制一次，避免逐次深复制SQP矩阵。
    auto & solve = diagnostics_.emplace();
#ifdef CONTACT_CANDIDATE_RESERVATION
    // seed及相邻转写完成后再收紧原推力上界裕量，避免被赋值覆盖。
    if (in.require_terminal_thrust_release) {
      lower.path[n-1][21]=std::max(lower.path[n-1][21],std::max(0.,1.-terminal_thrust_upper/TerminalNominalModel::kThrustMaxN));
    }
    if (in.use_cold_gap_reservation || in.require_terminal_thrust_release) {
      const auto nonzero = [](double value) {return value != 0.0;};
      const bool seeded = std::any_of(lower.terminal.begin(), lower.terminal.end(), nonzero) ||
        std::any_of(lower.path.begin(), lower.path.end(), [&](const auto & row) {
          return std::any_of(row.begin(), row.end(), nonzero);});
      solve = seeded ? solver_.solve_with_lower_bounds(req, lower, false, in.use_fixed_step_nominal, deadline) :
        solver_.solve(req, in.use_fixed_step_nominal, deadline);
    } else
#endif
    {solve = solver_.solve(req, in.use_fixed_step_nominal, deadline);}
    if (expired()) {return reject(ContactTerminalStatus::kSolverRejected, deadline_reason);}
    if (!solve.solver_called || solve.semantic_status != TerminalSolveStatus::kValidatedCandidate || !solve.candidate ||
      !solve.raw_backend_status || *solve.raw_backend_status != 0 || solve.active_steps != n ||
      solve.fixed_terminal_time_s != req.fixed_terminal_time_s || solve.candidate->active_steps != n)
    {
      return reject(ContactTerminalStatus::kSolverRejected, "actual solve rejected: " + solve.failure_reason);
    }
    const auto validated = TerminalNmpcSolver::validate_candidate_evidence(
      req, *solve.candidate, *solve.raw_backend_status, solve.kkt_residual_max, solve.elapsed_s);
    if (!validated.candidate) {return reject(ContactTerminalStatus::kSolverRejected, "same-request revalidation rejected: " + validated.failure_reason);}
    ContactCandidateRolloutRequest roll; roll.initial = seed; roll.points = in.points;
    roll.terminal_interval_begin_s = in.terminal_interval_begin_s;
    for (int k = 0; k < n; ++k) {roll.holds.push_back({times[k + 1], solve.candidate->u[k], in.thrust_error_n, in.rate_error_radps});}
    auto rollout = ContactCandidateRollout::build(guard_, roll);
#ifdef CONTACT_CANDIDATE_RESERVATION
    for (int iteration = 0; iteration < ContactCandidateReservation::kMaximumRefinements &&
      in.reserve_constraint_margins &&
      rollout.plan && rollout.coverage.valid &&
      (!rollout.coverage.path_feasible || !rollout.coverage.terminal_feasible); ++iteration)
    {
      if (expired()) {return reject(ContactTerminalStatus::kSolverRejected, deadline_reason);}
      const auto next = ContactCandidateReservation::advance(req, *solve.candidate, rollout, lower,
        in.extrapolate_reservation_increments);
      if (!next) {break;}
      lower = *next;
      auto attempts = std::move(solve.attempts);
      const double backend_elapsed = solve.backend_elapsed_s;
      const double solve_elapsed = solve.elapsed_s;
      try {
        solve = solver_.solve_with_lower_bounds(req, lower,
          in.use_delayed_validated_history || in.use_fixed_step_validated_refinement, false, deadline);
      } catch (...) {
        solve.attempts = std::move(attempts); throw;
      }
      solve.backend_elapsed_s += backend_elapsed;
      solve.elapsed_s += solve_elapsed;
      for (auto & attempt : solve.attempts) {attempt.cumulative_request_elapsed_s += solve_elapsed;}
      // 新attempt随后整体替换，移动诊断矩阵可避免在完整调用预算内重复复制。
      attempts.insert(attempts.end(), std::make_move_iterator(solve.attempts.begin()),
        std::make_move_iterator(solve.attempts.end()));
      solve.attempts = std::move(attempts);
      if (expired()) {return reject(ContactTerminalStatus::kSolverRejected, deadline_reason);}
      if (!solve.candidate || TerminalNmpcSolver::exceeds_offline_development_deadline(
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count())) {
        return reject(ContactTerminalStatus::kSolverRejected, "reserved solve rejected: " + solve.failure_reason);
      }
      for (int k = 0; k < n; ++k) {roll.holds[k].control = solve.candidate->u[k];}
      rollout = ContactCandidateRollout::build(guard_, roll);
    }
#endif
    if (expired()) {return reject(ContactTerminalStatus::kSolverRejected, deadline_reason);}
    if (!rollout.plan || !rollout.coverage.valid || !rollout.coverage.path_feasible || !rollout.coverage.terminal_feasible) {
      return reject(ContactTerminalStatus::kCoverageRejected, "complete robust coverage rejected: " + rollout.coverage.reason +
        " path=" + std::to_string(rollout.coverage.path_lower.minCoeff()) +
        " terminal=" + std::to_string(rollout.coverage.terminal_lower.minCoeff()));
    }
    witness_ = ContactTerminalWitness{seed, req, packet, solve, std::move(rollout), guard_.generation(),
      *req.fixed_terminal_time_s, purpose_, purpose_ == ContactPredictionPurpose::kOfflineSimulationJoint};
    solve.candidate.reset();
    result.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (TerminalNmpcSolver::exceeds_offline_development_deadline(result.elapsed_s)) {
      return reject(ContactTerminalStatus::kSolverRejected, "whole candidate evaluation exceeds offline 1s development deadline");
    }
    if (expired()) {return reject(ContactTerminalStatus::kSolverRejected, deadline_reason);}
    result.status = ContactTerminalStatus::kBound; return result;
  } catch (const std::exception & e) {return reject(ContactTerminalStatus::kInvalidInput, std::string("candidate evaluation exception: ") + e.what());}
}

const ContactTerminalWitness * ContactTerminalCandidate::view(const ContactTerminalContext & c)
{
  if (!witness_) {return nullptr;}
  const auto & w = *witness_;
  const auto & a = c.initial; const auto & b = w.initial;
  const auto & x = a.execution; const auto & y = b.execution;
  const auto error_same = [](const ContactRigidBodyErrorBounds & u, const ContactRigidBodyErrorBounds & v) {
      return u.position_m == v.position_m && u.velocity_mps == v.velocity_mps &&
             u.orientation_rad == v.orientation_rad && u.angular_velocity_radps == v.angular_velocity_radps;
    };
  const auto motion_same = [](const ContactMotionEnvelope & u, const ContactMotionEnvelope & v) {
      return u.speed_mps == v.speed_mps && u.acceleration_mps2 == v.acceleration_mps2 &&
             u.angular_speed_radps == v.angular_speed_radps && u.angular_acceleration_radps2 == v.angular_acceleration_radps2;
    };
  if (!numeric_domain() || w.purpose != purpose_ ||
    w.statistical_prediction_set_used != (purpose_ == ContactPredictionPurpose::kOfflineSimulationJoint) ||
    c.request_sequence != w.request.request_sequence || a.clock != b.clock || a.epoch != b.epoch || a.expected_generation != w.generation ||
    a.source_sequence != b.source_sequence || a.point_index != b.point_index || a.now_s != b.now_s ||
    a.execution_anchor_time_s != b.execution_anchor_time_s || a.interval_begin_s != b.interval_begin_s || a.interval_end_s != b.interval_end_s ||
    a.relative_clock_error_s != b.relative_clock_error_s || a.contact_time_error_s != b.contact_time_error_s ||
    c.terminal_time_s != w.terminal_time_s || !state_same(x.state, y.state) || !control_same(x.previous_control, y.previous_control) ||
    !parameters_same(x.parameters, y.parameters) || !error_same(x.uav, y.uav) || !motion_same(x.uav_motion, y.uav_motion) ||
    x.previous_thrust_error_n != y.previous_thrust_error_n || x.previous_rate_error_radps != y.previous_rate_error_radps ||
    x.time_error_s != y.time_error_s || c.thrust_error_n != w.rollout.plan->cells.front().left.execution.thrust_error_n ||
    c.rate_error_radps != w.rollout.plan->cells.front().left.execution.rate_command_error_radps)
  {
    clear(); return nullptr;
  }
  return &*witness_;
}
}  // namespace aruco_precision_landing_cpp
