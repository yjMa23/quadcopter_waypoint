// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#include "aruco_precision_landing_cpp/terminal_synthetic_deck_trajectory.hpp"

#include <cmath>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kGridToleranceS = 1.0e-10;
constexpr double kMaximumSourceAgeS = 0.05;

void set_reason(std::string * reason, const std::string & value)
{
  if (reason != nullptr) {
    *reason = value;
  }
}

bool finite(double value)
{
  return std::isfinite(value);
}

Eigen::Quaterniond add_quaternion(
  const Eigen::Quaterniond & lhs, const Eigen::Quaterniond & rhs)
{
  return Eigen::Quaterniond{
    lhs.w() + rhs.w(),
    lhs.x() + rhs.x(),
    lhs.y() + rhs.y(),
    lhs.z() + rhs.z()};
}

Eigen::Quaterniond scaled_quaternion(const Eigen::Quaterniond & value, double scale)
{
  return Eigen::Quaterniond{
    value.w() * scale,
    value.x() * scale,
    value.y() * scale,
    value.z() * scale};
}

Eigen::Quaterniond x_rotation(double angle)
{
  const double half = 0.5 * angle;
  return Eigen::Quaterniond{std::cos(half), std::sin(half), 0.0, 0.0};
}

Eigen::Quaterniond y_rotation(double angle)
{
  const double half = 0.5 * angle;
  return Eigen::Quaterniond{std::cos(half), 0.0, std::sin(half), 0.0};
}

Eigen::Quaterniond x_rotation_derivative(double angle, double angle_rate)
{
  const double half = 0.5 * angle;
  return Eigen::Quaterniond{
    -0.5 * std::sin(half) * angle_rate,
    0.5 * std::cos(half) * angle_rate,
    0.0,
    0.0};
}

Eigen::Quaterniond y_rotation_derivative(double angle, double angle_rate)
{
  const double half = 0.5 * angle;
  return Eigen::Quaterniond{
    -0.5 * std::sin(half) * angle_rate,
    0.0,
    0.5 * std::cos(half) * angle_rate,
    0.0};
}

void attitude_and_body_rate(
  double roll, double roll_rate, double pitch, double pitch_rate,
  Eigen::Quaterniond * orientation, Eigen::Vector3d * omega_deck)
{
  const Eigen::Quaterniond q_level =
    TerminalSyntheticDeckTrajectory::level_deck_orientation();
  const Eigen::Quaterniond qx = x_rotation(roll);
  const Eigen::Quaterniond qy = y_rotation(pitch);
  const Eigen::Quaterniond qx_dot = x_rotation_derivative(roll, roll_rate);
  const Eigen::Quaterniond qy_dot = y_rotation_derivative(pitch, pitch_rate);

  Eigen::Quaterniond q = q_level * qx * qy;
  q.normalize();

  // qdot = q_level * (qxdot*qy + qx*qydot). 由
  // qdot=0.5*q⊗[0,omega_D^D] 反解 body-fixed omega，保证姿态/rate 同源。
  const Eigen::Quaterniond first = q_level * qx_dot * qy;
  const Eigen::Quaterniond second = q_level * qx * qy_dot;
  const Eigen::Quaterniond q_dot = add_quaternion(first, second);
  const Eigen::Quaterniond omega_q =
    scaled_quaternion(q.conjugate() * q_dot, 2.0);

  *orientation = q;
  *omega_deck = Eigen::Vector3d{omega_q.x(), omega_q.y(), omega_q.z()};
}

bool motion_uses_translation(TerminalSyntheticDeckMotion motion)
{
  return motion == TerminalSyntheticDeckMotion::kConstantTranslation ||
         motion == TerminalSyntheticDeckMotion::kCombined;
}

bool motion_uses_heave(TerminalSyntheticDeckMotion motion)
{
  return motion == TerminalSyntheticDeckMotion::kHeave ||
         motion == TerminalSyntheticDeckMotion::kCombined;
}

bool motion_uses_attitude(TerminalSyntheticDeckMotion motion)
{
  return motion == TerminalSyntheticDeckMotion::kRollPitch ||
         motion == TerminalSyntheticDeckMotion::kCombined;
}

TerminalDeckNode evaluate_node(
  const TerminalSyntheticDeckParameters & parameters, double time_s)
{
  TerminalDeckNode node;
  node.position_ned_m = parameters.origin_ned_m;
  node.velocity_ned_mps.setZero();

  if (motion_uses_translation(parameters.motion)) {
    node.position_ned_m += parameters.translation_velocity_ned_mps * time_s;
    node.velocity_ned_mps += parameters.translation_velocity_ned_mps;
  }

  if (motion_uses_heave(parameters.motion)) {
    const double phase =
      parameters.heave_angular_frequency_radps * time_s + parameters.heave_phase_rad;
    node.position_ned_m.z() += parameters.heave_amplitude_m * std::sin(phase);
    node.velocity_ned_mps.z() +=
      parameters.heave_amplitude_m * parameters.heave_angular_frequency_radps *
      std::cos(phase);
  }

  double roll = 0.0;
  double roll_rate = 0.0;
  double pitch = 0.0;
  double pitch_rate = 0.0;
  if (motion_uses_attitude(parameters.motion)) {
    const double roll_phase =
      parameters.roll_angular_frequency_radps * time_s + parameters.roll_phase_rad;
    const double pitch_phase =
      parameters.pitch_angular_frequency_radps * time_s + parameters.pitch_phase_rad;
    roll = parameters.roll_amplitude_rad * std::sin(roll_phase);
    roll_rate =
      parameters.roll_amplitude_rad * parameters.roll_angular_frequency_radps *
      std::cos(roll_phase);
    pitch = parameters.pitch_amplitude_rad * std::sin(pitch_phase);
    pitch_rate =
      parameters.pitch_amplitude_rad * parameters.pitch_angular_frequency_radps *
      std::cos(pitch_phase);
  }

  attitude_and_body_rate(
    roll, roll_rate, pitch, pitch_rate,
    &node.orientation_deck_up_to_ned, &node.angular_velocity_deck_radps);
  node.desired_contact_position_deck_m.setZero();
  node.desired_contact_velocity_deck_mps.setZero();
  return node;
}

}  // namespace

Eigen::Quaterniond TerminalSyntheticDeckTrajectory::level_deck_orientation()
{
  return Eigen::Quaterniond{0.0, 1.0, 0.0, 0.0};
}

SyntheticDeckTrajectory TerminalSyntheticDeckTrajectory::generate(
  const TerminalSyntheticDeckParameters & parameters,
  double t0_s,
  std::uint64_t epoch,
  double epoch_origin_s,
  const std::string & provenance)
{
  SyntheticDeckTrajectory trajectory;
  trajectory.epoch = epoch;
  trajectory.epoch_origin_s = epoch_origin_s;
  trajectory.source_time_s = epoch_origin_s + t0_s;
  trajectory.evaluation_time_s = epoch_origin_s + t0_s;
  trajectory.provenance = provenance;
  trajectory.prediction_contract = "EXACT_SYNTHETIC_NODES";
  trajectory.known_synthetic = true;
  trajectory.node_times_s.reserve(TerminalNominalModel::kNominalHorizonSteps + 1);
  trajectory.nodes.reserve(TerminalNominalModel::kNominalHorizonSteps + 1);

  for (int index = 0; index <= TerminalNominalModel::kNominalHorizonSteps; ++index) {
    const double time_s =
      t0_s + static_cast<double>(index) * TerminalNominalModel::kNominalDtS;
    trajectory.node_times_s.push_back(time_s);
    trajectory.nodes.push_back(evaluate_node(parameters, time_s));
  }
  return trajectory;
}

bool TerminalSyntheticDeckTrajectory::validate(
  const SyntheticDeckTrajectory & trajectory,
  std::uint64_t expected_epoch,
  std::string * reason)
{
  const std::size_t expected_count =
    static_cast<std::size_t>(TerminalNominalModel::kNominalHorizonSteps + 1);
  // A delayed constant-twist estimate can drive numerical coupling checks only.
  // ContactPredictionGuard separately rejects this source for certified task decisions.
  const bool numerical_only = !trajectory.known_synthetic &&
    trajectory.prediction_contract == "ISAAC089_CAUSAL_TWIST_NUMERICAL_ONLY";
  const bool estimated = !trajectory.known_synthetic &&
    (numerical_only || trajectory.prediction_contract == kSimulationJointPredictionContract ||
    trajectory.prediction_contract == kControllerDevelopmentPredictionContract ||
    trajectory.prediction_contract == kSingerJointPredictionContract ||
    trajectory.prediction_contract == kSelectedProcessNoisePredictionContract ||
    trajectory.prediction_contract == kObservedBoundedPredictionContract);
  if (!trajectory.known_synthetic && !estimated) {
    set_reason(reason, "known_synthetic must be true");
    return false;
  }
  if (trajectory.provenance.empty()) {
    set_reason(reason, "synthetic provenance must be non-empty");
    return false;
  }
  if (trajectory.prediction_contract != "EXACT_SYNTHETIC_NODES" && !estimated) {
    set_reason(reason, "prediction contract must be EXACT_SYNTHETIC_NODES");
    return false;
  }
  if (estimated && !numerical_only && trajectory.evaluation_time_s != trajectory.source_time_s) {
    set_reason(reason, "simulation estimated source must have exact age0");
    return false;
  }
  if (trajectory.epoch == 0 || expected_epoch == 0 || trajectory.epoch != expected_epoch) {
    set_reason(reason, "trajectory epoch is zero or mismatches request epoch");
    return false;
  }
  if (!finite(trajectory.epoch_origin_s) || trajectory.epoch_origin_s <= 0.0 ||
    !finite(trajectory.source_time_s) || trajectory.source_time_s < 0.0 ||
    !finite(trajectory.evaluation_time_s) || trajectory.evaluation_time_s < 0.0)
  {
    set_reason(reason, "trajectory timing metadata is invalid");
    return false;
  }
  if (trajectory.source_time_s > trajectory.evaluation_time_s + kGridToleranceS) {
    set_reason(reason, "trajectory source time is in the future");
    return false;
  }
  if (trajectory.evaluation_time_s - trajectory.source_time_s >
    kMaximumSourceAgeS + kGridToleranceS)
  {
    set_reason(reason, "trajectory source is stale");
    return false;
  }
  if (trajectory.node_times_s.size() != expected_count ||
    trajectory.nodes.size() != expected_count)
  {
    set_reason(reason, "trajectory must contain exactly N+1 nodes and times");
    return false;
  }

  const double expected_t0 = trajectory.evaluation_time_s - trajectory.epoch_origin_s;
  if (!finite(expected_t0) ||
    std::abs(trajectory.node_times_s.front() - expected_t0) > kGridToleranceS)
  {
    set_reason(reason, "first exact node does not match evaluation time and epoch origin");
    return false;
  }

  for (std::size_t index = 0; index < expected_count; ++index) {
    const double expected_time =
      expected_t0 + static_cast<double>(index) * TerminalNominalModel::kNominalDtS;
    if (!finite(trajectory.node_times_s[index]) ||
      std::abs(trajectory.node_times_s[index] - expected_time) > kGridToleranceS)
    {
      set_reason(reason, "synthetic node time grid is not exact dt=0.05");
      return false;
    }
    if (!TerminalNominalModel::validate_deck_node(trajectory.nodes[index], reason)) {
      return false;
    }
  }

  const double horizon =
    trajectory.node_times_s.back() - trajectory.node_times_s.front();
  if (std::abs(horizon - TerminalNominalModel::kNominalHorizonS) > kGridToleranceS) {
    set_reason(reason, "synthetic horizon must equal 1.0 s");
    return false;
  }
  return true;
}

}  // namespace aruco_precision_landing_cpp
