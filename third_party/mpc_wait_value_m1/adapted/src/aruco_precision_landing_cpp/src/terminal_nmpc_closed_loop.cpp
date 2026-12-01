// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#include "aruco_precision_landing_cpp/terminal_nmpc_closed_loop.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kInitialGapM = 0.03;
constexpr double kInitialApproachSpeedMps = 0.03;

Eigen::Matrix3d ideal_deck_to_body_rotation()
{
  Eigen::Matrix3d result = Eigen::Matrix3d::Identity();
  result(1, 1) = -1.0;
  result(2, 2) = -1.0;
  return result;
}

TerminalNominalState aligned_approach_state(
  const TerminalDeckNode & deck,
  const TerminalNominalParameters & model,
  double gap_m,
  double approach_speed_mps,
  TerminalNominalControl * previous_control)
{
  const Eigen::Matrix3d r_n_d = deck.orientation_deck_up_to_ned.toRotationMatrix();
  const Eigen::Matrix3d r_d_b = ideal_deck_to_body_rotation();
  const Eigen::Matrix3d r_n_b = r_n_d * r_d_b;
  Eigen::Quaterniond q_n_b(r_n_b);
  q_n_b.normalize();

  const Eigen::Vector3d omega_body =
    r_d_b.transpose() * deck.angular_velocity_deck_radps;
  const Eigen::Vector3d r_gc_body = model.r_bc_body_m - model.r_bg_body_m;
  const Eigen::Vector3d contact_position_n =
    deck.position_ned_m + r_n_d * Eigen::Vector3d{0.0, 0.0, gap_m};
  const Eigen::Vector3d contact_velocity_n =
    deck.velocity_ned_mps +
    r_n_d * Eigen::Vector3d{0.0, 0.0, -approach_speed_mps};

  TerminalNominalState state;
  state.orientation_body_frd_to_ned = q_n_b;
  state.position_com_ned_m = contact_position_n - r_n_b * r_gc_body;
  state.velocity_com_ned_mps =
    contact_velocity_n - r_n_b * omega_body.cross(r_gc_body);

  if (previous_control != nullptr) {
    previous_control->collective_thrust_n = model.mass_kg * model.gravity_mps2;
    previous_control->body_rate_sp_frd_radps = omega_body;
  }
  return state;
}

double percentile(std::vector<double> values, double probability)
{
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double position = probability * static_cast<double>(values.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
  const double alpha = position - static_cast<double>(lower);
  return values[lower] * (1.0 - alpha) + values[upper] * alpha;
}

double vector_norm_max(const Eigen::Vector3d & value)
{
  return value.norm();
}

void update_terminal_summary(
  TerminalOfflineEpisodeResult * result,
  const TerminalNominalState & state,
  const TerminalNominalControl & control,
  const TerminalDeckNode & deck,
  const TerminalNominalParameters & model)
{
  if (result == nullptr) {
    return;
  }
  const auto contact = TerminalNominalModel::contact_output(state, control, deck, model, 1.0);
  if (!contact.valid) {
    return;
  }
  result->actual_final_metrics_valid = true;
  result->terminal_horizontal_error_m =
    contact.output.position_error_deck_m.head<2>().norm();
  result->terminal_attitude_error_rad = contact.output.attitude_error_rad.norm();
  result->terminal_angular_rate_error_radps =
    contact.output.angular_rate_error_deck_radps.norm();

  double min_gap = std::numeric_limits<double>::infinity();
  double max_abs_normal = 0.0;
  double max_tangent = 0.0;
  for (const auto & support : contact.output.support_points) {
    min_gap = std::min(min_gap, support.signed_gap_m);
    max_abs_normal = std::max(max_abs_normal, std::abs(support.normal_relative_velocity_mps));
    max_tangent = std::max(
      max_tangent, support.tangential_relative_velocity_deck_mps.head<2>().norm());
  }
  result->terminal_normal_gap_m = min_gap;
  result->terminal_normal_speed_mps = max_abs_normal;
  result->terminal_tangential_speed_mps = max_tangent;
  result->minimum_raw_gap_m = std::min(result->minimum_raw_gap_m, min_gap);
  TerminalImpactOutput impact;
  if (TerminalNominalModel::impact_output(state, control, deck, model, &impact)) {
    result->max_impact_impulse_ns = std::max(result->max_impact_impulse_ns, impact.raw_normal_impulse_ns);
    result->max_impact_energy_j = std::max(result->max_impact_energy_j, impact.raw_incident_energy_j);
    result->max_separating_speed_mps = std::max(result->max_separating_speed_mps, impact.raw_separating_speed_mps);
  }
}

}  // namespace

TerminalOfflineScenarioConfig TerminalNmpcClosedLoop::reference_scenario(
  TerminalOfflineScenarioId id)
{
  TerminalOfflineScenarioConfig config;
  config.id = id;
  config.model = TerminalNominalModel::synthetic_development_parameters();
  config.epoch = 20260923;
  config.epoch_origin_s = 1000.0;
  // Development reference length is intentionally three receding-horizon cycles:
  // one cold solve plus two adjacent validated warm starts. Longer execution is not
  // promoted here because it is a separate terminal-approach policy question.
  config.control_cycles = 3;
  config.variant = TerminalNmpcVariant::kFull;

  switch (id) {
    case TerminalOfflineScenarioId::kStatic:
      config.name = "SYN_STATIC";
      config.deck.motion = TerminalSyntheticDeckMotion::kStatic;
      break;
    case TerminalOfflineScenarioId::kTranslation:
      config.name = "SYN_TRANSLATION";
      config.deck.motion = TerminalSyntheticDeckMotion::kConstantTranslation;
      config.deck.translation_velocity_ned_mps = {0.15, -0.05, 0.0};
      break;
    case TerminalOfflineScenarioId::kHeave:
      config.name = "SYN_HEAVE";
      config.deck.motion = TerminalSyntheticDeckMotion::kHeave;
      config.deck.heave_amplitude_m = 0.015;
      config.deck.heave_angular_frequency_radps = 0.60;
      config.deck.heave_phase_rad = 0.20;
      break;
    case TerminalOfflineScenarioId::kRollPitch:
      config.name = "SYN_ROLLPITCH";
      config.deck.motion = TerminalSyntheticDeckMotion::kRollPitch;
      config.deck.roll_amplitude_rad = 2.0 * kPi / 180.0;
      config.deck.roll_angular_frequency_radps = 0.50;
      config.deck.roll_phase_rad = 0.10;
      config.deck.pitch_amplitude_rad = 1.5 * kPi / 180.0;
      config.deck.pitch_angular_frequency_radps = 0.40;
      config.deck.pitch_phase_rad = -0.20;
      break;
    case TerminalOfflineScenarioId::kCombined:
      config.name = "SYN_COMBINED";
      config.deck.motion = TerminalSyntheticDeckMotion::kCombined;
      config.deck.translation_velocity_ned_mps = {0.10, -0.03, 0.0};
      config.deck.heave_amplitude_m = 0.010;
      config.deck.heave_angular_frequency_radps = 0.50;
      config.deck.heave_phase_rad = 0.15;
      config.deck.roll_amplitude_rad = 1.5 * kPi / 180.0;
      config.deck.roll_angular_frequency_radps = 0.45;
      config.deck.roll_phase_rad = 0.10;
      config.deck.pitch_amplitude_rad = 1.0 * kPi / 180.0;
      config.deck.pitch_angular_frequency_radps = 0.35;
      config.deck.pitch_phase_rad = -0.15;
      break;
    case TerminalOfflineScenarioId::kInfeasible:
      config.name = "SYN_INFEASIBLE";
      config.deck.motion = TerminalSyntheticDeckMotion::kConstantTranslation;
      config.deck.translation_velocity_ned_mps = {25.0, 0.0, 0.0};
      config.control_cycles = 1;
      config.expect_infeasible = true;
      break;
  }

  const auto trajectory = TerminalSyntheticDeckTrajectory::generate(
    config.deck, 0.0, config.epoch, config.epoch_origin_s, config.name);
  config.initial_state = aligned_approach_state(
    trajectory.nodes.front(), config.model, kInitialGapM,
    kInitialApproachSpeedMps, &config.initial_previous_control);
  if (id == TerminalOfflineScenarioId::kInfeasible) {
    config.initial_state.velocity_com_ned_mps.setZero();
    config.initial_previous_control.body_rate_sp_frd_radps.setZero();
  }
  return config;
}

TerminalOfflineEpisodeResult TerminalNmpcClosedLoop::run(
  const TerminalOfflineScenarioConfig & config)
{
  TerminalOfflineEpisodeResult result;
  result.scenario_name = config.name;
  result.minimum_raw_gap_m = std::numeric_limits<double>::infinity();

  TerminalNmpcSolver solver;
  TerminalNominalState current_state = config.initial_state;
  TerminalNominalControl previous_control = config.initial_previous_control;
  std::vector<double> solve_times;

  for (int cycle = 0; cycle < config.control_cycles; ++cycle) {
    const double t0 = static_cast<double>(cycle) * TerminalNominalModel::kNominalDtS;
    const auto trajectory = TerminalSyntheticDeckTrajectory::generate(
      config.deck, t0, config.epoch, config.epoch_origin_s, config.name);

    TerminalSolveRequest request;
    request.x0 = current_state;
    request.previous_control = previous_control;
    request.parameters = config.model;
    request.trajectory = trajectory;
    request.variant = config.variant;
    request.expected_epoch = config.epoch;
    request.request_sequence = static_cast<std::uint64_t>(cycle + 1);
    request.request_time_s = config.epoch_origin_s + t0;

    const TerminalSolveResult solve = solver.solve(request);
    TerminalOfflineCycleMetrics metrics;
    metrics.cycle_index = cycle;
    metrics.solve_status = solve.semantic_status;
    metrics.raw_backend_status = solve.raw_backend_status;
    metrics.solve_time_s = solve.elapsed_s;
    metrics.backend_time_s = solve.backend_elapsed_s;
    metrics.attempts = solve.attempts;
    metrics.state_before = current_state;
    metrics.sqp_iterations = solve.sqp_iterations;
    metrics.kkt_max = solve.kkt_residual_max;
    metrics.dynamics_defect = solve.max_dynamics_defect;
    metrics.min_path_margin = solve.minimum_path_margin;
    metrics.min_terminal_margin = solve.minimum_terminal_margin;
    metrics.quaternion_norm_error = solve.quaternion_norm_error;
    metrics.warm_start_accepted = solve.warm_start_accepted;
    metrics.warm_attempt_raw_backend_status = solve.warm_attempt_raw_backend_status;
    if (solve.candidate) {
      metrics.total_cost = solve.candidate->total_cost;
    }
    result.cycles.push_back(metrics);
    solve_times.push_back(solve.elapsed_s);

    if (solve.warm_start_accepted) {
      ++result.warm_start_accepted_count;
    } else {
      ++result.warm_start_reset_count;
    }

    if (config.expect_infeasible) {
      result.success =
        solve.semantic_status == TerminalSolveStatus::kInfeasibleWithCertificate &&
        !solve.candidate.has_value();
      result.failure_reason = result.success ? "" : solve.failure_reason;
      break;
    }

    if (solve.semantic_status != TerminalSolveStatus::kValidatedCandidate ||
      !solve.candidate.has_value())
    {
      result.success = false;
      result.failure_reason =
        std::string(TerminalNmpcSolver::status_string(solve.semantic_status)) +
        ": " + solve.failure_reason;
      break;
    }

    auto & stored = result.cycles.back();
    const TerminalNominalControl applied = solve.candidate->u.front();
    stored.validated_candidate = solve.candidate;
    const auto & terminal_z = solve.candidate->z.back();
    const auto & predicted_deck = config.variant == TerminalNmpcVariant::kZeroOrderHoldPrediction ?
      trajectory.nodes.front() : trajectory.nodes.back();
    const auto predicted_contact = TerminalNominalModel::contact_output(
      terminal_z.state, terminal_z.previous_control, predicted_deck, config.model, 1.0);
    if (predicted_contact.valid) {
      stored.predicted_terminal_metrics_valid = true;
      stored.predicted_terminal_horizontal_error_m =
        predicted_contact.output.position_error_deck_m.head<2>().norm();
      stored.predicted_terminal_min_gap_m = std::numeric_limits<double>::infinity();
      for (const auto & support : predicted_contact.output.support_points) {
        stored.predicted_terminal_min_gap_m = std::min(stored.predicted_terminal_min_gap_m, support.signed_gap_m);
        stored.predicted_terminal_max_abs_normal_speed_mps = std::max(
          stored.predicted_terminal_max_abs_normal_speed_mps, std::abs(support.normal_relative_velocity_mps));
      }
    }
    stored.delta_control =
      TerminalNominalModel::pack_control(applied) -
      TerminalNominalModel::pack_control(previous_control);

    const auto contact = TerminalNominalModel::contact_output(
      current_state, applied, trajectory.nodes.front(), config.model, 1.0);
    TerminalImpactOutput impact;
    std::string impact_reason;
    if (!contact.valid ||
      !TerminalNominalModel::impact_output(
        current_state, applied, trajectory.nodes.front(), config.model,
        &impact, &impact_reason))
    {
      result.success = false;
      result.failure_reason =
        contact.valid ? impact_reason : contact.failure_reason;
      break;
    }

    stored.contact_position_error_deck_m = contact.output.position_error_deck_m;
    stored.contact_velocity_error_deck_mps =
      contact.output.inertial_relative_velocity_deck_mps;
    stored.attitude_error_rad = contact.output.attitude_error_rad;
    stored.angular_rate_error_radps = contact.output.angular_rate_error_deck_radps;
    stored.impact = impact;
    for (std::size_t index = 0; index < contact.output.support_points.size(); ++index) {
      const auto & support = contact.output.support_points[index];
      stored.support_gap_m[index] = support.signed_gap_m;
      stored.support_normal_velocity_mps[index] =
        support.normal_relative_velocity_mps;
      stored.support_tangential_speed_mps[index] =
        support.tangential_relative_velocity_deck_mps.head<2>().norm();
      result.minimum_raw_gap_m =
        std::min(result.minimum_raw_gap_m, support.signed_gap_m);
    }

    result.max_constraint_violation = std::max(
      result.max_constraint_violation,
      std::max({
        0.0,
        -solve.minimum_path_margin,
        -solve.minimum_terminal_margin}));
    result.max_impact_impulse_ns =
      std::max(result.max_impact_impulse_ns, impact.raw_normal_impulse_ns);
    result.max_impact_energy_j =
      std::max(result.max_impact_energy_j, impact.raw_incident_energy_j);
    result.max_separating_speed_mps =
      std::max(result.max_separating_speed_mps, impact.raw_separating_speed_mps);

    TerminalNominalState next;
    std::string propagation_reason;
    if (!TerminalNominalModel::rk4_step(
        current_state, applied, config.model, TerminalNominalModel::kNominalDtS,
        &next, &propagation_reason))
    {
      result.success = false;
      result.failure_reason = "nominal plant propagation failed: " + propagation_reason;
      break;
    }
    stored.applied_control = applied;
    stored.control_applied = true;
    stored.state_after = next;
    current_state = next;
    previous_control = applied;
    ++result.completed_control_cycles;

    if (cycle + 1 == config.control_cycles) {
      result.success = true;
    }
  }

  if (!solve_times.empty()) {
    result.solve_time_mean_s =
      std::accumulate(solve_times.begin(), solve_times.end(), 0.0) /
      static_cast<double>(solve_times.size());
    result.solve_time_p95_s = percentile(solve_times, 0.95);
    result.solve_time_p99_s = percentile(solve_times, 0.99);
    result.solve_time_max_s = *std::max_element(solve_times.begin(), solve_times.end());
  }

  const double final_t =
    static_cast<double>(result.completed_control_cycles) *
    TerminalNominalModel::kNominalDtS;
  const auto final_trajectory = TerminalSyntheticDeckTrajectory::generate(
    config.deck, final_t, config.epoch, config.epoch_origin_s, config.name);
  result.actual_final_state = current_state;
  result.executed_duration_s = final_t;
  update_terminal_summary(
    &result, current_state, previous_control,
    final_trajectory.nodes.front(), config.model);
  if (!result.actual_final_metrics_valid && result.success) {
    result.success = false;
    result.failure_reason = "actual final plant-state metrics invalid";
  }
  return result;
}

}  // namespace aruco_precision_landing_cpp
