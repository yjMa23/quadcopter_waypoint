// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#ifndef ARUCO_PRECISION_LANDING_CPP__TERMINAL_NMPC_CLOSED_LOOP_HPP_
#define ARUCO_PRECISION_LANDING_CPP__TERMINAL_NMPC_CLOSED_LOOP_HPP_

#include <array>
#include <string>
#include <vector>

#include "aruco_precision_landing_cpp/terminal_nmpc_solver.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 本轮固定 deterministic offline reference scenarios。 */
enum class TerminalOfflineScenarioId
{
  kStatic,
  kTranslation,
  kHeave,
  kRollPitch,
  kCombined,
  kInfeasible
};

/** @brief 单周期 nominal offline closed-loop 记录。 */
struct TerminalOfflineCycleMetrics
{
  int cycle_index{0};
  TerminalSolveStatus solve_status{TerminalSolveStatus::kSolverFailure};
  std::optional<int> raw_backend_status;
  double solve_time_s{0.0};
  int sqp_iterations{-1};
  double total_cost{0.0};
  double kkt_max{0.0};
  double dynamics_defect{0.0};
  double min_path_margin{0.0};
  double min_terminal_margin{0.0};
  Eigen::Vector3d contact_position_error_deck_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d contact_velocity_error_deck_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d attitude_error_rad{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_rate_error_radps{Eigen::Vector3d::Zero()};
  std::array<double, 4> support_gap_m{};
  std::array<double, 4> support_normal_velocity_mps{};
  std::array<double, 4> support_tangential_speed_mps{};
  TerminalImpactOutput impact{};
  TerminalNominalControl applied_control{};  // Meaningful only when control_applied is true.
  bool control_applied{false};
  TerminalNominalState state_before{};
  std::optional<TerminalNominalState> state_after;
  std::optional<TerminalNmpcCandidate> validated_candidate;
  std::vector<TerminalBackendAttempt> attempts;
  double backend_time_s{0.0};
  bool predicted_terminal_metrics_valid{false};
  double predicted_terminal_horizontal_error_m{0.0};
  double predicted_terminal_min_gap_m{0.0};
  double predicted_terminal_max_abs_normal_speed_mps{0.0};
  Eigen::Matrix<double, 4, 1> delta_control{Eigen::Matrix<double, 4, 1>::Zero()};
  double quaternion_norm_error{0.0};
  bool warm_start_accepted{false};
  std::optional<int> warm_attempt_raw_backend_status;
};

/** @brief reference scenario 的固定配置。 */
struct TerminalOfflineScenarioConfig
{
  TerminalOfflineScenarioId id{TerminalOfflineScenarioId::kStatic};
  std::string name;
  TerminalSyntheticDeckParameters deck{};
  TerminalNominalParameters model{};
  TerminalNominalState initial_state{};
  TerminalNominalControl initial_previous_control{};
  TerminalNmpcVariant variant{TerminalNmpcVariant::kFull};
  std::uint64_t epoch{1};
  double epoch_origin_s{1000.0};
  int control_cycles{8};
  bool expect_infeasible{false};
};

/** @brief episode 汇总；timing 仅为 offline development evidence。 */
struct TerminalOfflineEpisodeResult
{
  std::string scenario_name;
  bool success{false};
  std::string failure_reason;
  int completed_control_cycles{0};
  double max_constraint_violation{0.0};
  double minimum_raw_gap_m{0.0};
  // Legacy terminal_* names below mean final ACTUAL executed plant state, not OCP x_N.
  bool actual_final_metrics_valid{false};
  TerminalNominalState actual_final_state{};
  double executed_duration_s{0.0};
  double terminal_horizontal_error_m{0.0};
  double terminal_normal_gap_m{0.0};
  double terminal_normal_speed_mps{0.0};
  double terminal_tangential_speed_mps{0.0};
  double terminal_attitude_error_rad{0.0};
  double terminal_angular_rate_error_radps{0.0};
  double max_impact_impulse_ns{0.0};
  double max_impact_energy_j{0.0};
  double max_separating_speed_mps{0.0};
  double solve_time_mean_s{0.0};
  double solve_time_p95_s{0.0};
  double solve_time_p99_s{0.0};
  double solve_time_max_s{0.0};
  int warm_start_accepted_count{0};
  int warm_start_reset_count{0};
  std::vector<TerminalOfflineCycleMetrics> cycles;
};

/** @brief deterministic nominal offline receding-horizon runner；不含任何 fallback。 */
class TerminalNmpcClosedLoop
{
public:
  /** @brief 返回本轮冻结的 deterministic reference scenario。 */
  static TerminalOfflineScenarioConfig reference_scenario(TerminalOfflineScenarioId id);

  /** @brief 执行 nominal model plant 的 ROS-free receding-horizon closed loop。 */
  static TerminalOfflineEpisodeResult run(const TerminalOfflineScenarioConfig & config);
};

}  // namespace aruco_precision_landing_cpp

#endif  // ARUCO_PRECISION_LANDING_CPP__TERMINAL_NMPC_CLOSED_LOOP_HPP_
