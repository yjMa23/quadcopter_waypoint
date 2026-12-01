// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_APPROACH_COVERAGE_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_APPROACH_COVERAGE_HPP_
#include "aruco_precision_landing_cpp/contact_prediction_guard.hpp"

namespace aruco_precision_landing_cpp
{
/** @brief 一个ZOH控制区间的左右端点；hold_sequence区分控制采用事件，非真实PX4资格。 */
struct ContactApproachCell
{
  std::uint64_t hold_sequence{0};
  ContactPredictionUse left{};
  ContactPredictionUse right{};
};
/** @brief 同source/clock的完整接触前数值witness；entry是此前实际控制，时间单位s。 */
struct ContactApproachPlan
{
  double now_s{0.0};
  double begin_s{0.0};
  double end_s{0.0};
  TerminalNominalControl entry_control{};
  double entry_thrust_error_n{0.0};
  double entry_rate_error_radps{0.0};
  std::vector<ContactApproachCell> cells;
  ContactPredictionUse terminal{};
};
/** @brief valid是输入/覆盖合法，负margin另报不可行；failure无partial可消费下界。 */
enum class ContactApproachStatus
{
  kEvaluated, kInvalidStructure, kPredictionRejected, kDynamicsMismatch,
  kHistoryMismatch, kEnvelopeInvalid, kNumericInvalid, kTerminalMismatch
};
/** @brief 单cell的39维连续NUMERICAL_ENVELOPE；curvature为四足坐标二阶范数界m/s²。 */
struct ContactApproachCellResult
{
  Eigen::Matrix<double, 39, 1> path_lower;
  Eigen::Matrix<double, 1, 1> curvature_mps2;  // The only contact proxy.
  double enclosing_duration_s{0.0};
  Eigen::Vector3d mean_closure_errors{Eigen::Vector3d::Zero()};
};
/** @brief 完整路径/终端集合结果；不产生COMMIT/commands，不证明形式化roundoff或真实安全概率。 */
struct ContactApproachResult
{
  ContactApproachStatus status{ContactApproachStatus::kInvalidStructure};
  std::string reason;
  std::size_t failure_cell{0};
  bool valid{false};
  bool path_feasible{false};
  bool terminal_feasible{false};
  bool runtime_qualified{false};
  bool formal_roundoff_qualified{false};
  std::vector<ContactApproachCellResult> cells;
  Eigen::Matrix<double, 39, 1> path_lower{
    Eigen::Matrix<double, 39, 1>::Constant(std::numeric_limits<double>::quiet_NaN())};
  Eigen::Matrix<double, 42, 1> terminal_lower{
    Eigen::Matrix<double, 42, 1>::Constant(std::numeric_limits<double>::quiet_NaN())};
};
/** @brief 复用point guard的连续路径覆盖/左右极限检查，仅known-synthetic offline。 */
class ContactApproachCoverage
{
public:
  static constexpr std::size_t kMaximumCells = 256;
  /**
   * @brief 用端点误差球及二阶界覆盖每cell，逐项min汇总，再验完整terminal时间集合。
   * @param guard 已接受完整packet的同线程缓存，prepare可latch异常时钟并清cache。
   * @param plan 文档CONTACT_APPROACH_COVERAGE中的同source、完整无空洞ZOH见证。
   * @return 合法负margin返回valid=true但不可行；失败NaN/无partial，无控制或plant副作用。
   * @note 新正项outward算术不证明旧point/libm总roundoff；两qualification均永远false。
   */
  static ContactApproachResult evaluate(ContactPredictionGuard & guard, const ContactApproachPlan & plan);
};
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_APPROACH_COVERAGE_HPP_
