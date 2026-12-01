// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_CANDIDATE_RESERVATION_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_CANDIDATE_RESERVATION_HPP_
#include "aruco_precision_landing_cpp/contact_terminal_candidate.hpp"
namespace aruco_precision_landing_cpp
{
/** @brief 用原完整coverage的实际扣量构造下一cold OCP，仅known-synthetic；原variant有效OCP与独立full物理外门分开。 */
class ContactCandidateReservation
{
public:
  /** @brief 原误差球/motion caps构造非certifying冷启动gap lower；不输出安全证书。
   * @param request 原Center或保持预测消融offset0同请求；packet提供原forecast位置/姿态/角速度及误差球。
   * @param initial 原初始UAV球/运动caps，控制球沿held-control输入。
   * @return 非有限/非法输入nullopt；Center预留四脚gap/terminal上界。
   * 保持预测在mean法向平移大于原误差尺度时仅预留path gap，terminal交原coverage收紧。
   * 若同时没有超出声明误差球的mean角速度，则不附加初始预留，沿用原冷启动。
   * 这是非certifying初始化选择，无history/控制副作用。
   */
  static std::optional<TerminalConstraintLowerBounds> cold_gap_seed(
    const TerminalSolveRequest & request, const ContactPredictionPacket & packet,
    const ContactUncertaintyInput & initial, double thrust_error_n, double rate_error_radps);
  static constexpr int kMaximumRefinements = 4;
  static constexpr double kPositiveReserve = 1e-7;
  /** @brief 原有效OCP node名义margin减同hold最小coverage，逐项max保留旧收紧量。
   * 第0节点纯状态行已有coverage>kPositiveReserve时保留当前lower；入口不可控制，不额外制造矛盾。
   * @param request 原同请求state/previous/physical/绝对T，不修改输入或原门。
   * @param candidate 原实际solve已验证候选，不能传诊断末态作为初始化。
   * @param rollout 原完整合法但可不可行的dense coverage，hold编号连续1..N。
   * @param current 当前非负OCP下界；新下界只能增大。
   * @param extrapolate 对其余行已有正下界出现增长时额外预留同一增量；仍需完整coverage。
   * @return 非有限/不完整/未知variant返回nullopt；NoAtt37/38保持旧下界；结果不是可行证书或可执行命令。
   */
  static std::optional<TerminalConstraintLowerBounds> advance(
    const TerminalSolveRequest & request, const TerminalNmpcCandidate & candidate,
    const ContactCandidateRolloutResult & rollout, const TerminalConstraintLowerBounds & current,
    bool extrapolate=false);
};
}  // namespace aruco_precision_landing_cpp
#endif
