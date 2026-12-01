// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_CANDIDATE_ROLLOUT_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_CANDIDATE_ROLLOUT_HPP_
#include "aruco_precision_landing_cpp/contact_approach_coverage.hpp"

namespace aruco_precision_landing_cpp
{
/** @brief 一个实际时间ZOH hold；control为N/FRD rad/s，误差是同一held draw的球。 */
struct ContactRolloutHold
{
  double end_s{0.0};
  TerminalNominalControl control{};
  double thrust_error_n{0.0};
  double rate_error_radps{0.0};
};
/** @brief 调用方明确提供的未来预测节点；不凭空插值或读取actual未来状态。 */
struct ContactRolloutPoint
{
  double time_s{0.0};
  std::size_t point_index{0};
};
/** @brief 同source的完整未来控制序列；initial为当前COM/误差球及实际previous控制。 */
struct ContactCandidateRolloutRequest
{
  ContactPredictionUse initial{};
  std::vector<ContactRolloutHold> holds;
  std::vector<ContactRolloutPoint> points;
  double terminal_interval_begin_s{0.0};
};
/** @brief 只有完整覆盖合法才有plan；负余量保留，绝不返回可执行命令或COMMIT。 */
struct ContactCandidateRolloutResult
{
  std::optional<ContactApproachPlan> plan;
  ContactApproachResult coverage{};
};
/** @brief ideal held thrust/rate的前瞻数值rollout与联合球传播；仅known-synthetic offline。 */
class ContactCandidateRollout
{
public:
  static constexpr double kMaximumRefinedStepS = 0.01;
  static constexpr double kNumericalAllowance = 1e-10;
  /**
   * @brief 从当前state连续重积分原held controls，传播p/v/SO3球并复用完整coverage验收。
   * @param guard 已接受同source dense packet的单线程缓存，prepare可能latch时钟故障。
   * @param request 点网格必须包含每hold边界，initial/source/time及terminal契约见理论文档。
   * @return 失败无partial plan；合法不可行仍保存负margin，不证明solver provenance或真实资格。
   * @note 无solver/history/command/plant副作用；numerical allowance无形式化ODE资格。
   */
  static ContactCandidateRolloutResult build(
    ContactPredictionGuard & guard, const ContactCandidateRolloutRequest & request);
};
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_CANDIDATE_ROLLOUT_HPP_
