// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_DELAY_PREFIX_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_DELAY_PREFIX_HPP_
#include "aruco_precision_landing_cpp/contact_terminal_candidate.hpp"

namespace aruco_precision_landing_cpp
{
/** @brief 调用方已采用控制的记录；单位N/FRD rad/s、synthetic绝对秒，不产生PX4采用事实。 */
struct ContactAdoptedControl
{
  TerminalNominalControl control{};
  double adopted_time_s{0.0};
  std::uint64_t epoch{0};
  std::uint64_t sequence{0};
};
/** @brief 完整前缀诊断及可选未来候选输入；没有可执行命令、history或plant。 */
struct ContactDelayPrefixResult
{
  ContactCandidateRolloutResult prefix;
  std::optional<ContactTerminalCandidateInput> future;
  std::string reason;
};
/**
 * @brief 从当前估计与已采用held control预测一个原0.05s周期后的候选输入。
 * @param current 当前Tc同source输入，原21 coarse节点及dense包含Ta，默认fixedT须>Ta，显式tail允许相等。
 * @param adopted 必须匹配previous_control、epoch且采用时间≤Tc的既有记录。
 * @param allow_terminal_tail 显式末段保持Ta==T，需path+terminal；不构造N0，默认拒绝。
 * @param purpose 明确offline输入域；新仿真域必须传已验证derived proof，age0门不延长。
 * @param expected_derived_proof_sha256 两个临时guard的固定身份，默认空保持known域。
 * @return 默认完整path且Ta未过期才有future；tail仅返回完整path+terminal前缀，不构造N0。
 * @note 仅明确offline ZOH数值域；不求解/发命令/推进plant或证明真实采用/形式化概率。
 */
ContactDelayPrefixResult prepare_contact_delay_prefix(
  const ContactTerminalCandidateInput & current, const ContactAdoptedControl & adopted,
  bool allow_terminal_tail = false,
  ContactPredictionPurpose purpose = ContactPredictionPurpose::kOfflineKnownSynthetic,
  std::string expected_derived_proof_sha256 = {});
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_DELAY_PREFIX_HPP_
