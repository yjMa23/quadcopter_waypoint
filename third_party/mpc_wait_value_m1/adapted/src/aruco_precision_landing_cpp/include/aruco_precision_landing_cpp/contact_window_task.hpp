// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_WINDOW_TASK_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_WINDOW_TASK_HPP_
#include "aruco_precision_landing_cpp/contact_delay_prefix.hpp"
#include "aruco_precision_landing_cpp/runtime_control_ownership_state_machine.hpp"
#include "aruco_precision_landing_cpp/wait_qualification_adapter.hpp"

namespace aruco_precision_landing_cpp
{
enum class ContactWindowState {WAIT, COMMIT, RECOVER, ABORT};
enum class ExternalContactChoice {COMMIT, WAIT};
enum class ExternalWaitQualification {UNKNOWN, NEGATIVE, POSITIVE};
/** @brief Immutable identity for one same-tick external decision; it carries no caller safety claim. */
struct ExternalChoiceReceipt
{
  std::uint64_t epoch{0}, clock_sequence{0}, request_sequence{0};
  std::uint64_t owner_generation{0}, binder_generation{0};
  std::uint64_t prediction_generation{0}, source_sequence{0};
  std::size_t point_index{0};
  double now_s{0.0}, endpoint_s{0.0}, deadline_s{0.0};
  ContactWindowState state{ContactWindowState::WAIT};
  std::string guard_provenance;
};
/** @brief Read-only snapshot of the currently prepared external decision. */
struct ExternalChoiceObservation
{
  std::optional<ExternalChoiceReceipt> receipt;
  ExternalWaitQualification wait_qualification{ExternalWaitQualification::UNKNOWN};
  std::string reason;
};
/** @brief One measured post-WAIT sample bound to its receipt, source clock, and applied control. */
struct ExternalWaitRolloutObservation
{
  std::uint64_t epoch{0}, receipt_sequence{0}, tick{0}, source_sequence{0};
  double source_time_s{NAN};
  std::array<double, 6> measured_state{};
  std::array<double, 4> applied_control{};
  std::string controller_id, source_id, mapping_id, owner_provenance;
};
/** @brief 显式offline策略；时间s、scale N/normalized，来源不代表实际推力标定。 */
struct ContactWindowPolicy
{
  unsigned confirmation_count{0};
  double maximum_wait_s{NAN}, maximum_recovery_s{NAN}, mission_deadline_s{NAN};
  double thrust_scale_n{NAN};
  std::string evidence_source;
};
/** @brief 一个共同预测/当前反馈与有限绝对T集合；reference须独立控制参考，不是测量姿态。 */
struct ContactWindowInput
{
  ContactTerminalCandidateInput forecast;
  std::vector<double> terminal_times_s;
  AttitudeSnapshot reference;
  std::optional<ContactAdoptedControl> delayed_adopted_control;
  bool prefer_longest_horizon{false};  // 显式offline搜索策略，默认最早；pending确认和原门不变。
  unsigned maximum_opportunity_attempts{0};  // 默认0遍历原全集合；显式1..20仅限制WAIT本tick尝试数。
  unsigned opportunity_search_offset{0};  // 非零预算时对原排序循环移位0..19；pending仍优先实际重算。
};
/** @brief 排队身份及原wire时刻；无控制payload，receipt不是PX4采用事实。 */
struct ContactWindowDispatch
{
  std::uint64_t epoch{0}, binder_generation{0}, owner_generation{0}, request_sequence{0};
  double creation_time_s{0}, adoption_time_s{0}, hold_end_s{0};
};
/** @brief 独立ready-to-adopt事件；current是Ta估计/球，reference是独立控制参考。 */
struct ContactWindowReceipt
{
  ContactWindowDispatch dispatch;
  ContactPredictionUse current;
  ContactAdoptedControl previous;
  AttitudeSnapshot reference;
  std::uint64_t consumer_sequence{0};
};
/** @brief 同tick真实求解诊断，无candidate；请求序号由任务生成，预测序号不改。 */
struct ContactWindowAttempt
{
  double terminal_time_s{0.0};
  std::uint64_t request_sequence{0};
  ContactTerminalEvaluation evaluation;
  std::optional<TerminalSolveResult> diagnostics;
  std::optional<TerminalSolveRequest> prepared_request;  // 显式延迟实际binder输入；默认空，无candidate。
};
/** @brief command才可采用新控制；retained_control_until仅许可独立执行器保持旧cache。 */
struct ContactWindowEvaluation
{
  ContactWindowState state{ContactWindowState::WAIT};
  std::string reason;
  std::optional<double> terminal_time_s;
  std::vector<ContactWindowAttempt> attempts;
  OfflineControlIntent intent{OfflineControlIntent::NONE};
  std::optional<TerminalNominalControl> command;
  std::optional<ContactTerminalWitness> evidence;
  std::optional<ContactWindowDispatch> dispatch;
  std::optional<ContactTerminalWitness> pending_evidence;
  std::optional<ContactCandidateRolloutResult> retained_prefix;
  std::optional<double> retained_control_until_s;
  double elapsed_s{0.0};
};
/**
 * @brief 单线程明确合成offline有限窗口/四态任务，无publisher、自动arm或触地宣称。
 * 只在实际绑定与原owner连续性通过后消费u0；显式延迟先排队后独立receipt，不自动执行恢复。
 */
class ContactWindowTask
{
public:
  /**
   * @brief 验证显式offline策略并创建同purpose/proof独占binder；默认known域不变。
   * @param offline_validator 仅bounded离线用途的真实当次receipt验证；旧调用保持空。
   * @throws 非法策略/epoch/purpose/proof或backend缺失抛异常，无控制副作用。
   */
  ContactWindowTask(std::uint64_t epoch, ContactWindowPolicy policy,
    ContactPredictionPurpose purpose = ContactPredictionPurpose::kOfflineKnownSynthetic,
    std::string expected_derived_proof_sha256 = {},
    ContactOfflinePredictionValidator offline_validator = {});
  /**
   * @brief 共同当前输入搜索最多20个T；默认1s门，显式延迟采用原50ms门。
   * @param owner 首次调用绑定的唯一串行本地owner，须存活到任务结束；更换实例中止并撤销两者。
   * @param clock 同域epoch、递增event/物理now；成功receipt后允许一次同Ta新tick，其他tick严格推进。
   * @return 无窗口WAIT；硬失效RECOVER，clock/mission/manual锁存ABORT；失败清history且无command。
   * @note 本任务生成request_sequence；forecast的request序号/fixedT被替换，source packet不改。
   * WAIT先重算仍存在的pending端点以完成确认，再按原时间序尝试其他机会，不复用旧witness。
   */
  ContactWindowEvaluation evaluate(const ContactWindowInput & input,
    RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock);
  /** @brief Consume one normal causal tick and freeze a real bound witness before automatic commit. */
  ContactWindowEvaluation prepare_external_choice(const ContactWindowInput & input,
    RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock);
  /** @brief Return the prepared status without changing task, solver, guard, owner, or clock state. */
  ExternalChoiceObservation observe_candidate() const;
  /** @brief Consume the exact prepared receipt once, without another solve or clock advance. */
  ContactWindowEvaluation step_external_choice(const ExternalChoiceReceipt & receipt,
    ExternalContactChoice choice, RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock,
    const NativeWaitEvidence * wait_evidence = nullptr);
  /**
   * @brief Record one actual subsequent owner-rollout observation after an accepted WAIT.
   * @return True only for each of exactly five consecutive 10 ms observations; the fifth
   * re-enables a new planning tick without emitting a command or advancing a plant.
   */
  bool observe_external_wait_rollout(RuntimeControlOwnershipStateMachine & owner,
    const RuntimeClock & clock, const ExternalWaitRolloutObservation & observation);
  /**
   * @brief exact Ta接收独立估计/cache/reference，验证私有pending后返回一次原u0。
   * @return 不匹配清history/RECOVER或clock ABORT，无command且不推进plant。
   * @note 创建时Tc reference交原owner，当前Ta reference另验，时间戳不重标。
   */
  ContactWindowEvaluation accept_dispatch(const ContactWindowReceipt & receipt,
    RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock);
  /**
   * @brief 在独立post-request POSITION已确认后显式ack，回WAIT并要求新readiness/previous anchor。
   * @return 缺确认/超时/clock失败false；不刷新mission deadline，不执行恢复控制。
   */
  bool acknowledge_recovery(RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock);
  /** @brief 人工/紧急中止即使clock非法也撤销任务和owner资格；锁存ABORT，不返回零推力。 */
  void abort(const std::string & reason, RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock);
  ContactWindowState state() const {return state_;}
  std::uint64_t generation() const {return binder_.generation();}
private:
  bool advance(const RuntimeClock & clock, bool new_tick);
  void recover(const std::string & reason, RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock);
  /** @brief Run the unchanged post-witness owner, dispatch, and command gates. */
  void commit_bound_witness(const ContactTerminalWitness & witness,
    const AttitudeSnapshot & reference, const std::optional<ContactAdoptedControl> & delayed,
    const std::optional<ContactCandidateRolloutResult> & prefix,
    RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock,
    ContactWindowEvaluation & output);
  ContactWindowPolicy policy_;
  ContactPredictionPurpose purpose_;
  std::string expected_derived_proof_sha256_;
  ContactTerminalCandidate binder_;
  std::uint64_t epoch_{0}, request_sequence_{0};
  RuntimeClock last_clock_;
  bool has_clock_{false}, allow_dispatch_tick_{false};
  struct PendingDispatch
  {
    ContactWindowDispatch identity;
    ContactTerminalWitness witness;
    ContactAdoptedControl previous;
    AttitudeSnapshot creation_reference;
  };
  std::optional<PendingDispatch> dispatch_;
  std::optional<ContactAdoptedControl> last_adopted_;
  std::optional<double> last_hold_end_;
  ContactWindowState state_{ContactWindowState::WAIT};
  std::optional<double> pending_time_, locked_time_, wait_start_, recovery_start_;
  unsigned confirmations_{0};
  std::optional<TerminalNominalControl> last_emitted_;
  std::string reason_;
  RuntimeControlOwnershipStateMachine * owner_{nullptr};
  struct PreparedExternalChoice
  {
    ExternalChoiceReceipt receipt;
    ContactTerminalWitness witness;
    AttitudeSnapshot reference;
    std::optional<ContactAdoptedControl> delayed_adopted_control;
    std::optional<ContactCandidateRolloutResult> retained_prefix;
  };
  std::optional<PreparedExternalChoice> external_choice_;
  bool preparing_external_{false};
  unsigned wait_rollout_observations_{0};
  std::optional<double> wait_rollout_start_s_;
  std::optional<ExternalChoiceReceipt> wait_rollout_receipt_;
  std::uint64_t wait_rollout_last_tick_{0}, wait_rollout_last_source_sequence_{0};
};
}  // namespace aruco_precision_landing_cpp
#endif
