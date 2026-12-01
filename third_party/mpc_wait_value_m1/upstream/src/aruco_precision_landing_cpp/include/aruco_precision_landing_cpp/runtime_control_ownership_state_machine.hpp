#ifndef ARUCO_PRECISION_LANDING_CPP__RUNTIME_CONTROL_OWNERSHIP_STATE_MACHINE_HPP_
#define ARUCO_PRECISION_LANDING_CPP__RUNTIME_CONTROL_OWNERSHIP_STATE_MACHINE_HPP_

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace aruco_precision_landing_cpp
{
inline constexpr double kRuntimeUnset = std::numeric_limits<double>::quiet_NaN();

/// 唯一的本地 ownership 状态；不代表 PX4 已采用命令。
enum class RuntimeControlOwnershipState
{
  IDLE, APPROACH_CONTROL, TERMINAL_READY, HANDOVER_REQUESTED,
  HANDOVER_CONFIRMED, TERMINAL_CONTROL, ABORT, EXIT
};
enum class RequestedControlMode {NONE, POSITION, BODY_RATE};
enum class ObservedPx4ControlMode {UNKNOWN, POSITION, BODY_RATE, INCONSISTENT, INVALID};
/// 仅本地 adapter 的受理结果；不是 PX4 body-rate ACK。
enum class ControlModeRequestResult {NONE, PENDING, ACCEPTED, REJECTED};
enum class OfflineControlIntent {NONE, REQUEST_BODY_RATE, REQUEST_POSITION, CLOSED};
enum class AttitudeSemantics {UNKNOWN, REFERENCE_BODY_FRD_TO_NED, MEASURED_BODY_FRD_TO_NED};
enum class RuntimeGateVerdict {NOT_CHECKED, PASS, FAIL};

/// 调用者统一单调时钟，秒；序号在 epoch 内严格递增，reset 必须显式处理。
struct RuntimeClock
{
  double now_s{kRuntimeUnset};
  std::uint64_t epoch{0};
  std::uint64_t event_sequence{0};
  bool reset{false};
};

/// 已映射的来源/接收时间，不执行 ROS/PX4 offset 转换；source 必须标识证据来源。
struct RuntimeTimedEvidence
{
  double sample_time_s{kRuntimeUnset};
  double receive_time_s{kRuntimeUnset};
  std::uint64_t epoch{0};
  std::uint64_t receive_sequence{0};
  bool valid{false};
  std::string source;
};
struct RuntimeVehicleStateSnapshot {RuntimeTimedEvidence timing;};
struct RuntimeReadiness
{
  bool terminal_ready{false};
  bool exclusive_owner_condition{false};  // 仅 fixture/外部前置条件，不是 owner 验证结果。
  RuntimeTimedEvidence timing;
};

/// normalized collective [0,1]、FRD rad/s；非 PX4 消息，没有姿态字段。
struct RuntimeControlCommandSnapshot
{
  double normalized_thrust{kRuntimeUnset};
  std::array<double, 3> body_rate_frd_rad_s{kRuntimeUnset, kRuntimeUnset, kRuntimeUnset};
  double source_time_s{kRuntimeUnset};
  double command_creation_time_s{kRuntimeUnset};
  std::uint64_t epoch{0};
  std::uint64_t request_generation{0};  // 本地候选关联；不是 PX4 feedback 字段。
  bool valid{false};
  std::string evidence_source;
};
/// 独立 Hamilton wxyz reference，FRD→NED；不允许测量姿态冒充控制参考。
struct AttitudeSnapshot
{
  std::array<double, 4> quaternion_wxyz{kRuntimeUnset, kRuntimeUnset, kRuntimeUnset, kRuntimeUnset};
  double sample_time_s{kRuntimeUnset};
  std::uint64_t epoch{0};
  AttitudeSemantics semantics{AttitudeSemantics::UNKNOWN};
  bool valid{false};
  std::string evidence_source;
};

/// 本机 VehicleStatus v4 的真实字段子集；默认版本/状态不形成有效反馈。
struct Px4VehicleStatusSnapshot
{
  std::uint32_t message_version{std::numeric_limits<std::uint32_t>::max()};
  std::uint8_t nav_state{0};
  std::uint8_t arming_state{0};
  bool failsafe{false};
  RuntimeTimedEvidence timing;
};
/// 本机 VehicleControlMode v0 的真实 flags，不是 OffboardControlMode 请求 flags。
struct Px4VehicleControlFlagsSnapshot
{
  std::uint32_t message_version{std::numeric_limits<std::uint32_t>::max()};
  bool flag_armed{false};
  bool flag_control_manual_enabled{false};
  bool flag_control_auto_enabled{false};
  bool flag_control_offboard_enabled{false};
  bool flag_control_position_enabled{false};
  bool flag_control_velocity_enabled{false};
  bool flag_control_altitude_enabled{false};
  bool flag_control_climb_rate_enabled{false};
  bool flag_control_acceleration_enabled{false};
  bool flag_control_attitude_enabled{false};
  bool flag_control_rates_enabled{false};
  bool flag_control_allocation_enabled{false};
  bool flag_control_termination_enabled{false};
  RuntimeTimedEvidence timing;
};
struct Px4ControlModeFeedbackSnapshot
{
  Px4VehicleStatusSnapshot status;
  Px4VehicleControlFlagsSnapshot control;
};

/// 所有门限须显式填写及标记来源；无生产默认标定。单位分别为 1、rad/s、rad、s。
struct RuntimeControlThresholds
{
  double min_normalized_thrust{kRuntimeUnset};
  double max_normalized_thrust{kRuntimeUnset};
  std::array<double, 3> max_abs_body_rate_rad_s{kRuntimeUnset, kRuntimeUnset, kRuntimeUnset};
  double max_normalized_thrust_jump{kRuntimeUnset};
  std::array<double, 3> max_body_rate_jump_rad_s{kRuntimeUnset, kRuntimeUnset, kRuntimeUnset};
  double max_attitude_jump_rad{kRuntimeUnset};
  double quaternion_norm_tolerance{kRuntimeUnset};
  double max_attitude_command_gap_s{kRuntimeUnset};
  double max_command_timestamp_gap_s{kRuntimeUnset};
  double max_source_timestamp_gap_s{kRuntimeUnset};
  double max_source_age_s{kRuntimeUnset};
  double max_command_age_s{kRuntimeUnset};
  double max_attitude_age_s{kRuntimeUnset};
  double max_feedback_age_s{kRuntimeUnset};
  double max_feedback_pair_skew_s{kRuntimeUnset};
  double max_vehicle_state_age_s{kRuntimeUnset};
  double max_heartbeat_age_s{kRuntimeUnset};
  double max_readiness_age_s{kRuntimeUnset};
  double max_recovery_source_age_s{kRuntimeUnset};
  double handover_timeout_s{kRuntimeUnset};
  double recovery_timeout_s{kRuntimeUnset};
  std::string evidence_source;
};

/// 本地异步请求受理报告，generation 必须来自本次本地请求，不映射 PX4 ACK。
struct LocalOwnershipRequestReport
{
  std::uint64_t request_generation{0};
  ControlModeRequestResult result{ControlModeRequestResult::NONE};
};
struct RuntimeControlGateSnapshot
{
  RuntimeGateVerdict configuration{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict clock{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict readiness{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict ownership{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict feedback{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict vehicle_state{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict heartbeat{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict recovery_source{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict previous_command{RuntimeGateVerdict::NOT_CHECKED};
  RuntimeGateVerdict continuity{RuntimeGateVerdict::NOT_CHECKED};
};
/// 状态转换和同态拒绝都记录；非法时钟原值保留且 clock gate=FAIL。
struct RuntimeControlTransition
{
  RuntimeControlOwnershipState from;
  RuntimeControlOwnershipState to;
  std::string reason;
  RuntimeClock clock;
  std::uint64_t request_generation;
  RequestedControlMode requested_mode;
  ObservedPx4ControlMode observed_mode;
  ControlModeRequestResult request_result;
  OfflineControlIntent intent;
  RuntimeControlGateSnapshot gates;
  bool accepted;
  bool terminal_output_eligible;
};
/// 只返回资格/原因/门结果，故障无可发布命令 payload。
struct RuntimeControlContinuityResult
{
  bool valid{false};
  std::string reason;
  bool thrust_jump{false};
  std::array<bool, 3> body_rate_jump{};
  bool attitude_jump{false};
  bool timestamp_gap{false};
};
/// 新 epoch 的本地复位证据；必须来自新的、已对齐的独立来源。
struct RuntimeSessionEvidence
{
  bool explicit_reset_acknowledged{false};
  Px4ControlModeFeedbackSnapshot feedback;
  RuntimeVehicleStateSnapshot vehicle_state;
  RuntimeTimedEvidence heartbeat;
  RuntimeTimedEvidence recovery_source;
};

/**
 * @brief 按本机 PX4 2ba5840a / px4_msgs f7d9fcb 解码实际 flags/status。
 * @param feedback 分别带源/接收时序的 VehicleStatus v4 和 VehicleControlMode v0。
 * @param clock 本地单调评价时刻，不进行外部时钟转换。
 * @param limits 显式新鲜性与配对偏差门（非法配置返回 INVALID）。
 * @return POSITION/BODY_RATE 或 UNKNOWN/INVALID/INCONSISTENT。无副作用；不证明命令采用。
 */
ObservedPx4ControlMode decode_observed_px4_control_mode(
  const Px4ControlModeFeedbackSnapshot & feedback, const RuntimeClock & clock,
  const RuntimeControlThresholds & limits);

/**
 * @brief 唯一 ROS-free ownership 状态真源。全部许可仅为当前评价时刻的离线资格。
 * 调用者须串行提供事件并周期 evaluate；类没有 publisher、定时器、节点或动作回调。
 * 参数错误返回 false/诊断并按契约锁存；标准容器分配失败可能抛 std::bad_alloc。
 */
class RuntimeControlOwnershipStateMachine
{
public:
  explicit RuntimeControlOwnershipStateMachine(RuntimeControlThresholds thresholds);
  /// 从 IDLE 开始本地会话，不发送 POSITION 请求或自动 arm。
  bool start_approach(const RuntimeClock & clock);
  /// 更新有时限 readiness/owner 条件；失效撤销 terminal 资格，非真实所有权验证。
  bool set_terminal_ready(const RuntimeReadiness & readiness, const RuntimeClock & clock);
  /// 独立观察状态/heartbeat/recovery；有效性与年龄不互相刷新。
  bool observe_vehicle_state(const RuntimeVehicleStateSnapshot & state, const RuntimeClock & clock);
  bool observe_heartbeat(const RuntimeTimedEvidence & heartbeat, const RuntimeClock & clock);
  bool observe_recovery_source(const RuntimeTimedEvidence & source, const RuntimeClock & clock);
  /// 在请求前成对冻结旧 normalized/rate 和独立姿态 reference；缺项失败，不默认 hover。
  bool freeze_previous_command(
    const RuntimeControlCommandSnapshot & command, const AttitudeSnapshot & reference,
    const RuntimeClock & clock);
  /// 只创建本地 generation/意图；重复请求不重置 deadline，不修改 observed。
  bool request_handover(const RuntimeClock & clock);
  /// 记录当前 generation 的本地受理报告；ACCEPTED 不能确认模式。
  bool record_request_result(const LocalOwnershipRequestReport & report, const RuntimeClock & clock);
  /// 返回输入是否接受；确认结果由 state/recovery_confirmed 读取，不把返回 true 当切换成功。
  bool observe_feedback(const Px4ControlModeFeedbackSnapshot & feedback, const RuntimeClock & clock);
  /// 使用已冻结历史，检查首命令后才允许 ACTIVE；返回值没有可发布 command。
  RuntimeControlContinuityResult qualify_first_command(
    const RuntimeControlCommandSnapshot & candidate, const AttitudeSnapshot & reference,
    const RuntimeClock & clock);
  /// 只资格化下一离线候选，保留 source/creation；不声称真实发送/采用。
  RuntimeControlContinuityResult qualify_next_command(
    const RuntimeControlCommandSnapshot & candidate, const AttitudeSnapshot & reference,
    const RuntimeClock & clock);
  /// 无新命令/反馈时仍检验缓存来源与 deadline；所有 mutating 入口亦先运行 watchdog。
  void evaluate(const RuntimeClock & clock);
  /// 独立停止；即使 clock 错误也撤销资格并锁存 ABORT，不产生零推力。
  void abort(const std::string & reason, const RuntimeClock & clock);
  /// ABORT 下使用独立新鲜恢复源，仅产生 POSITION 意图；不执行恢复。
  bool begin_recovery(const RuntimeClock & clock);
  /// 新鲜 post-request POSITION 仅标记确认；此显式事件才清故障并回 APPROACH。
  bool acknowledge_recovery(const RuntimeClock & clock);
  /// 本地关闭，无 position 已恢复承诺。无有效 clock 仍记录 EXIT 和失败时间门。
  void exit(const std::string & reason, const RuntimeClock & clock);
  /// ABORT/EXIT + 显式确认 + 新 epoch + 新鲜 position/state/heartbeat/recovery → IDLE。
  bool reset_session(const RuntimeSessionEvidence & evidence, const RuntimeClock & clock);

  RuntimeControlOwnershipState state() const {return state_;}
  RequestedControlMode requested_mode() const {return requested_mode_;}
  ObservedPx4ControlMode observed_mode() const {return observed_mode_;}
  ControlModeRequestResult request_result() const {return request_result_;}
  OfflineControlIntent intent() const {return intent_;}
  bool terminal_output_eligible() const {return terminal_output_eligible_;}
  bool recovery_request_pending() const {return recovery_request_pending_;}
  bool recovery_confirmed() const {return recovery_confirmed_;}
  bool clock_fault_latched() const {return clock_fault_latched_;}
  std::uint64_t request_generation() const {return request_generation_;}
  const std::string & last_rejection_reason() const {return last_rejection_reason_;}
  const std::string & latched_failure_reason() const {return latched_failure_reason_;}
  const std::vector<RuntimeControlTransition> & transitions() const {return transitions_;}

private:
  struct CommandAnchor {RuntimeControlCommandSnapshot command; AttitudeSnapshot reference;};
  bool advance(const RuntimeClock & clock);
  bool watchdog(const RuntimeClock & clock);
  bool prerequisites(const RuntimeClock & clock, bool require_readiness) const;
  bool anchor_valid(const CommandAnchor & anchor, const RuntimeClock & clock) const;
  bool post_request(const Px4ControlModeFeedbackSnapshot & feedback, const RuntimeClock & request) const;
  bool reject(const std::string & reason, const RuntimeClock & clock);
  bool fail(const std::string & reason, const RuntimeClock & clock);
  void record(RuntimeControlOwnershipState to, const std::string & reason,
    const RuntimeClock & clock, bool accepted,
    RuntimeGateVerdict continuity = RuntimeGateVerdict::NOT_CHECKED);
  RuntimeControlContinuityResult qualify(const RuntimeControlCommandSnapshot & candidate,
    const AttitudeSnapshot & reference, const RuntimeClock & clock, bool first);
  RuntimeControlThresholds thresholds_;
  RuntimeControlOwnershipState state_{RuntimeControlOwnershipState::IDLE};
  RequestedControlMode requested_mode_{RequestedControlMode::NONE};
  ObservedPx4ControlMode observed_mode_{ObservedPx4ControlMode::UNKNOWN};
  ControlModeRequestResult request_result_{ControlModeRequestResult::NONE};
  OfflineControlIntent intent_{OfflineControlIntent::NONE};
  RuntimeClock last_clock_;
  RuntimeClock handover_request_;
  RuntimeClock recovery_request_;
  bool has_clock_{false};
  bool event_clock_valid_{false};
  bool clock_fault_latched_{false};
  bool terminal_output_eligible_{false};
  bool recovery_request_pending_{false};
  bool recovery_confirmed_{false};
  bool recovery_attempt_failed_{false};
  std::uint64_t request_generation_{0};
  RuntimeReadiness readiness_;
  RuntimeVehicleStateSnapshot vehicle_state_;
  RuntimeTimedEvidence heartbeat_;
  RuntimeTimedEvidence recovery_source_;
  Px4ControlModeFeedbackSnapshot latest_feedback_;
  std::optional<CommandAnchor> previous_command_;
  std::optional<CommandAnchor> active_command_;
  std::string last_rejection_reason_;
  std::string latched_failure_reason_;
  std::vector<RuntimeControlTransition> transitions_;
};
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__RUNTIME_CONTROL_OWNERSHIP_STATE_MACHINE_HPP_
