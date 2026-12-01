#include "aruco_precision_landing_cpp/runtime_control_ownership_state_machine.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace aruco_precision_landing_cpp
{
namespace
{
using State = RuntimeControlOwnershipState;
using Mode = ObservedPx4ControlMode;
using Verdict = RuntimeGateVerdict;
constexpr double kPi = 3.14159265358979323846;

bool positive(double x) {return std::isfinite(x) && x > 0.0;}
bool nonnegative(double x) {return std::isfinite(x) && x >= 0.0;}
bool clock_value(const RuntimeClock & c)
{
  return positive(c.now_s) && c.epoch > 0 && c.event_sequence > 0 && !c.reset;
}
Verdict verdict(bool value) {return value ? Verdict::PASS : Verdict::FAIL;}
bool guarded(State state)
{
  return state == State::TERMINAL_READY || state == State::HANDOVER_REQUESTED ||
         state == State::HANDOVER_CONFIRMED || state == State::TERMINAL_CONTROL;
}

bool valid_limits(const RuntimeControlThresholds & t)
{
  if (t.evidence_source.empty() || !nonnegative(t.min_normalized_thrust) ||
    !nonnegative(t.max_normalized_thrust) || t.min_normalized_thrust > t.max_normalized_thrust ||
    t.max_normalized_thrust > 1.0 || !nonnegative(t.max_normalized_thrust_jump) ||
    t.max_normalized_thrust_jump > 1.0 || !nonnegative(t.max_attitude_jump_rad) ||
    t.max_attitude_jump_rad > kPi || !positive(t.quaternion_norm_tolerance) ||
    t.quaternion_norm_tolerance >= 1.0 || !nonnegative(t.max_feedback_pair_skew_s))
  {
    return false;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    if (!nonnegative(t.max_abs_body_rate_rad_s[i]) ||
      t.max_abs_body_rate_rad_s[i] > std::numeric_limits<float>::max() ||
      !nonnegative(t.max_body_rate_jump_rad_s[i]) ||
      t.max_body_rate_jump_rad_s[i] > 2.0 * std::numeric_limits<float>::max())
    {
      return false;
    }
  }
  for (double value : {t.max_attitude_command_gap_s, t.max_command_timestamp_gap_s,
      t.max_source_timestamp_gap_s, t.max_source_age_s, t.max_command_age_s,
      t.max_attitude_age_s, t.max_feedback_age_s, t.max_vehicle_state_age_s,
      t.max_heartbeat_age_s, t.max_readiness_age_s, t.max_recovery_source_age_s,
      t.handover_timeout_s, t.recovery_timeout_s})
  {
    if (!positive(value)) {return false;}
  }
  return true;
}

bool fresh(const RuntimeTimedEvidence & e, const RuntimeClock & c, double max_age)
{
  return clock_value(c) && e.valid && !e.source.empty() && e.epoch == c.epoch &&
         e.receive_sequence > 0 && e.receive_sequence <= c.event_sequence &&
         positive(e.sample_time_s) && positive(e.receive_time_s) &&
         e.sample_time_s <= e.receive_time_s && e.receive_time_s <= c.now_s &&
         c.now_s - e.sample_time_s <= max_age;
}
bool feedback_times(const Px4ControlModeFeedbackSnapshot & f, const RuntimeClock & c,
  const RuntimeControlThresholds & t)
{
  return fresh(f.status.timing, c, t.max_feedback_age_s) &&
         fresh(f.control.timing, c, t.max_feedback_age_s) &&
         std::abs(f.status.timing.sample_time_s - f.control.timing.sample_time_s) <=
         t.max_feedback_pair_skew_s;
}

std::string command_problem(const RuntimeControlCommandSnapshot & command,
  const RuntimeClock & clock, const RuntimeControlThresholds & limits)
{
  if (!command.valid || command.evidence_source.empty() ||
    !std::isfinite(command.normalized_thrust)) {return "command missing or nonfinite";}
  if (command.normalized_thrust < limits.min_normalized_thrust ||
    command.normalized_thrust > limits.max_normalized_thrust) {return "thrust magnitude envelope";}
  for (std::size_t i = 0; i < 3; ++i) {
    if (!std::isfinite(command.body_rate_frd_rad_s[i]) ||
      std::abs(command.body_rate_frd_rad_s[i]) > limits.max_abs_body_rate_rad_s[i])
    {
      return "rate nonfinite or magnitude envelope";
    }
  }
  if (command.epoch != clock.epoch || !positive(command.source_time_s) ||
    !positive(command.command_creation_time_s) ||
    command.source_time_s > command.command_creation_time_s ||
    command.command_creation_time_s > clock.now_s)
  {
    return "command epoch or timestamp invalid";
  }
  if (clock.now_s - command.source_time_s > limits.max_source_age_s) {return "command source stale";}
  if (clock.now_s - command.command_creation_time_s > limits.max_command_age_s) {
    return "command creation stale";
  }
  return {};
}

double quaternion_norm(const std::array<double, 4> & q)
{
  // hypot 避免直接平方求和在恶意大数输入时溢出。
  return std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
}
std::string reference_problem(const AttitudeSnapshot & r,
  const RuntimeControlCommandSnapshot & command, const RuntimeClock & clock,
  const RuntimeControlThresholds & limits)
{
  if (!r.valid || r.evidence_source.empty() ||
    r.semantics != AttitudeSemantics::REFERENCE_BODY_FRD_TO_NED)
  {
    return "attitude reference missing or wrong semantics";
  }
  for (double value : r.quaternion_wxyz) {
    if (!std::isfinite(value)) {return "attitude quaternion nonfinite";}
  }
  const double norm = quaternion_norm(r.quaternion_wxyz);
  if (!positive(norm) || std::abs(norm - 1.0) > limits.quaternion_norm_tolerance) {
    return "attitude quaternion not unit";
  }
  if (r.epoch != clock.epoch || !positive(r.sample_time_s) || r.sample_time_s > clock.now_s) {
    return "attitude epoch or timestamp invalid";
  }
  if (clock.now_s - r.sample_time_s > limits.max_attitude_age_s) {return "attitude reference stale";}
  if (std::abs(r.sample_time_s - command.command_creation_time_s) > limits.max_attitude_command_gap_s) {
    return "attitude command alignment gap";
  }
  return {};
}
}  // namespace

Mode decode_observed_px4_control_mode(const Px4ControlModeFeedbackSnapshot & f,
  const RuntimeClock & clock, const RuntimeControlThresholds & limits)
{
  if (!clock_value(clock) || !valid_limits(limits)) {return Mode::INVALID;}
  if (!f.status.timing.valid || !f.control.timing.valid) {return Mode::UNKNOWN;}
  if (!feedback_times(f, clock, limits) || f.status.message_version != 4 ||
    f.control.message_version != 0) {return Mode::INVALID;}
  const auto & v = f.control;
  const bool offboard = f.status.nav_state == 14;  // VehicleStatus v4 NAVIGATION_STATE_OFFBOARD
  const bool armed = f.status.arming_state == 2;  // ARMING_STATE_ARMED
  if ((f.status.arming_state != 1 && !armed) || v.flag_armed != armed ||
    offboard != v.flag_control_offboard_enabled) {return Mode::INCONSISTENT;}
  if (!offboard || !armed || f.status.failsafe || v.flag_control_termination_enabled) {
    return Mode::UNKNOWN;
  }
  if (v.flag_control_manual_enabled || v.flag_control_auto_enabled) {return Mode::INCONSISTENT;}
  // 本机 ModeUtil/control_mode.cpp:125–160 的七个完整层级模式；不是互斥 pos/rate flags。
  const std::array<bool, 8> actual{v.flag_control_position_enabled, v.flag_control_velocity_enabled,
    v.flag_control_altitude_enabled, v.flag_control_climb_rate_enabled,
    v.flag_control_acceleration_enabled, v.flag_control_attitude_enabled,
    v.flag_control_rates_enabled, v.flag_control_allocation_enabled};
  const std::array<std::array<bool, 8>, 7> patterns{{
    {{true, true, true, true, true, true, true, true}},
    {{false, true, true, true, true, true, true, true}},
    {{false, false, false, false, true, true, true, true}},
    {{false, false, false, false, false, true, true, true}},
    {{false, false, false, false, false, false, true, true}},
    {{false, false, false, false, false, false, false, true}},
    {{false, false, false, false, false, false, false, false}}}};
  for (std::size_t i = 0; i < patterns.size(); ++i) {
    if (actual == patterns[i]) {
      return i == 0 ? Mode::POSITION : (i == 4 ? Mode::BODY_RATE : Mode::UNKNOWN);
    }
  }
  return Mode::INCONSISTENT;
}

RuntimeControlOwnershipStateMachine::RuntimeControlOwnershipStateMachine(RuntimeControlThresholds t)
: thresholds_(std::move(t)) {}

bool RuntimeControlOwnershipStateMachine::anchor_valid(
  const CommandAnchor & anchor, const RuntimeClock & clock) const
{
  return command_problem(anchor.command, clock, thresholds_).empty() &&
         reference_problem(anchor.reference, anchor.command, clock, thresholds_).empty();
}
bool RuntimeControlOwnershipStateMachine::prerequisites(const RuntimeClock & clock, bool ready) const
{
  return fresh(vehicle_state_.timing, clock, thresholds_.max_vehicle_state_age_s) &&
         fresh(heartbeat_, clock, thresholds_.max_heartbeat_age_s) &&
         fresh(recovery_source_, clock, thresholds_.max_recovery_source_age_s) &&
         (!ready || (readiness_.terminal_ready && readiness_.exclusive_owner_condition &&
         fresh(readiness_.timing, clock, thresholds_.max_readiness_age_s)));
}
void RuntimeControlOwnershipStateMachine::record(State to, const std::string & reason,
  const RuntimeClock & clock, bool accepted, Verdict continuity)
{
  RuntimeControlGateSnapshot gates;
  gates.configuration = verdict(valid_limits(thresholds_));
  gates.clock = verdict(event_clock_valid_);
  const bool ready_fresh = fresh(readiness_.timing, clock, thresholds_.max_readiness_age_s);
  gates.readiness = verdict(ready_fresh && readiness_.terminal_ready);
  gates.ownership = verdict(ready_fresh && readiness_.exclusive_owner_condition);
  const Mode mode = decode_observed_px4_control_mode(latest_feedback_, clock, thresholds_);
  gates.feedback = verdict(mode == Mode::POSITION || mode == Mode::BODY_RATE);
  gates.vehicle_state = verdict(fresh(vehicle_state_.timing, clock, thresholds_.max_vehicle_state_age_s));
  gates.heartbeat = verdict(fresh(heartbeat_, clock, thresholds_.max_heartbeat_age_s));
  gates.recovery_source = verdict(fresh(recovery_source_, clock, thresholds_.max_recovery_source_age_s));
  const auto & anchor = active_command_ ? active_command_ : previous_command_;
  if (anchor) {gates.previous_command = verdict(anchor_valid(*anchor, clock));}
  gates.continuity = continuity;
  transitions_.push_back({state_, to, reason, clock, request_generation_, requested_mode_,
    observed_mode_, request_result_, intent_, gates, accepted, terminal_output_eligible_});
  state_ = to;
}
bool RuntimeControlOwnershipStateMachine::reject(const std::string & reason, const RuntimeClock & clock)
{
  last_rejection_reason_ = reason;
  record(state_, reason, clock, false);
  return false;
}
bool RuntimeControlOwnershipStateMachine::fail(const std::string & reason, const RuntimeClock & clock)
{
  terminal_output_eligible_ = false;
  if (state_ == State::EXIT) {return reject(reason, clock);}
  if (latched_failure_reason_.empty()) {latched_failure_reason_ = reason;}
  last_rejection_reason_ = reason;
  if (recovery_request_pending_ || recovery_confirmed_) {recovery_attempt_failed_ = true;}
  recovery_request_pending_ = recovery_confirmed_ = false;
  intent_ = OfflineControlIntent::NONE;
  requested_mode_ = RequestedControlMode::NONE;
  // 原 request_result 保留，不能将明确拒绝改写为 NONE。
  record(State::ABORT, reason, clock, false);
  previous_command_.reset();
  active_command_.reset();
  return false;
}
bool RuntimeControlOwnershipStateMachine::advance(const RuntimeClock & clock)
{
  event_clock_valid_ = clock_value(clock) && (!has_clock_ ||
    (clock.epoch == last_clock_.epoch && clock.now_s >= last_clock_.now_s &&
    clock.event_sequence > last_clock_.event_sequence));
  if (!event_clock_valid_) {
    clock_fault_latched_ = true;
    observed_mode_ = Mode::UNKNOWN;
    return fail("clock invalid, reset, epoch mismatch or event regression", clock);
  }
  last_clock_ = clock;
  has_clock_ = true;
  if (!valid_limits(thresholds_)) {return fail("configuration invalid", clock);}
  if (clock_fault_latched_) {return reject("clock fault latched; explicit new-epoch reset required", clock);}
  return watchdog(clock);
}
bool RuntimeControlOwnershipStateMachine::watchdog(const RuntimeClock & clock)
{
  // observed 是当前反馈的资格化结果，不是持久模式记忆。即使已 ABORT/EXIT，
  // 或随后以更高优先级的 deadline 故障返回，也必须让过期反馈立即变 UNKNOWN。
  // 只重验原快照，不刷新它的 source/receive 时间或伪造 PX4 模式。
  const Mode mode = decode_observed_px4_control_mode(latest_feedback_, clock, thresholds_);
  const bool feedback_valid = feedback_times(latest_feedback_, clock, thresholds_) &&
    mode != Mode::INVALID && mode != Mode::INCONSISTENT;
  observed_mode_ = feedback_valid ? mode : Mode::UNKNOWN;
  if ((state_ == State::HANDOVER_REQUESTED || state_ == State::HANDOVER_CONFIRMED) &&
    clock.now_s - handover_request_.now_s > thresholds_.handover_timeout_s)
  {
    return fail("handover timeout", clock);
  }
  if (state_ == State::ABORT && (recovery_request_pending_ || recovery_confirmed_)) {
    if (recovery_request_pending_ &&
      clock.now_s - recovery_request_.now_s > thresholds_.recovery_timeout_s)
    {
      return fail("recovery timeout; explicit new session required", clock);
    }
    if (!prerequisites(clock, false)) {return fail("recovery source/state/heartbeat stale or invalid", clock);}
    if (recovery_confirmed_ && observed_mode_ != Mode::POSITION)
    {
      observed_mode_ = Mode::UNKNOWN;
      return fail("confirmed recovery feedback lost", clock);
    }
  }
  if (!guarded(state_)) {return true;}
  if (!fresh(readiness_.timing, clock, thresholds_.max_readiness_age_s)) {
    return fail("readiness evidence stale or invalid", clock);
  }
  if (!readiness_.exclusive_owner_condition) {return fail("ownership prerequisite lost", clock);}
  if (!readiness_.terminal_ready) {return fail("readiness lost", clock);}
  if (!fresh(recovery_source_, clock, thresholds_.max_recovery_source_age_s)) {
    return fail("recovery source stale or invalid", clock);
  }
  if (!fresh(vehicle_state_.timing, clock, thresholds_.max_vehicle_state_age_s)) {
    return fail("vehicle state stale or invalid", clock);
  }
  if (!fresh(heartbeat_, clock, thresholds_.max_heartbeat_age_s)) {return fail("heartbeat stale or invalid", clock);}
  if (!feedback_valid) {
    observed_mode_ = Mode::UNKNOWN;
    return fail("feedback stale or invalid", clock);
  }
  if ((state_ == State::TERMINAL_READY && mode != Mode::POSITION) ||
    ((state_ == State::HANDOVER_CONFIRMED || state_ == State::TERMINAL_CONTROL) && mode != Mode::BODY_RATE))
  {
    observed_mode_ = mode;
    return fail("observed mode lost", clock);
  }
  const auto & anchor = state_ == State::TERMINAL_CONTROL ? active_command_ : previous_command_;
  if (anchor) {
    auto reason = command_problem(anchor->command, clock, thresholds_);
    if (reason.empty()) {reason = reference_problem(anchor->reference, anchor->command, clock, thresholds_);}
    if (!reason.empty()) {return fail(reason, clock);}
  } else if (state_ != State::TERMINAL_READY) {
    return fail("command anchor missing", clock);
  }
  return true;
}

bool RuntimeControlOwnershipStateMachine::start_approach(const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ != State::IDLE) {return reject("start_approach requires IDLE", clock);}
  requested_mode_ = RequestedControlMode::POSITION;
  record(State::APPROACH_CONTROL, "local approach session started", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::observe_vehicle_state(
  const RuntimeVehicleStateSnapshot & state, const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ == State::EXIT) {return reject("EXIT is closed", clock);}
  vehicle_state_ = state;
  if (!fresh(state.timing, clock, thresholds_.max_vehicle_state_age_s)) {
    return guarded(state_) || recovery_request_pending_ || recovery_confirmed_ ?
           fail("vehicle state stale or invalid", clock) : reject("vehicle state stale or invalid", clock);
  }
  record(state_, "vehicle state observed", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::observe_heartbeat(
  const RuntimeTimedEvidence & heartbeat, const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ == State::EXIT) {return reject("EXIT is closed", clock);}
  heartbeat_ = heartbeat;
  if (!fresh(heartbeat, clock, thresholds_.max_heartbeat_age_s)) {
    return guarded(state_) || recovery_request_pending_ || recovery_confirmed_ ?
           fail("heartbeat stale or invalid", clock) : reject("heartbeat stale or invalid", clock);
  }
  record(state_, "heartbeat observed; command source time unchanged", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::observe_recovery_source(
  const RuntimeTimedEvidence & source, const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ == State::EXIT) {return reject("EXIT is closed", clock);}
  recovery_source_ = source;
  if (!fresh(source, clock, thresholds_.max_recovery_source_age_s)) {
    return guarded(state_) || recovery_request_pending_ || recovery_confirmed_ ?
           fail("recovery source stale or invalid", clock) : reject("recovery source stale or invalid", clock);
  }
  record(state_, "independent position recovery source observed", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::set_terminal_ready(
  const RuntimeReadiness & readiness, const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ != State::APPROACH_CONTROL && !guarded(state_)) {
    return reject("readiness event not legal in this state", clock);
  }
  readiness_ = readiness;
  if (!prerequisites(clock, true)) {
    return guarded(state_) ? fail("readiness/ownership/source gate failed", clock) :
           reject("readiness/ownership/source gate failed", clock);
  }
  if (state_ == State::APPROACH_CONTROL) {
    if (decode_observed_px4_control_mode(latest_feedback_, clock, thresholds_) != Mode::POSITION) {
      return reject("readiness requires observed POSITION", clock);
    }
    record(State::TERMINAL_READY, "all readiness fixture gates satisfied", clock, true);
  } else {
    record(state_, "readiness evidence refreshed without command refresh", clock, true);
  }
  return true;
}
bool RuntimeControlOwnershipStateMachine::freeze_previous_command(
  const RuntimeControlCommandSnapshot & command, const AttitudeSnapshot & reference,
  const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ != State::TERMINAL_READY) {return reject("anchor freeze requires TERMINAL_READY", clock);}
  CommandAnchor anchor{command, reference};
  if (!anchor_valid(anchor, clock)) {return fail("previous command/reference invalid", clock);}
  previous_command_ = anchor;
  record(state_, "previous output and same-semantic reference frozen", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::request_handover(const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ != State::TERMINAL_READY) {return reject("handover requires TERMINAL_READY; deadline unchanged", clock);}
  if (!previous_command_ || !anchor_valid(*previous_command_, clock) || !prerequisites(clock, true) ||
    observed_mode_ != Mode::POSITION) {return reject("handover prerequisite or previous output missing", clock);}
  if (request_generation_ == std::numeric_limits<std::uint64_t>::max()) {return fail("request generation exhausted", clock);}
  ++request_generation_;
  handover_request_ = clock;
  requested_mode_ = RequestedControlMode::BODY_RATE;
  request_result_ = ControlModeRequestResult::PENDING;
  intent_ = OfflineControlIntent::REQUEST_BODY_RATE;
  record(State::HANDOVER_REQUESTED, "body-rate request intent only", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::record_request_result(
  const LocalOwnershipRequestReport & report, const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  const bool handover_session = state_ == State::HANDOVER_REQUESTED ||
    state_ == State::HANDOVER_CONFIRMED || state_ == State::TERMINAL_CONTROL;
  const bool recovery_session = state_ == State::ABORT &&
    (recovery_request_pending_ || recovery_confirmed_);
  // 反馈可能先于本地 adapter 报告到达；当前 generation 的迟到拒绝仍须撤销资格。
  if ((!handover_session && !recovery_session) ||
    report.request_generation != request_generation_ || report.request_generation == 0 ||
    request_result_ != ControlModeRequestResult::PENDING ||
    (report.result != ControlModeRequestResult::ACCEPTED && report.result != ControlModeRequestResult::REJECTED))
  {
    return reject("request report illegal, duplicate or wrong local generation", clock);
  }
  request_result_ = report.result;
  if (report.result == ControlModeRequestResult::REJECTED) {return fail("local request explicitly rejected", clock);}
  record(state_, "local request accepted; observed mode unchanged", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::post_request(
  const Px4ControlModeFeedbackSnapshot & feedback, const RuntimeClock & request) const
{
  // 仅 receipt 顺序无法证明相等源时间属于请求之后；无 PX4 request id 可供匹配。
  return feedback.status.timing.sample_time_s > request.now_s &&
         feedback.control.timing.sample_time_s > request.now_s &&
         feedback.status.timing.receive_sequence > request.event_sequence &&
         feedback.control.timing.receive_sequence > request.event_sequence;
}
bool RuntimeControlOwnershipStateMachine::observe_feedback(
  const Px4ControlModeFeedbackSnapshot & feedback, const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ == State::EXIT) {return reject("EXIT is closed", clock);}
  const Mode decoded = decode_observed_px4_control_mode(feedback, clock, thresholds_);
  const bool replay = latest_feedback_.status.timing.valid && latest_feedback_.control.timing.valid &&
    (feedback.status.timing.sample_time_s < latest_feedback_.status.timing.sample_time_s ||
    feedback.control.timing.sample_time_s < latest_feedback_.control.timing.sample_time_s ||
    feedback.status.timing.receive_sequence < latest_feedback_.status.timing.receive_sequence ||
    feedback.control.timing.receive_sequence < latest_feedback_.control.timing.receive_sequence);
  if (!feedback_times(feedback, clock, thresholds_) || decoded == Mode::INVALID ||
    decoded == Mode::INCONSISTENT || replay)
  {
    observed_mode_ = Mode::UNKNOWN;
    latest_feedback_ = {};
    return guarded(state_) || recovery_request_pending_ || recovery_confirmed_ ?
           fail("feedback invalid, stale, inconsistent or replayed", clock) :
           reject("feedback invalid, stale, inconsistent or replayed", clock);
  }
  latest_feedback_ = feedback;
  observed_mode_ = decoded;
  if (guarded(state_) && (feedback.status.failsafe || feedback.status.arming_state != 2)) {
    return fail("failsafe or armed prerequisite lost", clock);
  }
  if (state_ == State::HANDOVER_CONFIRMED || state_ == State::TERMINAL_CONTROL) {
    if (decoded != Mode::BODY_RATE) {return fail("observed body-rate mode lost", clock);}
  }
  if (state_ == State::TERMINAL_READY && decoded != Mode::POSITION) {return fail("observed position mode lost", clock);}
  if (state_ == State::HANDOVER_REQUESTED && decoded == Mode::BODY_RATE) {
    if (!post_request(feedback, handover_request_)) {return reject("feedback is not strictly after handover request", clock);}
    intent_ = OfflineControlIntent::NONE;
    record(State::HANDOVER_CONFIRMED, "post-request body-rate feedback; first command still required", clock, true);
    return true;
  }
  if (state_ == State::ABORT && recovery_request_pending_ && decoded == Mode::POSITION) {
    if (!post_request(feedback, recovery_request_)) {return reject("feedback is not strictly after recovery request", clock);}
    recovery_request_pending_ = false;
    recovery_confirmed_ = true;
    intent_ = OfflineControlIntent::NONE;
    record(state_, "position feedback confirmed; explicit recovery acknowledgement required", clock, true);
    return true;
  }
  if (state_ == State::ABORT && recovery_confirmed_ && decoded != Mode::POSITION) {
    return fail("confirmed recovery mode lost", clock);
  }
  record(state_, "feedback observed independently of request result", clock, true);
  return true;
}

RuntimeControlContinuityResult RuntimeControlOwnershipStateMachine::qualify(
  const RuntimeControlCommandSnapshot & candidate, const AttitudeSnapshot & reference,
  const RuntimeClock & clock, bool first)
{
  RuntimeControlContinuityResult result;
  if (!advance(clock)) {result.reason = last_rejection_reason_; return result;}
  if (state_ != (first ? State::HANDOVER_CONFIRMED : State::TERMINAL_CONTROL)) {
    result.reason = "command qualification event illegal in current state";
    if (guarded(state_)) {fail(result.reason, clock);} else {reject(result.reason, clock);}
    return result;
  }
  const auto reject_candidate = [&](const std::string & reason) {
      result.reason = reason;
      fail(reason, clock);
      transitions_.back().gates.continuity = Verdict::FAIL;
      return result;
    };
  const auto & anchor = first ? previous_command_ : active_command_;
  if (!anchor || !anchor_valid(*anchor, clock)) {return reject_candidate("qualified history missing or stale");}
  const auto & old = anchor->command;
  std::string reason = command_problem(candidate, clock, thresholds_);
  if (reason.empty()) {reason = reference_problem(reference, candidate, clock, thresholds_);}
  if (!reason.empty()) {return reject_candidate(reason);}
  if (candidate.request_generation != request_generation_ ||
    candidate.command_creation_time_s <= handover_request_.now_s ||
    candidate.command_creation_time_s <= old.command_creation_time_s ||
    candidate.source_time_s < old.source_time_s)
  {
    return reject_candidate("candidate generation or source/creation ordering invalid");
  }
  result.timestamp_gap = candidate.command_creation_time_s - old.command_creation_time_s >
    thresholds_.max_command_timestamp_gap_s ||
    candidate.source_time_s - old.source_time_s > thresholds_.max_source_timestamp_gap_s;
  result.thrust_jump = std::abs(candidate.normalized_thrust - old.normalized_thrust) >
    thresholds_.max_normalized_thrust_jump;
  for (std::size_t i = 0; i < 3; ++i) {
    result.body_rate_jump[i] = std::abs(candidate.body_rate_frd_rad_s[i] - old.body_rate_frd_rad_s[i]) >
      thresholds_.max_body_rate_jump_rad_s[i];
  }
  const auto & q_old = anchor->reference.quaternion_wxyz;
  const auto & q_new = reference.quaternion_wxyz;
  const double norm_old = quaternion_norm(q_old);
  const double norm_new = quaternion_norm(q_new);
  double dot = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {dot += (q_old[i] / norm_old) * (q_new[i] / norm_new);}
  const double angle = 2.0 * std::acos(std::clamp(std::abs(dot), 0.0, 1.0));
  result.attitude_jump = !std::isfinite(angle) || angle > thresholds_.max_attitude_jump_rad;
  if (result.timestamp_gap) {return reject_candidate("source/creation timestamp gap exceeds threshold");}
  if (result.thrust_jump) {return reject_candidate("normalized thrust jump exceeds threshold");}
  if (std::any_of(result.body_rate_jump.begin(), result.body_rate_jump.end(), [](bool x) {return x;})) {
    return reject_candidate("body-rate jump exceeds threshold");
  }
  if (result.attitude_jump) {return reject_candidate("attitude reference jump exceeds threshold");}
  active_command_ = CommandAnchor{candidate, reference};
  terminal_output_eligible_ = true;
  intent_ = OfflineControlIntent::NONE;
  result.valid = true;
  result.reason = first ? "first command qualified offline" : "next command qualified offline";
  record(State::TERMINAL_CONTROL, result.reason, clock, true, Verdict::PASS);
  return result;
}
RuntimeControlContinuityResult RuntimeControlOwnershipStateMachine::qualify_first_command(
  const RuntimeControlCommandSnapshot & c, const AttitudeSnapshot & r, const RuntimeClock & clock)
{
  return qualify(c, r, clock, true);
}
RuntimeControlContinuityResult RuntimeControlOwnershipStateMachine::qualify_next_command(
  const RuntimeControlCommandSnapshot & c, const AttitudeSnapshot & r, const RuntimeClock & clock)
{
  return qualify(c, r, clock, false);
}
void RuntimeControlOwnershipStateMachine::evaluate(const RuntimeClock & clock)
{
  if (advance(clock)) {record(state_, "watchdog evaluated without refreshing inputs", clock, true);}
}
void RuntimeControlOwnershipStateMachine::abort(const std::string & reason, const RuntimeClock & clock)
{
  advance(clock);
  fail(reason.empty() ? "explicit abort" : reason, clock);
}
bool RuntimeControlOwnershipStateMachine::begin_recovery(const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ != State::ABORT || recovery_request_pending_ || recovery_confirmed_ || recovery_attempt_failed_) {
    return reject("recovery event illegal/duplicate/failed; deadline unchanged", clock);
  }
  if (!prerequisites(clock, false)) {return reject("independent recovery source/state/heartbeat unavailable", clock);}
  if (request_generation_ == std::numeric_limits<std::uint64_t>::max()) {return reject("request generation exhausted", clock);}
  ++request_generation_;
  recovery_request_ = clock;
  requested_mode_ = RequestedControlMode::POSITION;
  request_result_ = ControlModeRequestResult::PENDING;
  intent_ = OfflineControlIntent::REQUEST_POSITION;
  recovery_request_pending_ = true;
  record(state_, "independent position recovery request intent only", clock, true);
  return true;
}
bool RuntimeControlOwnershipStateMachine::acknowledge_recovery(const RuntimeClock & clock)
{
  if (!advance(clock)) {return false;}
  if (state_ != State::ABORT || !recovery_confirmed_ || recovery_attempt_failed_ ||
    !prerequisites(clock, false) ||
    decode_observed_px4_control_mode(latest_feedback_, clock, thresholds_) != Mode::POSITION)
  {
    return reject("explicit recovery lacks fresh confirmed position evidence", clock);
  }
  readiness_ = {};
  previous_command_.reset();
  active_command_.reset();
  recovery_confirmed_ = false;
  latched_failure_reason_.clear();
  last_rejection_reason_.clear();
  requested_mode_ = RequestedControlMode::POSITION;
  request_result_ = ControlModeRequestResult::NONE;
  intent_ = OfflineControlIntent::NONE;
  record(State::APPROACH_CONTROL, "explicit recovery acknowledged; new readiness and anchor required", clock, true);
  return true;
}
void RuntimeControlOwnershipStateMachine::exit(const std::string & reason, const RuntimeClock & clock)
{
  advance(clock);
  terminal_output_eligible_ = false;
  recovery_request_pending_ = recovery_confirmed_ = false;
  previous_command_.reset();
  active_command_.reset();
  requested_mode_ = RequestedControlMode::NONE;
  intent_ = OfflineControlIntent::CLOSED;
  record(State::EXIT, reason.empty() ? "local close only" : reason, clock, true);
}
bool RuntimeControlOwnershipStateMachine::reset_session(
  const RuntimeSessionEvidence & e, const RuntimeClock & clock)
{
  if (state_ != State::ABORT && state_ != State::EXIT) {
    // 非法 reset 不能绕开 active 时钟/年龄门，也不能同一次调用先故障再自动复位。
    if (!advance(clock)) {return false;}
    return guarded(state_) ? fail("reset requires latched ABORT or EXIT", clock) :
           reject("reset requires latched ABORT or EXIT", clock);
  }
  event_clock_valid_ = clock_value(clock) && (!has_clock_ || clock.epoch > last_clock_.epoch);
  if (!e.explicit_reset_acknowledged ||
    !event_clock_valid_ || !valid_limits(thresholds_) ||
    decode_observed_px4_control_mode(e.feedback, clock, thresholds_) != Mode::POSITION ||
    !fresh(e.vehicle_state.timing, clock, thresholds_.max_vehicle_state_age_s) ||
    !fresh(e.heartbeat, clock, thresholds_.max_heartbeat_age_s) ||
    !fresh(e.recovery_source, clock, thresholds_.max_recovery_source_age_s))
  {
    return reject("new session requires explicit acknowledgement, new epoch and fresh position evidence", clock);
  }
  last_clock_ = clock;
  has_clock_ = true;
  clock_fault_latched_ = false;
  latest_feedback_ = e.feedback;
  observed_mode_ = decode_observed_px4_control_mode(e.feedback, clock, thresholds_);
  vehicle_state_ = e.vehicle_state;
  heartbeat_ = e.heartbeat;
  recovery_source_ = e.recovery_source;
  readiness_ = {};
  previous_command_.reset();
  active_command_.reset();
  handover_request_ = recovery_request_ = {};
  terminal_output_eligible_ = false;
  recovery_request_pending_ = recovery_confirmed_ = recovery_attempt_failed_ = false;
  requested_mode_ = RequestedControlMode::NONE;
  request_result_ = ControlModeRequestResult::NONE;
  intent_ = OfflineControlIntent::NONE;
  last_rejection_reason_.clear();
  latched_failure_reason_.clear();
  // 不清 request_generation_ 与日志，避免新会话复用旧请求身份。
  record(State::IDLE, "explicit new-epoch session reset; no flight action", clock, true);
  return true;
}
}  // namespace aruco_precision_landing_cpp
