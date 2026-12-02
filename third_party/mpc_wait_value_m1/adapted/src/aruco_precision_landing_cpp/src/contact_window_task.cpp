// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_window_task.hpp"
#include "aruco_precision_landing_cpp/wait_qualification_adapter.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace aruco_precision_landing_cpp
{
// External WAIT is five feedback-driven Isaac ticks. ContactWindowTask never
// advances its synthetic plant while a queried generation/time token is open.
static constexpr double kExternalWaitPeriodS = 0.05;
static constexpr double kExternalPhysicsStepS = 0.01;
static_assert(kExternalWaitPeriodS / kExternalPhysicsStepS == 5.0,
  "WAIT must consume exactly five external observations");
namespace
{
using State = ContactWindowState;
using Owner = RuntimeControlOwnershipState;
bool same_control(const TerminalNominalControl & a, const TerminalNominalControl & b)
{return TerminalNominalModel::pack_control(a) == TerminalNominalModel::pack_control(b);}
bool same_record(const ContactAdoptedControl & a, const ContactAdoptedControl & b)
{return same_control(a.control, b.control) && a.adopted_time_s == b.adopted_time_s &&
  a.epoch == b.epoch && a.sequence == b.sequence;}
bool same_dispatch(const ContactWindowDispatch & a, const ContactWindowDispatch & b)
{return a.epoch == b.epoch && a.binder_generation == b.binder_generation &&
  a.owner_generation == b.owner_generation && a.request_sequence == b.request_sequence &&
  a.creation_time_s == b.creation_time_s && a.adoption_time_s == b.adoption_time_s && a.hold_end_s == b.hold_end_s;}
bool same_external_receipt(const ExternalChoiceReceipt & a, const ExternalChoiceReceipt & b)
{
  return a.epoch == b.epoch && a.clock_sequence == b.clock_sequence &&
    a.request_sequence == b.request_sequence && a.owner_generation == b.owner_generation &&
    a.binder_generation == b.binder_generation &&
    a.prediction_generation == b.prediction_generation &&
    a.source_sequence == b.source_sequence && a.point_index == b.point_index &&
    a.now_s == b.now_s &&
    a.endpoint_s == b.endpoint_s && a.deadline_s == b.deadline_s && a.state == b.state &&
    a.guard_provenance == b.guard_provenance;
}
bool same_wait_identity(const WaitEvidenceIdentity & a, const ExternalChoiceReceipt & b)
{
  return a.epoch == b.epoch && a.clock_sequence == b.clock_sequence &&
    a.request_sequence == b.request_sequence && a.owner_generation == b.owner_generation &&
    a.binder_generation == b.binder_generation && a.prediction_generation == b.prediction_generation &&
    a.source_sequence == b.source_sequence && a.point_index == b.point_index &&
    a.prepared_time_s == b.now_s;
}
Eigen::Quaterniond reference_q(const AttitudeSnapshot & r)
{return {r.quaternion_wxyz[0], r.quaternion_wxyz[1], r.quaternion_wxyz[2], r.quaternion_wxyz[3]};}
bool valid_reference(const AttitudeSnapshot & r, const RuntimeClock & c)
{
  TerminalNominalState x; x.orientation_body_frd_to_ned = reference_q(r);
  return r.valid && !r.evidence_source.empty() && r.semantics == AttitudeSemantics::REFERENCE_BODY_FRD_TO_NED &&
    r.epoch == c.epoch && r.sample_time_s == c.now_s && TerminalNominalModel::validate_state(x);
}
ContactWindowPolicy checked(ContactWindowPolicy p)
{
  const auto positive = [](double x) {return std::isfinite(x) && x > 0;};
  if (p.confirmation_count == 0 || p.confirmation_count > 20 || !positive(p.maximum_wait_s) ||
    !positive(p.maximum_recovery_s) || !positive(p.mission_deadline_s) ||
    !positive(p.thrust_scale_n) || p.evidence_source.empty())
  {throw std::invalid_argument("explicit offline window policy invalid");}
  return p;
}
}
ContactWindowTask::ContactWindowTask(std::uint64_t epoch, ContactWindowPolicy policy,
  ContactPredictionPurpose purpose, std::string expected_derived_proof_sha256,
  ContactOfflinePredictionValidator offline_validator)
: policy_(checked(std::move(policy))), purpose_(purpose),
  expected_derived_proof_sha256_(std::move(expected_derived_proof_sha256)),
  binder_(epoch, purpose_, expected_derived_proof_sha256_, std::move(offline_validator)), epoch_(epoch) {}

bool ContactWindowTask::advance(const RuntimeClock & c, bool new_tick)
{
  if (!std::isfinite(c.now_s) || c.now_s <= 0 || c.epoch != epoch_ || c.event_sequence == 0 || c.reset ||
    (has_clock_ && (c.event_sequence <= last_clock_.event_sequence || c.now_s < last_clock_.now_s ||
    (new_tick && c.now_s == last_clock_.now_s && !allow_dispatch_tick_)))) {return false;}
  last_clock_ = c; has_clock_ = true; if (new_tick) {allow_dispatch_tick_ = false;} return true;
}
void ContactWindowTask::abort(const std::string & reason,
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock)
{
  if (owner_ && owner_ != &owner) {owner_->abort("task owner instance changed", clock);}
  if (!owner_) {owner_ = &owner;}
  binder_.reset(epoch_); pending_time_.reset(); locked_time_.reset(); confirmations_ = 0;
  dispatch_.reset(); last_adopted_.reset(); last_hold_end_.reset(); allow_dispatch_tick_ = false;
  last_emitted_.reset(); external_choice_.reset(); state_ = State::ABORT; reason_ = reason.empty() ? "manual abort" : reason;
  owner.abort(reason_, clock);
}
void ContactWindowTask::recover(const std::string & reason,
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock)
{
  binder_.reset(epoch_); pending_time_.reset(); locked_time_.reset(); confirmations_ = 0;
  dispatch_.reset(); last_adopted_.reset(); last_hold_end_.reset(); allow_dispatch_tick_ = false;
  last_emitted_.reset(); external_choice_.reset(); recovery_start_ = clock.now_s; state_ = State::RECOVER; reason_ = reason;
  // owner自己失败时已清资格；不再用相同event重复advance制造假clock故障。
  if (owner.state() != Owner::ABORT && owner.state() != Owner::EXIT) {owner.abort(reason, clock);}
}

void ContactWindowTask::commit_bound_witness(const ContactTerminalWitness & witness,
  const AttitudeSnapshot & reference, const std::optional<ContactAdoptedControl> & delayed,
  const std::optional<ContactCandidateRolloutResult> & prefix,
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock,
  ContactWindowEvaluation & out)
{
  if (owner.state() == Owner::TERMINAL_READY) {
    if (owner.request_handover(clock)) {reason_ = "fixed contact time committed; body-rate intent only";}
    else {recover("handover request rejected", owner, clock);}
  } else if (owner.state() == Owner::HANDOVER_CONFIRMED || owner.state() == Owner::TERMINAL_CONTROL) {
    if (delayed) {
      if (!prefix) {recover("delayed prefix identity missing", owner, clock); return;}
      const auto & times = witness.request.trajectory.node_times_s;
      const ContactWindowDispatch identity{epoch_, binder_.generation(), owner.request_generation(),
        witness.request.request_sequence, clock.now_s, witness.initial.now_s,
        witness.request.trajectory.epoch_origin_s + times.at(2)};
      dispatch_ = PendingDispatch{identity, witness, *delayed, reference};
      out.dispatch = identity; out.pending_evidence = witness; out.retained_prefix = *prefix;
      out.retained_control_until_s = identity.adoption_time_s;
      reason_ = "validated dispatch pending independent receipt"; owner.evaluate(clock);
      if (owner.state() == Owner::ABORT || owner.state() == Owner::EXIT) {
        recover("owner watchdog failed", owner, clock);
      }
      return;
    }
    const auto control = witness.solve.candidate->u[0];
    RuntimeControlCommandSnapshot command;
    command.normalized_thrust = control.collective_thrust_n / policy_.thrust_scale_n;
    for (std::size_t k=0; k<3; ++k) {command.body_rate_frd_rad_s[k] = control.body_rate_sp_frd_radps(k);}
    command.source_time_s = witness.packet.origin_time_s; command.command_creation_time_s = clock.now_s;
    command.epoch = epoch_; command.request_generation = owner.request_generation(); command.valid = true;
    command.evidence_source = policy_.evidence_source; out.evidence = witness;
    const auto qualification = owner.state() == Owner::HANDOVER_CONFIRMED ?
      owner.qualify_first_command(command, reference, clock) : owner.qualify_next_command(command, reference, clock);
    if (qualification.valid && owner.terminal_output_eligible()) {
      out.command = control; last_emitted_ = control; reason_ = qualification.reason;
    } else {out.evidence.reset(); recover(qualification.reason, owner, clock);}
  } else {reason_ = "fixed contact time committed; awaiting independent activation/feedback"; owner.evaluate(clock);}
  if (state_ != State::RECOVER && (owner.state() == Owner::ABORT || owner.state() == Owner::EXIT)) {
    out.command.reset(); out.evidence.reset(); recover("owner watchdog failed", owner, clock);
  }
}
bool ContactWindowTask::acknowledge_recovery(
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock)
{
  if (owner_ && owner_ != &owner) {abort("task owner instance changed", owner, clock); return false;}
  if (state_ != State::RECOVER) {return false;}
  if (!advance(clock, false)) {abort("recovery clock invalid", owner, clock); return false;}
  if (clock.now_s >= policy_.mission_deadline_s ||
    clock.now_s - *recovery_start_ >= policy_.maximum_recovery_s)
  {abort("recovery or mission deadline", owner, clock); return false;}
  if (!owner.acknowledge_recovery(clock)) {return false;}
  state_ = State::WAIT; wait_start_ = clock.now_s; recovery_start_.reset(); reason_ = "independent recovery acknowledged";
  return true;
}
ContactWindowEvaluation ContactWindowTask::accept_dispatch(const ContactWindowReceipt & receipt,
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock)
{
  const auto started = std::chrono::steady_clock::now(); ContactWindowEvaluation out;
  const auto finish = [&]() {
      out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
      if (out.elapsed_s > TerminalNominalModel::kNominalDtS && state_ == State::COMMIT) {
        recover("receipt wall deadline", owner, clock); out.command.reset(); out.evidence.reset();
      }
      out.state = state_; out.reason = reason_; out.terminal_time_s = locked_time_; out.intent = owner.intent();
      return std::move(out);
    };
  if (owner_ != &owner) {abort("task owner instance changed", owner, clock); return finish();}
  if (state_ == State::ABORT) {return finish();}
  if (!advance(clock, false)) {abort("receipt clock invalid", owner, clock); return finish();}
  if (clock.now_s >= policy_.mission_deadline_s) {abort("receipt mission deadline", owner, clock); return finish();}
  // 已撤销的 receipt 不得覆盖首个故障原因或重启独立恢复计时。
  if (state_ == State::RECOVER) {return finish();}
  if (state_ != State::COMMIT || !dispatch_ ||
    !same_dispatch(receipt.dispatch, dispatch_->identity) || clock.now_s != dispatch_->identity.adoption_time_s ||
    dispatch_->identity.binder_generation != binder_.generation() ||
    dispatch_->identity.owner_generation != owner.request_generation() ||
    !same_record(receipt.previous, dispatch_->previous) ||
    receipt.previous.sequence == std::numeric_limits<std::uint64_t>::max() ||
    receipt.consumer_sequence != receipt.previous.sequence + 1 || !valid_reference(receipt.reference, clock))
  {recover("receipt identity/time/cache/reference invalid", owner, clock); return finish();}
  const auto & expected = dispatch_->witness.initial; const auto & current = receipt.current;
  const auto & a = current.execution; const auto & b = expected.execution;
  const std::array<double,4> radii{a.uav.position_m,a.uav.velocity_mps,a.uav.orientation_rad,a.uav.angular_velocity_radps};
  const auto finite_radius = [](double r) {return std::isfinite(r) && r >= 0;};
  if (current.clock != expected.clock || current.epoch != epoch_ ||
    current.expected_generation != expected.expected_generation || current.source_sequence != expected.source_sequence ||
    current.point_index != expected.point_index || current.now_s != clock.now_s ||
    current.execution_anchor_time_s != clock.now_s || current.interval_begin_s != clock.now_s || current.interval_end_s != clock.now_s ||
    current.relative_clock_error_s != expected.relative_clock_error_s || current.contact_time_error_s != expected.contact_time_error_s ||
    !TerminalNominalModel::validate_state(a.state) || !std::all_of(radii.begin(),radii.end(),finite_radius) ||
    TerminalNominalModel::pack_parameters(a.parameters) != TerminalNominalModel::pack_parameters(b.parameters) ||
    a.parameters.evidence != b.parameters.evidence || !same_control(a.control, receipt.previous.control) ||
    !same_control(a.previous_control, receipt.previous.control) ||
    a.previous_thrust_error_n != b.previous_thrust_error_n || a.previous_rate_error_radps != b.previous_rate_error_radps ||
    (a.state.position_com_ned_m-b.state.position_com_ned_m).norm()+a.uav.position_m > b.uav.position_m ||
    (a.state.velocity_com_ned_mps-b.state.velocity_com_ned_mps).norm()+a.uav.velocity_mps > b.uav.velocity_mps ||
    a.state.orientation_body_frd_to_ned.angularDistance(b.state.orientation_body_frd_to_ned)+a.uav.orientation_rad > b.uav.orientation_rad ||
    (a.state.body_rate_frd_radps-b.state.body_rate_frd_radps).norm()+a.uav.angular_velocity_radps > b.uav.angular_velocity_radps ||
    (a.control.body_rate_sp_frd_radps-b.control.body_rate_sp_frd_radps).norm()+a.rate_command_error_radps > b.rate_command_error_radps)
  {recover("receipt estimated set outside prepared future set", owner, clock); return finish();}
  auto reference = reference_q(dispatch_->creation_reference);
  const auto w = receipt.previous.control.body_rate_sp_frd_radps;
  const double dt = clock.now_s - dispatch_->identity.creation_time_s;
  if (w.norm() > 0) {reference *= Eigen::Quaterniond(Eigen::AngleAxisd(dt*w.norm(), w.normalized()));}
  // 与原10个前缀cell的传播预算相同；不把当前测量姿态当作控制参考。
  if (reference.angularDistance(reference_q(receipt.reference)) > 10*ContactCandidateRollout::kNumericalAllowance)
  {recover("receipt independent current reference mismatch", owner, clock); return finish();}
  const auto control = dispatch_->witness.solve.candidate->u[0];
  RuntimeControlCommandSnapshot command; command.normalized_thrust = control.collective_thrust_n/policy_.thrust_scale_n;
  for (std::size_t k=0;k<3;++k) {command.body_rate_frd_rad_s[k] = control.body_rate_sp_frd_radps(k);}
  command.source_time_s = dispatch_->witness.packet.origin_time_s;
  command.command_creation_time_s = dispatch_->identity.creation_time_s; command.epoch = epoch_;
  command.request_generation = dispatch_->identity.owner_generation; command.valid = true; command.evidence_source = policy_.evidence_source;
  out.evidence = dispatch_->witness;
  const auto qualification = owner.state() == Owner::HANDOVER_CONFIRMED ?
    owner.qualify_first_command(command, dispatch_->creation_reference, clock) :
    owner.qualify_next_command(command, dispatch_->creation_reference, clock);
  if (!qualification.valid || !owner.terminal_output_eligible()) {
    out.evidence.reset(); recover(qualification.reason, owner, clock); return finish();
  }
  last_hold_end_ = dispatch_->identity.hold_end_s;
  last_adopted_ = ContactAdoptedControl{control, clock.now_s, epoch_, receipt.consumer_sequence};
  last_emitted_ = control; dispatch_.reset(); allow_dispatch_tick_ = true;
  out.command = control; reason_ = "independent receipt accepted; execution requires external adoption"; return finish();
}
ContactWindowEvaluation ContactWindowTask::evaluate(const ContactWindowInput & input,
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock)
{
  const auto started = std::chrono::steady_clock::now(); ContactWindowEvaluation out;
  const auto elapsed = [&]() {return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();};
  const double wall_budget = input.delayed_adopted_control ? TerminalNominalModel::kNominalDtS : 1.0;
  TerminalSolveDeadline deadline;
  if (input.delayed_adopted_control) {
    deadline = started + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(wall_budget));
  }
  const auto expired = [&]() {
      return deadline ? terminal_solve_deadline_reached(deadline, std::chrono::steady_clock::now()) :
             elapsed() > wall_budget;
    };
  const auto finish = [&]() {
      if (expired() && state_ != State::ABORT && state_ != State::RECOVER) {
        recover("whole window offline wall deadline", owner, clock); out.command.reset(); out.evidence.reset();
      }
      if (state_ == State::ABORT || state_ == State::RECOVER) {
        out.command.reset(); out.evidence.reset(); out.dispatch.reset(); out.pending_evidence.reset();
        out.retained_prefix.reset(); out.retained_control_until_s.reset();
      }
      out.state = state_; out.reason = reason_; out.terminal_time_s = locked_time_ ? locked_time_ : pending_time_;
      out.intent = owner.intent(); out.elapsed_s = elapsed(); return std::move(out);
    };
  if (owner_ && owner_ != &owner) {abort("task owner instance changed", owner, clock); return finish();}
  if (!owner_) {owner_ = &owner;}
  if (state_ == State::ABORT) {owner.abort(reason_, clock); return finish();}
  if (!advance(clock, true)) {abort("task clock invalid/repeated tick", owner, clock); return finish();}
  if (dispatch_) {recover("pending dispatch not independently received", owner, clock); return finish();}
  if (external_choice_) {recover("prepared external choice not consumed", owner, clock); return finish();}
  if (clock.now_s >= policy_.mission_deadline_s) {abort("mission deadline", owner, clock); return finish();}
  if (state_ == State::RECOVER) {
    if (clock.now_s - *recovery_start_ >= policy_.maximum_recovery_s) {abort("independent recovery timeout", owner, clock);}
    else if (owner.recovery_request_pending() || owner.recovery_confirmed()) {owner.evaluate(clock);}
    else {owner.begin_recovery(clock);}
    return finish();
  }
  if (!wait_start_) {wait_start_ = clock.now_s;}
  if (state_ == State::WAIT && clock.now_s - *wait_start_ >= policy_.maximum_wait_s) {
    recover("finite wait deadline", owner, clock); return finish();
  }
  if (state_ == State::COMMIT && clock.now_s >= *locked_time_) {
    recover("fixed contact time exhausted without touchdown qualification", owner, clock); return finish();
  }
  if (state_ == State::WAIT && owner.state() == Owner::TERMINAL_CONTROL) {
    recover("terminal owner already active for another task", owner, clock); return finish();
  }
  if (owner.state() == Owner::ABORT || owner.state() == Owner::EXIT || owner.state() == Owner::IDLE) {
    recover("independent owner unavailable", owner, clock); return finish();
  }
  if (input.forecast.initial.now_s != clock.now_s || input.forecast.request.request_time_s != clock.now_s ||
    input.forecast.initial.epoch != epoch_ || input.forecast.request.expected_epoch != epoch_ ||
    (last_emitted_ && TerminalNominalModel::pack_control(input.forecast.request.previous_control) !=
    TerminalNominalModel::pack_control(*last_emitted_)))
  {recover("current clock or actual previous command mismatch", owner, clock); return finish();}
  if ((last_adopted_ && (!input.delayed_adopted_control ||
    !same_record(*last_adopted_, *input.delayed_adopted_control))) ||
    (input.delayed_adopted_control && !valid_reference(input.reference, clock)))
  {recover("adopted cache or creation reference mismatch", owner, clock); return finish();}
  try {
    if (input.delayed_adopted_control && state_ == State::COMMIT &&
      input.forecast.request.trajectory.epoch_origin_s + input.forecast.request.trajectory.node_times_s.at(1) == *locked_time_)
    {
      if (!last_adopted_ || last_hold_end_ != locked_time_ || !owner.terminal_output_eligible()) {
        recover("terminal tail lacks accepted hold identity", owner, clock); return finish();
      }
      auto request = input.forecast; request.request.fixed_terminal_time_s = *locked_time_;
      request.terminal_interval_begin_s = *locked_time_;
      request.points.erase(std::remove_if(request.points.begin(), request.points.end(),
        [&](const auto & p) {return p.time_s > *locked_time_;}), request.points.end());
      const auto prefix = prepare_contact_delay_prefix(request, *input.delayed_adopted_control, true,
        purpose_, expected_derived_proof_sha256_);
      if (prefix.reason != "qualified terminal tail hold") {
        recover(prefix.reason, owner, clock); return finish();
      }
      out.retained_prefix = prefix.prefix; out.retained_control_until_s = *locked_time_;
      reason_ = prefix.reason; owner.evaluate(clock);
      if (!owner.terminal_output_eligible()) {recover("tail owner watchdog failed", owner, clock);}
      return finish();
    }
    std::vector<double> times = state_ == State::COMMIT ? std::vector<double>{*locked_time_} : input.terminal_times_s;
    if (input.maximum_opportunity_attempts > 20 || input.opportunity_search_offset > 19 ||
      times.size() > 20 || !std::is_sorted(times.begin(), times.end()) ||
      std::adjacent_find(times.begin(), times.end()) != times.end())
    {recover("invalid finite opportunity set", owner, clock); return finish();}
    for (const double t : times) {
      bool endpoint = false;
      for (std::size_t k = 1; k < input.forecast.request.trajectory.node_times_s.size(); ++k) {
        if (t == input.forecast.request.trajectory.epoch_origin_s + input.forecast.request.trajectory.node_times_s[k]) {endpoint = true; break;}
      }
      if (!std::isfinite(t) || t <= clock.now_s || !endpoint) {
        recover("opportunity is not an exact future coarse endpoint", owner, clock); return finish();
      }
    }
    if(input.prefer_longest_horizon && state_==State::WAIT){std::reverse(times.begin(),times.end());}
    if (state_ == State::WAIT && input.maximum_opportunity_attempts != 0 && !times.empty()) {
      // 只调整软调度，不改完整机会集合；失败不能跨tick复用primal，当前pending另置首位。
      const auto offset = input.opportunity_search_offset % times.size();
      std::rotate(times.begin(),times.begin()+offset,times.end());
    }
    // 新更早端点不能反复重置确认；原pending仍须用本tick反馈实际重算。
    if (state_ == State::WAIT && pending_time_) {
      const auto pending = std::find(times.begin(), times.end(), *pending_time_);
      if (pending != times.end()) {std::rotate(times.begin(), pending, pending+1);}
    }
    const ContactTerminalWitness * witness = nullptr;
    ContactTerminalContext context;
    std::optional<ContactDelayPrefixResult> prefix; bool submitted = false;
    for (const double t : times) {
      if (deadline && expired()) {
        recover("whole window offline wall deadline", owner, clock); return finish();
      }
      if (state_ == State::WAIT && input.maximum_opportunity_attempts != 0 &&
        out.attempts.size() >= input.maximum_opportunity_attempts) {break;}
      if (request_sequence_ == std::numeric_limits<std::uint64_t>::max()) {
        abort("request sequence exhausted", owner, clock); return finish();
      }
      auto request = input.forecast;
      request.request.fixed_terminal_time_s = t; request.request.request_sequence = ++request_sequence_;
      request.terminal_interval_begin_s = t;
      // 只截取共同dense网格，不重新合成/移动coarse源值，T包含在原精确wire时刻内。
      request.points.erase(std::remove_if(request.points.begin(), request.points.end(),
        [t](const auto & p) {return p.time_s > t;}), request.points.end());
      if (input.delayed_adopted_control && state_ == State::WAIT &&
        t <= request.request.trajectory.epoch_origin_s + request.request.trajectory.node_times_s.at(1))
      {
        ContactTerminalEvaluation excluded; excluded.status = ContactTerminalStatus::kUnreachable;
        excluded.reason = "no positive control interval after adoption";
        out.attempts.push_back({t, request_sequence_, excluded, std::nullopt}); continue;
      }
      if (input.delayed_adopted_control) {
        prefix = prepare_contact_delay_prefix(request, *input.delayed_adopted_control, false,
          purpose_, expected_derived_proof_sha256_);
        if (!prefix->future) {recover(prefix->reason, owner, clock); return finish();}
        request = *prefix->future;
      }
      submitted = true; const auto result = binder_.evaluate(request, deadline);
      out.attempts.push_back({t, request_sequence_, result, binder_.diagnostics()});
      if (input.delayed_adopted_control) {out.attempts.back().prepared_request=request.request;}
      if (expired()) {recover("whole window offline wall deadline", owner, clock); return finish();}
      if (result.status == ContactTerminalStatus::kInvalidInput || result.status == ContactTerminalStatus::kPredictionRejected) {
        recover(result.reason, owner, clock); return finish();
      }
      if (result.status == ContactTerminalStatus::kBound) {
        context = {request.initial, t, request.thrust_error_n, request.rate_error_radps, request_sequence_};
        witness = binder_.view(context); break;
      }
      if (state_ == State::COMMIT) {recover(result.reason, owner, clock); return finish();}
    }
    if (!witness) {
      if (!submitted) {binder_.reset(epoch_);}
      pending_time_.reset(); confirmations_ = 0; reason_ = "no contact-feasible opportunity";
      owner.evaluate(clock);
      if (owner.state() == Owner::ABORT || owner.state() == Owner::EXIT) {recover("owner watchdog failed", owner, clock);}
      return finish();
    }
    bool confirmation_ready = state_ == State::COMMIT;
    if (state_ == State::WAIT) {
      if (pending_time_ != witness->terminal_time_s) {pending_time_ = witness->terminal_time_s; confirmations_ = 1;}
      else {++confirmations_;}
      confirmation_ready = confirmations_ >= policy_.confirmation_count;
      if (confirmation_ready && !preparing_external_) {locked_time_ = pending_time_; state_ = State::COMMIT;}
    }
    if (preparing_external_ && confirmation_ready) {
      // External selection is a genuine precommit boundary: retain the witness, but not the lock.
      const auto & initial = witness->initial;
      const ExternalChoiceReceipt receipt{epoch_, clock.event_sequence,
        witness->request.request_sequence, owner.request_generation(), binder_.generation(),
        initial.expected_generation, initial.source_sequence, initial.point_index,
        clock.now_s, witness->terminal_time_s, policy_.mission_deadline_s, State::WAIT,
        "ContactPredictionGuard bound witness; WAIT native envelope/owner adapter unqualified"};
      external_choice_ = PreparedExternalChoice{receipt, *witness, input.reference,
        input.delayed_adopted_control, prefix ? std::optional<ContactCandidateRolloutResult>(prefix->prefix) : std::nullopt};
      reason_ = "external decision prepared; no automatic handover or terminal command";
      out.pending_evidence = *witness;
    } else if (state_ == State::WAIT) {
      reason_ = "feasible opportunity awaiting distinct-tick confirmation"; owner.evaluate(clock);
    } else {
      commit_bound_witness(*witness, input.reference, input.delayed_adopted_control,
        prefix ? std::optional<ContactCandidateRolloutResult>(prefix->prefix) : std::nullopt,
        owner, clock, out);
    }
  } catch (const std::exception & error) {
    out.command.reset(); out.evidence.reset(); recover(std::string("offline task exception: ")+error.what(), owner, clock);
  }
  return finish();
}

ContactWindowEvaluation ContactWindowTask::prepare_external_choice(const ContactWindowInput & input,
  RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock)
{
  if (wait_rollout_start_s_) {
    ContactWindowEvaluation result; result.state = state_; result.intent = owner.intent();
    result.reason = "WAIT owner rollout requires exactly five actual observations"; return result;
  }
  preparing_external_ = true;
  auto result = evaluate(input, owner, clock);
  preparing_external_ = false;
  return result;
}

ExternalChoiceObservation ContactWindowTask::observe_candidate() const
{
  ExternalChoiceObservation result;
  if (!external_choice_) {result.reason = "no prepared external choice"; return result;}
  result.receipt = external_choice_->receipt;
  const auto qualification = qualify_wait_evidence(
    external_choice_->receipt.now_s, external_choice_->receipt.endpoint_s,
    external_choice_->receipt.deadline_s);
  if (qualification.status == WaitQualificationStatus::kNegative) {
    result.wait_qualification = ExternalWaitQualification::NEGATIVE;
  }
  result.reason = qualification.reason;
  return result;
}

ContactWindowEvaluation ContactWindowTask::step_external_choice(const ExternalChoiceReceipt & receipt,
  ExternalContactChoice choice, RuntimeControlOwnershipStateMachine & owner, const RuntimeClock & clock,
  const NativeWaitEvidence * wait_evidence)
{
  ContactWindowEvaluation out; out.state = state_; out.intent = owner.intent();
  if (!external_choice_ || owner_ != &owner || !same_external_receipt(receipt, external_choice_->receipt) ||
    clock.epoch != receipt.epoch || clock.event_sequence != receipt.clock_sequence ||
    clock.now_s != receipt.now_s || owner.request_generation() != receipt.owner_generation ||
    binder_.generation() != receipt.binder_generation)
  {out.reason = "external receipt stale, duplicate, or identity mismatch"; return out;}
  if (choice == ExternalContactChoice::WAIT) {
    if (wait_evidence == nullptr || !same_wait_identity(wait_evidence->identity, receipt) ||
      wait_evidence->deadline_s != receipt.deadline_s) {
      out.reason = "WAIT evidence missing or prepared-receipt identity mismatch"; return out;
    }
    const auto qualification = qualify_wait_evidence(*wait_evidence);
    out.reason = qualification.reason;
    if (qualification.status != WaitQualificationStatus::kNativePositive) {return out;}
    external_choice_.reset();
    wait_rollout_observations_ = 0; wait_rollout_start_s_ = receipt.now_s;
    wait_rollout_receipt_ = receipt; wait_rollout_last_tick_ = 0; wait_rollout_last_source_sequence_ = 0;
    reason_ = "WAIT accepted; approach owner retained pending five actual observations";
    out.reason = reason_;
    return out;
  }
  if (state_ != State::WAIT || locked_time_ || receipt.endpoint_s <= clock.now_s ||
    receipt.deadline_s != policy_.mission_deadline_s ||
    policy_.mission_deadline_s - receipt.endpoint_s < 1.0) {
    out.reason = "COMMIT rejected: readiness or fixed one-second dwell unavailable";
    return out;
  }
  const auto prepared = *external_choice_;
  if (owner.state() != Owner::TERMINAL_READY) {
    out.reason = "COMMIT rejected: owner is not ready"; return out;
  }
  external_choice_.reset();
  locked_time_ = receipt.endpoint_s;
  state_ = State::COMMIT;
  commit_bound_witness(prepared.witness, prepared.reference, prepared.delayed_adopted_control,
    prepared.retained_prefix, owner, clock, out);
  out.terminal_time_s = locked_time_; out.state = state_; out.intent = owner.intent(); out.reason = reason_;
  return out;
}

bool ContactWindowTask::observe_external_wait_rollout(RuntimeControlOwnershipStateMachine & owner,
  const RuntimeClock & clock, const ExternalWaitRolloutObservation & observation)
{
  if (!wait_rollout_start_s_ || !wait_rollout_receipt_ || owner_ != &owner || owner.state() != Owner::TERMINAL_READY ||
    clock.epoch != epoch_ || clock.event_sequence <= last_clock_.event_sequence) {return false;}
  const double expected = *wait_rollout_start_s_ + 0.01 * (wait_rollout_observations_ + 1);
  const auto & receipt = *wait_rollout_receipt_;
  const bool finite_measurement = std::all_of(observation.measured_state.begin(), observation.measured_state.end(),
    [](double value) {return std::isfinite(value);});
  const bool finite_control = std::all_of(observation.applied_control.begin(), observation.applied_control.end(),
    [](double value) {return std::isfinite(value);});
  if (std::abs(clock.now_s - expected) > 1e-9 || std::abs(observation.source_time_s - expected) > 1e-9 ||
    observation.epoch != receipt.epoch || observation.receipt_sequence != receipt.request_sequence ||
    observation.tick == 0 || (wait_rollout_last_tick_ && observation.tick != wait_rollout_last_tick_ + 1) ||
    (wait_rollout_last_source_sequence_ &&
    observation.source_sequence != wait_rollout_last_source_sequence_ + 1) ||
    observation.source_sequence == 0 || !finite_measurement || !finite_control ||
    observation.controller_id.empty() || observation.source_id.empty() || observation.mapping_id.empty() ||
    observation.owner_provenance.empty()) {return false;}
  // Provenance is intentionally not interpreted as a native proof here: only the linked
  // owner can create the future private capability that admits certified bounds.
  last_clock_ = clock; has_clock_ = true; ++wait_rollout_observations_;
  wait_rollout_last_tick_ = observation.tick;
  wait_rollout_last_source_sequence_ = observation.source_sequence;
  if (wait_rollout_observations_ == 5) {
    wait_rollout_start_s_.reset(); wait_rollout_observations_ = 0;
    wait_rollout_receipt_.reset(); wait_rollout_last_tick_ = 0; wait_rollout_last_source_sequence_ = 0;
    pending_time_.reset(); confirmations_ = 0;
  }
  return true;
}
}  // namespace aruco_precision_landing_cpp
