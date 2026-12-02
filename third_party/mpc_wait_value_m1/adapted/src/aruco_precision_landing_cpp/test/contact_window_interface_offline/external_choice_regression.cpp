// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_window_task.hpp"
#include "aruco_precision_landing_cpp/terminal_nmpc_closed_loop.hpp"
#include "aruco_precision_landing_cpp/terminal_synthetic_deck_trajectory.hpp"

#include <iostream>
#include <stdexcept>

namespace mpc = aruco_precision_landing_cpp;

/** @brief Fail the standalone regression with a stable diagnostic. */
void require(bool condition, const char * label) {if (!condition) {throw std::runtime_error(label);}}

struct Fixture
{
  static constexpr std::uint64_t epoch = 20260923;
  mpc::TerminalOfflineScenarioConfig config{
    mpc::TerminalNmpcClosedLoop::reference_scenario(mpc::TerminalOfflineScenarioId::kStatic)};
  mpc::RuntimeControlThresholds limits;
  mpc::RuntimeControlOwnershipStateMachine owner;
  mpc::ContactWindowTask task;
  mpc::RuntimeClock decision{1000., epoch, 20, false};

  /** @brief Build the actual task, real binder input, and a synthetic ready owner. */
  explicit Fixture(unsigned confirmations = 1, double deadline_s = 1003.)
  : limits(make_limits()), owner(limits),
    task(epoch, {confirmations, 2., 1., deadline_s,
      1.9 * config.model.mass_kg * config.model.gravity_mps2, "synthetic regression identity"})
  {
    require(config.epoch == epoch && config.epoch_origin_s == 1000., "fixture epoch");
    mpc::RuntimeClock c{999.98, epoch, 1, false};
    require(owner.start_approach(c), "owner approach");
    c = {999.981, epoch, 2, false}; require(owner.observe_vehicle_state({signal(c)}, c), "vehicle");
    c = {999.982, epoch, 3, false}; require(owner.observe_heartbeat(signal(c), c), "heartbeat");
    c = {999.983, epoch, 4, false}; require(owner.observe_recovery_source(signal(c), c), "recovery source");
    c = {999.984, epoch, 5, false}; require(owner.observe_feedback(feedback(c), c), "feedback");
    c = {999.985, epoch, 6, false}; require(owner.set_terminal_ready({true, true, signal(c)}, c), "ready");
    mpc::RuntimeControlCommandSnapshot previous;
    previous.normalized_thrust = config.initial_previous_control.collective_thrust_n /
      (1.9 * config.model.mass_kg * config.model.gravity_mps2);
    for (int k=0; k<3; ++k) {previous.body_rate_frd_rad_s[k] = config.initial_previous_control.body_rate_sp_frd_radps(k);}
    previous.source_time_s = 999.97; previous.command_creation_time_s = 999.98;
    previous.epoch = epoch; previous.valid = true; previous.evidence_source = "synthetic prior approach";
    require(owner.freeze_previous_command(previous, reference(999.98), {999.986, epoch, 7, false}), "freeze");
  }

  /** @brief Return permissive software-only ownership thresholds, never native qualification. */
  static mpc::RuntimeControlThresholds make_limits()
  {
    mpc::RuntimeControlThresholds t;
    t.min_normalized_thrust = 0.; t.max_normalized_thrust = 1.;
    t.max_abs_body_rate_rad_s = {6.,6.,6.}; t.max_normalized_thrust_jump = 1.;
    t.max_body_rate_jump_rad_s = {6.,6.,6.}; t.max_attitude_jump_rad = 1.;
    t.quaternion_norm_tolerance = 1e-5; t.max_attitude_command_gap_s = 2.;
    t.max_command_timestamp_gap_s = t.max_source_timestamp_gap_s = 2.;
    t.max_source_age_s = t.max_command_age_s = t.max_attitude_age_s = 2.;
    t.max_feedback_age_s = t.max_vehicle_state_age_s = t.max_heartbeat_age_s = 2.;
    t.max_readiness_age_s = t.max_recovery_source_age_s = 2.; t.max_feedback_pair_skew_s = 2.;
    t.handover_timeout_s = .6; t.recovery_timeout_s = .8; t.evidence_source = "synthetic identity";
    return t;
  }

  /** @brief Produce fresh typed evidence for the synthetic ownership fixture. */
  static mpc::RuntimeTimedEvidence signal(const mpc::RuntimeClock & c)
  {return {c.now_s-.001, c.now_s, c.epoch, c.event_sequence, true, "synthetic independent source"};}

  /** @brief Produce a position-mode feedback packet for the approach owner. */
  static mpc::Px4ControlModeFeedbackSnapshot feedback(const mpc::RuntimeClock & c)
  {
    mpc::Px4ControlModeFeedbackSnapshot f; f.status = {4,14,2,false,signal(c)};
    auto & v=f.control; v.message_version=0; v.flag_armed=true; v.flag_control_offboard_enabled=true;
    v.flag_control_position_enabled=v.flag_control_velocity_enabled=true;
    v.flag_control_altitude_enabled=v.flag_control_climb_rate_enabled=true;
    v.flag_control_acceleration_enabled=v.flag_control_attitude_enabled=true;
    v.flag_control_rates_enabled=v.flag_control_allocation_enabled=true; v.timing=signal(c); return f;
  }

  /** @brief Build an independent identity attitude reference at the requested time. */
  static mpc::AttitudeSnapshot reference(double t)
  {return {{1.,0.,0.,0.},t,epoch,mpc::AttitudeSemantics::REFERENCE_BODY_FRD_TO_NED,true,"synthetic reference"};}

  /** @brief Build a real ContactWindowTask input around the frozen static solver scenario. */
  mpc::ContactWindowInput input(std::vector<double> times = {1000.5, 1001.}) const
  {
    mpc::ContactWindowInput out; auto & f=out.forecast;
    f.request.x0=config.initial_state; f.request.previous_control=config.initial_previous_control;
    f.request.parameters=config.model; f.request.trajectory=mpc::TerminalSyntheticDeckTrajectory::generate(
      config.deck,0.,epoch,1000.,config.name); f.request.variant=config.variant;
    f.request.expected_epoch=epoch; f.request.request_sequence=1; f.request.request_time_s=1000.;
    auto & p=f.packet; p.clock=mpc::ContactPredictionClock::kSynthetic;
    p.position_frame=mpc::ContactPredictionFrame::kLocalNed; p.epoch=epoch; p.sequence=1;
    p.observation_time_s=p.origin_time_s=p.publish_time_s=p.receive_time_s=1000.;
    p.maximum_observation_age_s=p.maximum_transport_age_s=.25; p.prediction_valid=true;
    p.artifact_id=f.request.trajectory.provenance;
    p.artifact_sha256="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    p.deck_motion={5.,2.,3.,1.};
    for (auto & channel:p.channels) {channel={mpc::ContactPredictionScope::kKnownSyntheticDeterministic,1.};}
    for (int k=0;k<=200;++k) {
      const double relative_time_s=.005*k;
      const auto d=mpc::TerminalSyntheticDeckTrajectory::generate(
        config.deck,relative_time_s,epoch,1000.,config.name).nodes.front();
      mpc::ContactPredictionPoint point; point.mean.relative_time_s=relative_time_s;
      point.mean.position_ned_m=d.position_ned_m; point.mean.velocity_ned_mps=d.velocity_ned_mps;
      point.mean.orientation_deck_to_ned=d.orientation_deck_up_to_ned;
      point.mean.angular_velocity_ned_radps=d.orientation_deck_up_to_ned*d.angular_velocity_deck_radps;
      point.error={0.,0.,0.,0.}; point.required_channels=15; p.points.push_back(point);
      f.points.push_back({1000.+relative_time_s,static_cast<std::size_t>(k)});
    }
    auto & a=f.initial; a.clock=p.clock; a.epoch=epoch; a.expected_generation=task.generation();
    a.source_sequence=p.sequence; a.now_s=a.execution_anchor_time_s=a.interval_begin_s=a.interval_end_s=1000.;
    a.execution.state=config.initial_state; a.execution.previous_control=a.execution.control=config.initial_previous_control;
    a.execution.parameters=config.model; a.execution.uav_motion={5.,20.,3.,4.};
    a.execution.uav={0.,0.,0.,0.}; f.thrust_error_n=0.; f.rate_error_radps=0.;
    out.terminal_times_s=std::move(times); out.reference=reference(1000.); return out;
  }
};

/** @brief Exercise a prepared real witness and all receipt consumption edges. */
void external_paths()
{
  Fixture f; const auto prepared=f.task.prepare_external_choice(f.input(),f.owner,f.decision);
  if (!prepared.pending_evidence) {
    std::string diagnostic = "bound witness: " + prepared.reason;
    for (const auto & attempt : prepared.attempts) {diagnostic += "; " + attempt.evaluation.reason;}
    throw std::runtime_error(diagnostic);
  }
  require(prepared.state==mpc::ContactWindowState::WAIT && prepared.pending_evidence, "bound witness");
  require(!prepared.attempts.empty() && prepared.attempts.front().terminal_time_s==1000.5,
    "ranking unchanged");
  require(f.owner.state()==mpc::RuntimeControlOwnershipState::TERMINAL_READY && !prepared.command,
    "no_auto_commit");
  const auto first=f.task.observe_candidate(), second=f.task.observe_candidate();
  require(first.receipt && second.receipt && first.receipt->request_sequence==second.receipt->request_sequence &&
    first.reason==second.reason, "observe repeat state snapshot");
  require(first.wait_qualification==mpc::ExternalWaitQualification::UNKNOWN, "unknown_wait");
  auto wrong=*first.receipt; ++wrong.clock_sequence;
  require(!f.task.step_external_choice(wrong,mpc::ExternalContactChoice::COMMIT,f.owner,f.decision).command &&
    f.task.observe_candidate().receipt, "stale_receipt");
  const auto wait=f.task.step_external_choice(*first.receipt,mpc::ExternalContactChoice::WAIT,f.owner,f.decision);
  require(!wait.command && f.task.observe_candidate().receipt, "unknown_wait_non_consuming");
  const auto commit=f.task.step_external_choice(*first.receipt,mpc::ExternalContactChoice::COMMIT,f.owner,f.decision);
  require(commit.state==mpc::ContactWindowState::COMMIT && !commit.command &&
    f.owner.state()==mpc::RuntimeControlOwnershipState::HANDOVER_REQUESTED,
    "same_tick_commit");
  require(!f.task.step_external_choice(*first.receipt,mpc::ExternalContactChoice::COMMIT,f.owner,f.decision).command,
    "duplicate_step");
}

/** @brief Verify genuine deadline arithmetic yields a non-consuming negative WAIT. */
void negative_wait()
{
  Fixture f(1, 1001.4);
  const auto prepared=f.task.prepare_external_choice(f.input({1000.5}),f.owner,f.decision);
  require(prepared.pending_evidence.has_value(), "negative_wait bound witness");
  const auto observed=f.task.observe_candidate();
  require(observed.receipt && observed.wait_qualification==mpc::ExternalWaitQualification::NEGATIVE,
    "negative_wait");
  require(!f.task.step_external_choice(*observed.receipt,mpc::ExternalContactChoice::WAIT,
    f.owner,f.decision).command && f.task.observe_candidate().receipt, "negative_wait non-consuming");
}

/** @brief Execute legacy evaluate and verify it retains automatic handover and ranking. */
void legacy_evaluate()
{
  Fixture f; const auto result=f.task.evaluate(f.input(),f.owner,f.decision);
  require(result.state==mpc::ContactWindowState::COMMIT && !result.attempts.empty() &&
    result.attempts.front().terminal_time_s==1000.5,
    "legacy_evaluate bound");
  require(f.owner.state()==mpc::RuntimeControlOwnershipState::HANDOVER_REQUESTED,
    "legacy_evaluate automatic handover");
}

/** @brief Run software semantics only; native positive WAIT validity is intentionally untested. */
int main()
{
  try {external_paths(); negative_wait(); legacy_evaluate();
    std::cout<<"PASS external_choice_regression; positive WAIT gate not validated\n"; return 0;
  } catch(const std::exception &e) {std::cerr<<e.what()<<'\n'; return 1;}
}
