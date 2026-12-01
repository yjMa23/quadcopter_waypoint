#ifndef RUNTIME_CONTROL_OWNERSHIP_TEST_FIXTURE_HPP_
#define RUNTIME_CONTROL_OWNERSHIP_TEST_FIXTURE_HPP_
#include <gtest/gtest.h>
#include "aruco_precision_landing_cpp/runtime_control_ownership_state_machine.hpp"

namespace aruco_precision_landing_cpp::ownership_test
{
// All numeric values isolate software gates. Ten-second ages deliberately avoid
// masking targeted failures; they are not runtime or flight-qualified defaults.
inline RuntimeControlThresholds synthetic_limits()
{
  RuntimeControlThresholds t;
  t.min_normalized_thrust = 0.0; t.max_normalized_thrust = 1.0;
  t.max_abs_body_rate_rad_s = {3.0, 3.0, 3.0};
  t.max_normalized_thrust_jump = 0.2;
  t.max_body_rate_jump_rad_s = {0.5, 0.5, 0.5};
  t.max_attitude_jump_rad = 0.25; t.quaternion_norm_tolerance = 1e-5;
  t.max_attitude_command_gap_s = 0.02;
  t.max_command_timestamp_gap_s = 0.10; t.max_source_timestamp_gap_s = 0.12;
  t.max_source_age_s = t.max_command_age_s = t.max_attitude_age_s = 10.0;
  t.max_feedback_age_s = t.max_vehicle_state_age_s = t.max_heartbeat_age_s = 10.0;
  t.max_readiness_age_s = t.max_recovery_source_age_s = 10.0;
  t.max_feedback_pair_skew_s = 0.02;
  t.handover_timeout_s = 0.60; t.recovery_timeout_s = 0.80;
  t.evidence_source = "synthetic_contract_fixture_not_flight_qualification";
  return t;
}
inline RuntimeTimedEvidence signal(const RuntimeClock & c, double age = 0.001)
{
  return {c.now_s - age, c.now_s, c.epoch, c.event_sequence, true, "synthetic_independent_source"};
}
inline RuntimeReadiness readiness(const RuntimeClock & c) {return {true, true, signal(c)};}
inline RuntimeControlCommandSnapshot command(double creation = 10.09, std::uint64_t gen = 1,
  std::uint64_t epoch = 7)
{
  return {0.5, {0.0, 0.0, 0.0}, creation - 0.005, creation, epoch, gen,
    true, "synthetic_downstream_output_not_actual_adoption"};
}
inline AttitudeSnapshot reference(double sample = 10.09, std::uint64_t epoch = 7)
{
  return {{1.0, 0.0, 0.0, 0.0}, sample, epoch, AttitudeSemantics::REFERENCE_BODY_FRD_TO_NED,
    true, "synthetic_attitude_reference_not_measurement"};
}
inline Px4ControlModeFeedbackSnapshot feedback(bool position, const RuntimeClock & c)
{
  Px4ControlModeFeedbackSnapshot f;
  f.status = {4, 14, 2, false, signal(c)};
  auto & v = f.control;
  v.message_version = 0; v.flag_armed = true; v.flag_control_offboard_enabled = true;
  v.flag_control_position_enabled = v.flag_control_velocity_enabled = position;
  v.flag_control_altitude_enabled = v.flag_control_climb_rate_enabled = position;
  v.flag_control_acceleration_enabled = v.flag_control_attitude_enabled = position;
  v.flag_control_rates_enabled = v.flag_control_allocation_enabled = true;
  v.timing = signal(c);
  return f;
}
inline RuntimeSessionEvidence session_evidence(const RuntimeClock & c)
{
  return {true, feedback(true, c), {signal(c)}, signal(c), signal(c)};
}
struct Fixture
{
  RuntimeControlThresholds limits;
  RuntimeControlOwnershipStateMachine sm;
  std::uint64_t sequence{0};
  std::uint64_t epoch{7};
  explicit Fixture(RuntimeControlThresholds t = synthetic_limits()) : limits(t), sm(t) {}
  RuntimeClock at(double time) {return {time, epoch, ++sequence, false};}
  void approach()
  {
    ASSERT_TRUE(sm.start_approach(at(10.0)));
    auto c = at(10.001); ASSERT_TRUE(sm.observe_vehicle_state({signal(c)}, c));
    c = at(10.002); ASSERT_TRUE(sm.observe_heartbeat(signal(c), c));
    c = at(10.003); ASSERT_TRUE(sm.observe_recovery_source(signal(c), c));
    c = at(10.004); ASSERT_TRUE(sm.observe_feedback(feedback(true, c), c));
  }
  void ready(bool freeze = true)
  {
    approach();
    auto c = at(10.005); ASSERT_TRUE(sm.set_terminal_ready(readiness(c), c));
    if (freeze) {ASSERT_TRUE(sm.freeze_previous_command(command(10.0, 0), reference(10.0), at(10.006)));}
  }
  void requested()
  {
    ready(); ASSERT_TRUE(sm.request_handover(at(10.03)));
  }
  void confirmed()
  {
    requested();
    ASSERT_TRUE(sm.record_request_result({sm.request_generation(), ControlModeRequestResult::ACCEPTED}, at(10.04)));
    auto c = at(10.06); ASSERT_TRUE(sm.observe_feedback(feedback(false, c), c));
    ASSERT_EQ(sm.state(), RuntimeControlOwnershipState::HANDOVER_CONFIRMED);
  }
  void active()
  {
    confirmed();
    auto r = sm.qualify_first_command(command(10.09, sm.request_generation()), reference(), at(10.10));
    ASSERT_TRUE(r.valid) << r.reason;
    ASSERT_TRUE(sm.terminal_output_eligible());
  }
  void abort_active()
  {
    active(); sm.abort("synthetic solver failure", at(10.11));
  }
  void recovery_requested()
  {
    abort_active(); ASSERT_TRUE(sm.begin_recovery(at(10.12)));
  }
};
inline void expect_aborted(const Fixture & f)
{
  EXPECT_EQ(f.sm.state(), RuntimeControlOwnershipState::ABORT);
  EXPECT_FALSE(f.sm.terminal_output_eligible());
  EXPECT_EQ(f.sm.intent(), OfflineControlIntent::NONE);
  EXPECT_FALSE(f.sm.latched_failure_reason().empty());
}
}  // namespace aruco_precision_landing_cpp::ownership_test
#endif
