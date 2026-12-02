// SPDX-License-Identifier: Apache-2.0
// Read-only scientific eligibility checks using the exported guard, task and ownership APIs.
#include "aruco_precision_landing_cpp/contact_window_task.hpp"
#include <iostream>
#include <nlohmann/json.hpp>

namespace mpc = aruco_precision_landing_cpp;
using Json = nlohmann::json;

/** @brief Inspect actual window construction for one requested scope without issuing a command. */
Json window_scope(mpc::ContactPredictionPurpose purpose, const mpc::ContactWindowPolicy &policy)
{
  try {
    mpc::ContactWindowTask task(1, policy, purpose);
    return {{"constructed", true}, {"state", static_cast<int>(task.state())}};
  } catch (const std::invalid_argument &error) {
    return {{"constructed", false}, {"reason", error.what()}};
  }
}
/** @brief Run the frozen guard and ownership checks on an arrived engineering packet. */
Json inspect(const Json &input)
{
  const auto &measurement = input.at("observation");
  const int tick = measurement.at("tick").get<int>();
  const double age = measurement.at("sensor_age_s").get<double>();
  const std::string digest = input.at("receipt_sha256").get<std::string>();
  if (tick < 0 || tick >= 1000 || !std::isfinite(age) || age < 0. || age > tick / 100. ||
      digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
    throw std::invalid_argument("invalid engineering packet identity or clock");
  }
  const auto config = mpc::TerminalNominalModel::synthetic_development_parameters();
  const double now = 1. + tick / 100.;
  const mpc::ContactWindowPolicy policy{2, .5, .8, 11., 1.9 * config.mass_kg * config.gravity_mps2,
                                        "Otter 089 dedicated simulation wrench authority"};
  const auto runtime = mpc::ContactPredictionPurpose::kRuntime;
  const auto bounded = mpc::ContactPredictionPurpose::kOfflineObservedBounded;
  mpc::ContactPredictionGuard guard(1, mpc::ContactPredictionClock::kSynthetic, runtime);
  mpc::ContactPredictionPacket packet;
  packet.epoch = 1;
  packet.sequence = tick + 1;
  packet.clock = mpc::ContactPredictionClock::kSynthetic;
  packet.position_frame = mpc::ContactPredictionFrame::kLocalNed;
  packet.observation_time_s = now-age;
  packet.origin_time_s = packet.publish_time_s = packet.receive_time_s = now;
  packet.artifact_id = "ISAAC089_NUMERICAL_V1";
  packet.artifact_sha256 = digest;
  // This solver returns a nominal twist extrapolation and explicitly null legality.
  // Its measurement receipt has no uncertainty sets or certified prediction points.
  if (input.at("result").at("protocol") != "ISAAC089_NUMERICAL_V1" ||
      !input.at("result").at("commit_legal").is_null() || !input.at("result").at("wait_legal").is_null()) {
    throw std::invalid_argument("unexpected engineering evidence semantics");
  }
  const auto &result = input.at("result");
  packet.prediction_valid = result.at("solver_called") == true && result.at("raw_status") == 0 &&
    result.at("status") == "VALIDATED_CANDIDATE";
  packet.maximum_observation_age_s = age;
  // The numerical record contains no certified velocity/acceleration envelope or bound
  // on attitude/position error. Retain the absent envelope as NaN, never as zero error.
  packet.deck_motion = {NAN, NAN, NAN, NAN};
  std::string reason;
  const auto status = guard.ingest(packet, now, &reason);
  // Only actuator box limits are measured. Leave absent freshness, heartbeat,
  // independent attitude reference and actual handoff receipts at their unset values.
  mpc::RuntimeControlThresholds thresholds;
  thresholds.evidence_source = "089 simulator rate/normalized thrust box";
  thresholds.min_normalized_thrust = 0.;
  thresholds.max_normalized_thrust = 1.;
  thresholds.max_abs_body_rate_rad_s = {6., 6., 4.};
  mpc::RuntimeControlOwnershipStateMachine owner(thresholds);
  const bool local_approach = owner.start_approach({now, 1, 1, false});
  const bool handover = owner.request_handover({now, 1, 2, false});
  mpc::NativeWaitEvidence wait;
  wait.identity = {1, static_cast<std::uint64_t>(tick + 1), 1, 1, 1,
    static_cast<std::uint64_t>(tick + 1), static_cast<std::uint64_t>(tick + 1), 0, now,
    "089 approach owner", digest, "ISAAC089_NED_FRD_THRUST_RATE_V1"};
  wait.deadline_s = 11.; wait.earliest_terminal_after_wait_s = NAN;
  wait.contact_proxy_id = "089 single contact proxy";
  wait.actuator_configuration_id = "089 normalized thrust/body-rate actuator";
  for (std::size_t index = 0; index < wait.cells.size(); ++index) {
    wait.cells[index].tick = tick + index + 1;
    wait.cells[index].begin_s = now + .01 * index;
    wait.cells[index].end_s = wait.cells[index].begin_s + .01;
    wait.cells[index].missing_input =
      "actual 64210 packet lacks certified native motion, actuation, and collision bounds";
  }
  const auto wait_result = mpc::qualify_wait_evidence(wait);
  return {{"tick",tick},{"receipt_sha256",digest},{"source_time_s",now-age-1.},
          {"runtime_window",window_scope(runtime, policy)},
          {"observed_bounded_window",window_scope(bounded, policy)},
          {"prediction",{{"accepted",status == mpc::ContactPredictionStatus::kAccepted},
                         {"status",static_cast<int>(status)},{"reason",reason}}},
          {"ownership",{{"approach_session_started",local_approach},{"handover_requested",handover},
                        {"terminal_output_eligible",owner.terminal_output_eligible()},
                        {"reason",owner.last_rejection_reason()},{"latched_failure",owner.latched_failure_reason()}}},
          {"typed_wait_evidence",{{"status",static_cast<int>(wait_result.status)},
                                  {"reason",wait_result.reason},{"cell_count",wait.cells.size()},
                                  {"native_qualification",false}}}};
}

/** @brief Read one actual solver receipt, evaluate its eligibility, and emit evidence on stdout. */
int main()
{
  try {
    Json request;
    std::cin >> request;
    std::cout << inspect(request).dump() << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
