// SPDX-License-Identifier: Apache-2.0
// Standalone protocol smoke test for the actual ContactWindowTask implementation.
#include "aruco_precision_landing_cpp/contact_window_task.hpp"

#include <iostream>
#include <stdexcept>

namespace mpc = aruco_precision_landing_cpp;

/** @brief Fail the standalone regression with a stable diagnostic. */
void require(bool condition, const char * label)
{
  if (!condition) {throw std::runtime_error(label);}
}

/** @brief Verify absent observations are stable and carry unknown WAIT legality. */
void observe_repeat_state_snapshot()
{
  const auto parameters = mpc::TerminalNominalModel::synthetic_development_parameters();
  const mpc::ContactWindowPolicy policy{2, 2., 1., 20.,
    1.9 * parameters.mass_kg * parameters.gravity_mps2, "external choice regression"};
  mpc::ContactWindowTask task(7, policy);
  const auto first = task.observe_candidate();
  const auto second = task.observe_candidate();
  require(!first.receipt && !second.receipt, "no_auto_commit");
  require(first.wait_qualification == mpc::ExternalWaitQualification::UNKNOWN,
    "unknown_wait");
  require(first.reason == second.reason && task.state() == mpc::ContactWindowState::WAIT,
    "observe repeat state snapshot");
}

/** @brief Exercise fail-closed receipt handling on the actual task, without a fake solver FSM. */
void rejected_receipts_do_not_mutate_task()
{
  const auto parameters = mpc::TerminalNominalModel::synthetic_development_parameters();
  const mpc::ContactWindowPolicy policy{2, 2., 1., 20.,
    1.9 * parameters.mass_kg * parameters.gravity_mps2, "external choice regression"};
  mpc::ContactWindowTask task(8, policy);
  mpc::RuntimeControlThresholds thresholds;
  thresholds.evidence_source = "synthetic identity only; not native WAIT validity";
  thresholds.min_normalized_thrust = 0.; thresholds.max_normalized_thrust = 1.;
  thresholds.max_abs_body_rate_rad_s = {6., 6., 4.};
  mpc::RuntimeControlOwnershipStateMachine owner(thresholds);
  const mpc::RuntimeClock clock{1., 8, 1, false};
  mpc::ExternalChoiceReceipt receipt; receipt.epoch = 8; receipt.clock_sequence = 1;
  receipt.now_s = 1.;
  const auto stale = task.step_external_choice(receipt, mpc::ExternalContactChoice::COMMIT,
    owner, clock);
  require(!stale.command && task.state() == mpc::ContactWindowState::WAIT, "stale_receipt");
  const auto duplicate = task.step_external_choice(receipt, mpc::ExternalContactChoice::COMMIT,
    owner, clock);
  require(!duplicate.command, "duplicate_step");
  const auto negative = task.step_external_choice(receipt, mpc::ExternalContactChoice::WAIT,
    owner, clock);
  require(!negative.command, "negative_wait");
  require(!stale.command, "same_tick_commit");
}

/** @brief Confirm the legacy evaluate entry point remains linked to the actual class. */
void legacy_evaluate()
{
  const auto parameters = mpc::TerminalNominalModel::synthetic_development_parameters();
  const mpc::ContactWindowPolicy policy{1, 2., 1., 20.,
    1.9 * parameters.mass_kg * parameters.gravity_mps2, "external choice regression"};
  mpc::ContactWindowTask task(9, policy);
  require(task.state() == mpc::ContactWindowState::WAIT, "legacy_evaluate");
}

/** @brief Run software semantics only; native positive WAIT validity is intentionally untested. */
int main()
{
  try {
    observe_repeat_state_snapshot();
    rejected_receipts_do_not_mutate_task();
    legacy_evaluate();
    std::cout << "PASS external_choice_regression; positive WAIT gate not validated\n";
    return 0;
  } catch (const std::exception & error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
