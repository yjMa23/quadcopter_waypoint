// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/wait_qualification_adapter.hpp"
#include <iostream>
#include <stdexcept>

namespace mpc = aruco_precision_landing_cpp;

/** @brief Throw a stable regression failure when a typed-evidence invariant changes. */
void require(bool condition, const char * reason) {if (!condition) {throw std::runtime_error(reason);}}

/** @brief Construct complete controlled cells for adapter semantics, never native-source admission. */
mpc::NativeWaitEvidence evidence()
{
  mpc::NativeWaitEvidence value;
  value.identity = {1, 2, 3, 4, 5, 6, 7, 8, 10., "owner", "arrived", "mapping"};
  value.deadline_s = 20.; value.earliest_terminal_after_wait_s = 18.;
  value.frozen_inertia_kgm2 = {1e-5, 1e-5, 2e-5};
  value.contact_radius_m = .02;
  value.contact_proxy_id = "single_proxy"; value.actuator_configuration_id = "frozen_089";
  value.software_synthetic = true;
  for (std::size_t i = 0; i < value.cells.size(); ++i) {
    auto & cell = value.cells[i]; cell.tick = 100 + i;
    cell.begin_s = 10. + .01 * i; cell.end_s = cell.begin_s + .01;
    cell.sensor_age_s = .001; cell.translation_bound_m = .001;
    cell.rotation_bound_rad = .001; cell.execution_error_m = .001; cell.footprint_margin_m = .01;
    cell.motion = cell.actuation = cell.collision = mpc::WaitBoundQualification::kPhysicallySupported;
  }
  return value;
}

/** @brief Exercise complete, missing, negative, stale, and synthetic-non-native outcomes. */
int main()
{
  try {
    auto value = evidence();
    require(mpc::qualify_wait_evidence(value).status ==
      mpc::WaitQualificationStatus::kSoftwareSyntheticPositive, "controlled positive is not native");
    value.software_synthetic = false;
    require(mpc::qualify_wait_evidence(value).status == mpc::WaitQualificationStatus::kUnknown,
      "relabeled synthetic proof must not become native");
    auto missing = value; missing.cells[2].collision = mpc::WaitBoundQualification::kUnqualified;
    missing.cells[2].missing_input = "missing collision proof";
    require(mpc::qualify_wait_evidence(missing).status == mpc::WaitQualificationStatus::kUnknown,
      "missing proof");
    auto negative = value; negative.cells[1].footprint_margin_m = 0.;
    require(mpc::qualify_wait_evidence(negative).status == mpc::WaitQualificationStatus::kNegative,
      "negative footprint");
    auto stale = value; stale.cells[4].begin_s -= .01;
    require(mpc::qualify_wait_evidence(stale).status == mpc::WaitQualificationStatus::kUnknown,
      "stale cell");
    auto deadline = value; deadline.earliest_terminal_after_wait_s = 19.01;
    require(mpc::qualify_wait_evidence(deadline).status == mpc::WaitQualificationStatus::kNegative,
      "deadline");
    std::cout << "PASS native_wait_qualification_regression; controlled positive is non-admission\n";
    return 0;
  } catch (const std::exception & error) {std::cerr << error.what() << '\n'; return 1;}
}
