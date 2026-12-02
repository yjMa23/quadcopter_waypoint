// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/wait_qualification_adapter.hpp"
#include <cmath>

namespace aruco_precision_landing_cpp
{
namespace
{
bool finite_nonnegative(double value) {return std::isfinite(value) && value >= 0.0;}
template<std::size_t Size>
bool finite_array(const std::array<double, Size> & values)
{for (double value : values) {if (!std::isfinite(value)) {return false;}} return true;}
}

WaitQualificationResult validate_synthetic_post_action_transition(
  const SyntheticPostActionIdentity & identity,
  const std::array<SyntheticPostActionObservation, 5> & observations)
{
  if (identity.epoch == 0 || identity.receipt_sequence == 0 || identity.first_tick == 0 ||
    identity.first_source_sequence == 0 || !std::isfinite(identity.first_source_time_s) ||
    identity.controller_id.empty() || identity.source_id.empty() || identity.mapping_id.empty() ||
    identity.candidate_id.empty() || identity.command_id.empty())
  {return {WaitQualificationStatus::kUnknown, "synthetic transition identity is incomplete"};}
  for (std::size_t index = 0; index < observations.size(); ++index) {
    const auto & row = observations[index];
    const double expected_time = identity.first_source_time_s + .01 * static_cast<double>(index);
    if (row.epoch != identity.epoch || row.receipt_sequence != identity.receipt_sequence ||
      row.tick != identity.first_tick + index ||
      row.source_sequence != identity.first_source_sequence + index ||
      std::abs(row.source_time_s - expected_time) > 1e-9 ||
      row.controller_id != identity.controller_id || row.source_id != identity.source_id ||
      row.mapping_id != identity.mapping_id || row.candidate_id != identity.candidate_id ||
      row.command_id != identity.command_id || !finite_array(row.measurement) ||
      !finite_array(row.applied_control))
    {return {WaitQualificationStatus::kUnknown,
        "synthetic transition receipt, command, source clock, measurement, or control mismatch"};}
  }
  return {WaitQualificationStatus::kSoftwareSyntheticPositive,
    "synthetic transition structurally complete; no native qualification or owner mutation"};
}

WaitQualificationResult qualify_wait_evidence(const NativeWaitEvidence & evidence)
{
  const auto & id = evidence.identity;
  if (id.epoch == 0 || id.clock_sequence == 0 || id.request_sequence == 0 ||
    id.owner_generation == 0 || id.binder_generation == 0 || id.prediction_generation == 0 ||
    id.source_sequence == 0 || id.controller_id.empty() || id.source_id.empty() ||
    id.mapping_id.empty())
  {return {WaitQualificationStatus::kUnknown, "WAIT unknown: incomplete immutable identity"};}
  if (evidence.frozen_mass_kg != 0.0282 || !finite_nonnegative(evidence.contact_radius_m) ||
    evidence.contact_proxy_id.empty() ||
    evidence.actuator_configuration_id.empty() ||
    !std::isfinite(evidence.frozen_com_m[0]) || !std::isfinite(evidence.frozen_com_m[1]) ||
    !std::isfinite(evidence.frozen_com_m[2]) ||
    !std::isfinite(evidence.frozen_inertia_kgm2[0]) ||
    !std::isfinite(evidence.frozen_inertia_kgm2[1]) ||
    !std::isfinite(evidence.frozen_inertia_kgm2[2]) ||
    evidence.frozen_inertia_kgm2[0] <= 0.0 || evidence.frozen_inertia_kgm2[1] <= 0.0 ||
    evidence.frozen_inertia_kgm2[2] <= 0.0)
  {return {WaitQualificationStatus::kUnknown, "WAIT unknown: frozen Isaac model/actuator proof missing"};}
  if (!std::isfinite(id.prepared_time_s) || evidence.deadline_s != 10.0 ||
    !std::isfinite(evidence.earliest_terminal_after_wait_s) || evidence.required_dwell_s != 1.0)
  {return {WaitQualificationStatus::kUnknown, "WAIT unknown: earliest terminal/support/dwell duration missing"};}
  if (evidence.earliest_terminal_after_wait_s < id.prepared_time_s + 0.05) {
    return {WaitQualificationStatus::kUnknown, "WAIT unknown: terminal completion precedes WAIT end"};
  }
  if (evidence.earliest_terminal_after_wait_s + evidence.required_dwell_s > evidence.deadline_s) {
    return {WaitQualificationStatus::kNegative,
      "WAIT negative: earliest feasible post-WAIT terminal plus one-second dwell exceeds deadline"};
  }
  for (std::size_t index = 0; index < evidence.cells.size(); ++index) {
    const auto & cell = evidence.cells[index];
    const double expected_begin = id.prepared_time_s + 0.01 * static_cast<double>(index);
    if (cell.tick == 0 || !std::isfinite(cell.begin_s) || !std::isfinite(cell.end_s) ||
      (index > 0 && cell.tick != evidence.cells[index - 1].tick + 1) ||
      std::abs(cell.begin_s - expected_begin) > 1e-9 ||
      std::abs(cell.end_s - expected_begin - 0.01) > 1e-9)
    {return {WaitQualificationStatus::kUnknown, "WAIT unknown: missing or non-consecutive 10 ms cell"};}
    if (!finite_nonnegative(cell.sensor_age_s) || !finite_nonnegative(cell.translation_bound_m) ||
      !finite_nonnegative(cell.rotation_bound_rad) || !finite_nonnegative(cell.execution_error_m) ||
      !std::isfinite(cell.footprint_margin_m))
    {return {WaitQualificationStatus::kUnknown, "WAIT unknown: non-finite continuous cell bound"};}
    // Rotation is converted to a conservative swept distance in the controller frame.
    const double swept_error_m = cell.translation_bound_m + cell.execution_error_m +
      evidence.contact_radius_m * cell.rotation_bound_rad;
    if (cell.footprint_margin_m < swept_error_m) {
      return {WaitQualificationStatus::kNegative, "WAIT negative: conservative cell leaves support footprint"};
    }
    if (cell.motion != WaitBoundQualification::kPhysicallySupported ||
      cell.actuation != WaitBoundQualification::kPhysicallySupported ||
      cell.collision != WaitBoundQualification::kPhysicallySupported)
    {return {WaitQualificationStatus::kUnknown, cell.missing_input.empty() ?
        "WAIT unknown: native motion, actuation, or collision proof missing" : cell.missing_input};}
  }
  if (evidence.software_synthetic) {
    return {WaitQualificationStatus::kSoftwareSyntheticPositive,
      "WAIT software synthetic positive: state-transition test only; no native qualification"};
  }
  // This public value object has no owner-private provenance capability. Relabeling it must
  // therefore fail closed until the linked owner supplies an internally validated receipt.
  return {WaitQualificationStatus::kUnknown,
    "WAIT unknown: owner-validated observation provenance is unavailable"};
}

WaitQualificationResult qualify_wait_evidence(double now_s, double endpoint_s, double deadline_s,
  const ContactApproachResult * coverage, const ContactDelayPrefixResult * prefix)
{
  if (!std::isfinite(now_s) || !std::isfinite(endpoint_s) || !std::isfinite(deadline_s) || endpoint_s <= now_s)
  {return {WaitQualificationStatus::kUnknown, "WAIT evidence clock or endpoint is invalid"};}
  // The current endpoint can be COMMIT-invalid without proving WAIT unsafe.  Its earliest
  // post-WAIT replacement/support duration is not available through this legacy query.
  if (coverage && coverage->valid && (!coverage->path_feasible || !coverage->terminal_feasible))
  {return {WaitQualificationStatus::kNegative, "WAIT negative: same-source coverage has a valid negative guard"};}
  if (coverage && prefix && coverage->valid && coverage->path_feasible &&
    coverage->terminal_feasible && prefix->future)
  {return {WaitQualificationStatus::kSoftwareSyntheticPositive,
      "WAIT software synthetic positive: numerical prefix is not five native 10 ms cells"};}
  (void)deadline_s;
  return {WaitQualificationStatus::kUnknown,
    "WAIT unknown: earliest post-WAIT terminal/support duration and five native cells unavailable"};
}
}  // namespace aruco_precision_landing_cpp
