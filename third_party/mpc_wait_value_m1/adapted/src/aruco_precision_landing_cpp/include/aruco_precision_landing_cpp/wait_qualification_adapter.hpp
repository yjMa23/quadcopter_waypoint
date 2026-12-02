// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__WAIT_QUALIFICATION_ADAPTER_HPP_
#define ARUCO_PRECISION_LANDING_CPP__WAIT_QUALIFICATION_ADAPTER_HPP_
#include "aruco_precision_landing_cpp/contact_approach_coverage.hpp"
#include "aruco_precision_landing_cpp/contact_delay_prefix.hpp"
#include <array>
#include <string>

namespace aruco_precision_landing_cpp
{
enum class WaitQualificationStatus {kUnknown, kNegative, kNativePositive, kSoftwareSyntheticPositive};
enum class WaitBoundQualification {kUnqualified, kConditionalAnalytic, kPhysicallySupported};

/** @brief Immutable prepared-candidate and owner identity carried by WAIT evidence. */
struct WaitEvidenceIdentity
{
  std::uint64_t epoch{0}, clock_sequence{0}, request_sequence{0}, owner_generation{0};
  std::uint64_t binder_generation{0}, prediction_generation{0}, source_sequence{0};
  std::size_t point_index{0};
  double prepared_time_s{0.0};
  std::string controller_id, source_id, mapping_id;
};

/** @brief Conservative continuous bound for one arrived 10 ms causal cell. */
struct WaitSafetyCell
{
  std::uint64_t tick{0};
  double begin_s{0.0}, end_s{0.0}, sensor_age_s{0.0};
  double translation_bound_m{0.0}, rotation_bound_rad{0.0};
  double execution_error_m{0.0}, footprint_margin_m{0.0};
  WaitBoundQualification motion{WaitBoundQualification::kUnqualified};
  WaitBoundQualification actuation{WaitBoundQualification::kUnqualified};
  WaitBoundQualification collision{WaitBoundQualification::kUnqualified};
  std::string missing_input;
};

/** @brief Typed causal evidence; no field is a caller-supplied pass boolean. */
struct NativeWaitEvidence
{
  WaitEvidenceIdentity identity;
  std::array<WaitSafetyCell, 5> cells{};
  double deadline_s{0.0}, earliest_terminal_after_wait_s{0.0}, required_dwell_s{1.0};
  double frozen_mass_kg{0.0282};
  double contact_radius_m{NAN};
  std::array<double, 3> frozen_com_m{}, frozen_inertia_kgm2{};
  std::string contact_proxy_id, actuator_configuration_id;
  bool software_synthetic{false};  // Diagnostic label only; it never establishes provenance.
};

/** @brief Result of validating a complete typed WAIT evidence object. */
struct WaitQualificationResult
{
  WaitQualificationStatus status{WaitQualificationStatus::kUnknown};
  std::string reason;
};

/**
 * @brief Validate causal cells, frozen configuration, and post-WAIT deadline feasibility.
 * @param evidence Evidence computed from the current arrived packet and causal history.
 * @return Native positive only when every bound has physical support; conditional or absent
 * terms remain unknown, while a proved unsafe bound or impossible post-WAIT deadline is negative.
 */
WaitQualificationResult qualify_wait_evidence(const NativeWaitEvidence & evidence);

/** @brief Preserve the legacy read-only query as UNKNOWN except for post-WAIT deadline proof. */
WaitQualificationResult qualify_wait_evidence(double now_s, double endpoint_s, double deadline_s,
  const ContactApproachResult * coverage = nullptr,
  const ContactDelayPrefixResult * prefix = nullptr);
}  // namespace aruco_precision_landing_cpp
#endif
