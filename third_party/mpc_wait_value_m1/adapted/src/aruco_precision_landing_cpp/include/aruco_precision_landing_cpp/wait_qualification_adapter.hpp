// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__WAIT_QUALIFICATION_ADAPTER_HPP_
#define ARUCO_PRECISION_LANDING_CPP__WAIT_QUALIFICATION_ADAPTER_HPP_
#include "aruco_precision_landing_cpp/contact_approach_coverage.hpp"
#include "aruco_precision_landing_cpp/contact_delay_prefix.hpp"

namespace aruco_precision_landing_cpp
{
enum class WaitQualificationStatus {kUnknown, kNegative, kSoftwareSyntheticPositive};

/** @brief Internal WAIT evidence result; software-positive is never native safety qualification. */
struct WaitQualificationResult
{
  WaitQualificationStatus status{WaitQualificationStatus::kUnknown};
  std::string reason;
};

/**
 * @brief Qualify WAIT only from fixed-deadline arithmetic or concrete guard/coverage products.
 * @param now_s Current receipt time in the immutable source clock.
 * @param endpoint_s Bound contact endpoint from the prepared witness.
 * @param deadline_s Original absolute mission deadline; a common 1 s dwell must remain.
 * @param coverage Optional same-source approach coverage computed by ContactPredictionGuard.
 * @param prefix Optional held-previous-command delay prefix for the same source.
 * @return Negative for impossible deadline/valid model evidence, synthetic-positive only for
 * complete software evidence, and unknown whenever provenance or native ownership is absent.
 */
WaitQualificationResult qualify_wait_evidence(
  double now_s, double endpoint_s, double deadline_s,
  const ContactApproachResult * coverage = nullptr,
  const ContactDelayPrefixResult * prefix = nullptr);
}  // namespace aruco_precision_landing_cpp
#endif
