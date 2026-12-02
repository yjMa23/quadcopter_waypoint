// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/wait_qualification_adapter.hpp"

#include <cmath>

namespace aruco_precision_landing_cpp
{
WaitQualificationResult qualify_wait_evidence(
  double now_s, double endpoint_s, double deadline_s,
  const ContactApproachResult * coverage, const ContactDelayPrefixResult * prefix)
{
  if (!std::isfinite(now_s) || !std::isfinite(endpoint_s) || !std::isfinite(deadline_s) ||
    endpoint_s <= now_s)
  {
    return {WaitQualificationStatus::kUnknown, "WAIT evidence clock or endpoint is invalid"};
  }
  if (deadline_s - endpoint_s < 1.0) {
    return {WaitQualificationStatus::kNegative,
      "WAIT negative: fixed absolute deadline cannot preserve the common one-second dwell"};
  }
  if (coverage != nullptr && coverage->valid &&
    (!coverage->path_feasible || !coverage->terminal_feasible))
  {
    return {WaitQualificationStatus::kNegative,
      "WAIT negative: same-source ContactApproachCoverage contains a valid negative model guard"};
  }
  if (coverage != nullptr && prefix != nullptr && coverage->valid && coverage->path_feasible &&
    coverage->terminal_feasible && prefix->future)
  {
    return {WaitQualificationStatus::kSoftwareSyntheticPositive,
      "WAIT software synthetic positive: 5 ms numerical prefix is not five native 10 ms safety cells"};
  }
  return {WaitQualificationStatus::kUnknown,
    "WAIT safety unknown: qualified five native 10 ms cells and their owner are unavailable"};
}
}  // namespace aruco_precision_landing_cpp
