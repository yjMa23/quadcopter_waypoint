// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_delay_prefix.hpp"
#include <algorithm>
#include <cmath>

namespace aruco_precision_landing_cpp
{
ContactDelayPrefixResult prepare_contact_delay_prefix(
  const ContactTerminalCandidateInput & in, const ContactAdoptedControl & adopted, bool allow_terminal_tail,
  ContactPredictionPurpose purpose, std::string expected_derived_proof_sha256)
{
  ContactDelayPrefixResult out;
  const auto & req = in.request; const auto & seed = in.initial; std::string reason;
  const auto reject = [&](const std::string & message) {out.reason = message; return out;};
  if ((contact_prediction_uses_simulation_source(purpose) &&
    !ContactPredictionGuard::registered_simulation_derived_proof(expected_derived_proof_sha256)) ||
    (!contact_prediction_uses_simulation_source(purpose) && !expected_derived_proof_sha256.empty()))
  {return reject("unregistered derived proof or purpose");}
  const auto same_control = [](const auto & a, const auto & b) {
      return TerminalNominalModel::pack_control(a) == TerminalNominalModel::pack_control(b);
    };
  if (req.initial_node_index != 0 || !req.fixed_terminal_time_s ||
    !TerminalNmpcSolver::validate_request(req, &reason) || adopted.sequence == 0 ||
    adopted.epoch != req.expected_epoch || !std::isfinite(adopted.adopted_time_s) ||
    adopted.adopted_time_s <= 0 || adopted.adopted_time_s > req.request_time_s ||
    !same_control(adopted.control, req.previous_control) ||
    !same_control(seed.execution.previous_control, req.previous_control) ||
    !same_control(seed.execution.control, req.previous_control) ||
    TerminalNominalModel::pack_state(seed.execution.state) != TerminalNominalModel::pack_state(req.x0) ||
    TerminalNominalModel::pack_parameters(seed.execution.parameters) != TerminalNominalModel::pack_parameters(req.parameters) ||
    seed.execution.parameters.evidence != req.parameters.evidence ||
    seed.now_s != req.request_time_s || seed.execution_anchor_time_s != seed.now_s ||
    seed.interval_begin_s != seed.now_s || seed.interval_end_s != seed.now_s ||
    seed.clock != ContactPredictionClock::kSynthetic || in.packet.clock != seed.clock ||
    seed.epoch != req.expected_epoch || in.packet.epoch != seed.epoch || seed.expected_generation == 0 ||
    seed.source_sequence != in.packet.sequence || in.packet.artifact_id != req.trajectory.provenance ||
    in.packet.origin_time_s != req.trajectory.source_time_s || in.points.size() < 2 ||
    in.points.front().time_s != seed.now_s || in.points.front().point_index != seed.point_index ||
    in.points.back().time_s != *req.fixed_terminal_time_s)
  {return reject("current/adopted/source identity invalid: " + reason);}
  const double target = req.trajectory.epoch_origin_s + req.trajectory.node_times_s[1];
  if (target > *req.fixed_terminal_time_s || (target == *req.fixed_terminal_time_s && !allow_terminal_tail)) {return reject("delay exhausts fixed terminal horizon; no N0 request");}
  const auto boundary = std::find_if(in.points.begin(), in.points.end(),
    [target](const auto & p) {return p.time_s == target;});
  if (boundary == in.points.end()) {return reject("original dense grid has no delay boundary");}
  for (std::size_t k = 0; k < in.points.size(); ++k) {
    const auto & p = in.points[k];
    if (!std::isfinite(p.time_s) || p.point_index >= in.packet.points.size() ||
      in.packet.origin_time_s + in.packet.points[p.point_index].mean.relative_time_s != p.time_s ||
      (k && (p.time_s <= in.points[k - 1].time_s || p.point_index <= in.points[k - 1].point_index ||
      p.time_s - in.points[k - 1].time_s > ContactCandidateRollout::kMaximumRefinedStepS)))
    {return reject("dense source/time grid invalid");}
  }
  // 原canonical source端点必须匹配，不能给旧预测换一个未来均值。
  for (int k = 0; k < 2; ++k) {
    const auto & p = k == 0 ? in.points.front() : *boundary;
    if (p.point_index >= in.packet.points.size()) {return reject("delay source point index out of range");}
    const auto & m = in.packet.points[p.point_index].mean; const auto & d = req.trajectory.nodes[k];
    if (in.packet.origin_time_s + m.relative_time_s != p.time_s || m.position_ned_m != d.position_ned_m ||
      !ContactPredictionGuard::mean_matches_deck_node(in.packet.points[p.point_index], d, purpose))
    {return reject("delay endpoint mean differs from original coarse source");}
  }
  ContactPredictionGuard guard(seed.epoch, seed.clock, purpose, expected_derived_proof_sha256);
  if (guard.ingest(in.packet, seed.now_s, &reason) != ContactPredictionStatus::kAccepted) {
    return reject("current source rejected: " + reason);
  }
  ContactCandidateRolloutRequest roll; roll.initial = seed;
  roll.initial.expected_generation = guard.generation();
  roll.holds = {{target, adopted.control, seed.execution.previous_thrust_error_n, seed.execution.previous_rate_error_radps}};
  roll.points.assign(in.points.begin(), boundary + 1); roll.terminal_interval_begin_s = target;
  out.prefix = ContactCandidateRollout::build(guard, roll);
  if (!out.prefix.plan || !out.prefix.coverage.valid || !out.prefix.coverage.path_feasible) {
    return reject("held adopted-control prefix rejected: " + out.prefix.coverage.reason);
  }
  auto future = in;
  future.request.initial_node_index = 1; future.request.request_time_s = target;
  future.initial = out.prefix.plan->cells.back().right;
  future.initial.expected_generation = seed.expected_generation;
  future.initial.now_s = future.initial.execution_anchor_time_s =
    future.initial.interval_begin_s = future.initial.interval_end_s = target;
  future.request.x0 = future.initial.execution.state;
  future.points.assign(boundary, in.points.end());
  // 独立临时缓存检查Ta freshness，避免用Tc验收隐含延长原source age门。
  ContactPredictionGuard future_guard(seed.epoch, seed.clock, purpose, expected_derived_proof_sha256);
  auto future_use = future.initial; future_use.expected_generation = future_guard.generation();
  if (future_guard.ingest(in.packet, target, &reason) != ContactPredictionStatus::kAccepted ||
    !future_guard.prepare(future_use).contact_input ||
    target - req.trajectory.source_time_s > TerminalNominalModel::kNominalDtS + 1e-10)
  {return reject("future source/request rejected: " + reason);}
  if (target == *req.fixed_terminal_time_s) {
    if (!out.prefix.coverage.terminal_feasible) {return reject("terminal held prefix rejected");}
    out.reason = "qualified terminal tail hold"; return out;
  }
  if (!TerminalNmpcSolver::validate_request(future.request, &reason)) {
    return reject("future source/request rejected: " + reason);
  }
  out.future = std::move(future); return out;
}
}  // namespace aruco_precision_landing_cpp
