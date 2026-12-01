// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_candidate_rollout.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>

namespace aruco_precision_landing_cpp
{
namespace
{
double up(double x) {return std::nextafter(x, std::numeric_limits<double>::infinity());}
double add(double a, double b) {return a == 0.0 ? b : (b == 0.0 ? a : up(a + b));}
double mul(double a, double b) {return a == 0.0 || b == 0.0 ? 0.0 : up(a * b);}
bool nonnegative(double x) {return std::isfinite(x) && x >= 0.0;}
bool error_valid(const ContactRigidBodyErrorBounds & e)
{
  return nonnegative(e.position_m) && nonnegative(e.velocity_mps) &&
         nonnegative(e.orientation_rad) && e.orientation_rad <= 3.14159265358979323846 &&
         nonnegative(e.angular_velocity_radps);
}
ContactCandidateRolloutResult failure(ContactApproachStatus status, const std::string & reason)
{
  ContactCandidateRolloutResult r; r.coverage.status = status; r.coverage.reason = reason; return r;
}
}  // namespace

ContactCandidateRolloutResult ContactCandidateRollout::build(
  ContactPredictionGuard & guard, const ContactCandidateRolloutRequest & r)
{
#ifdef __FAST_MATH__
  return failure(ContactApproachStatus::kNumericInvalid, "FAST_MATH has no numerical qualification");
#endif
  if (!std::numeric_limits<double>::is_iec559 || std::fegetround() != FE_TONEAREST) {
    return failure(ContactApproachStatus::kNumericInvalid, "requires IEEE binary64 and FE_TONEAREST");
  }
  const auto & initial = r.initial; const auto & in = initial.execution;
  std::string reason;
  if (r.holds.empty() || r.holds.size() > TerminalNominalModel::kNominalHorizonSteps ||
    r.points.size() < 2 || r.points.size() > ContactPredictionGuard::kMaximumPoints ||
    !std::isfinite(initial.now_s) || initial.now_s <= 0.0 || initial.now_s != initial.execution_anchor_time_s ||
    initial.interval_begin_s != initial.now_s || initial.interval_end_s != initial.now_s ||
    r.points.front().time_s != initial.now_s || r.points.front().point_index != initial.point_index ||
    !error_valid(in.uav) || !nonnegative(in.previous_thrust_error_n) || !nonnegative(in.previous_rate_error_radps) ||
    !TerminalNominalModel::validate_state(in.state, &reason) ||
    !TerminalNominalModel::validate_parameters(in.parameters, &reason) ||
    !TerminalNominalModel::validate_control(in.previous_control, &reason))
  {
    return failure(ContactApproachStatus::kInvalidStructure, "invalid rollout initial/holds/points: " + reason);
  }
  double begin = initial.now_s;
  for (const auto & h : r.holds) {
    if (!std::isfinite(h.end_s) || h.end_s <= begin || !nonnegative(h.thrust_error_n) ||
      !nonnegative(h.rate_error_radps) || !TerminalNominalModel::validate_control(h.control, &reason))
    {
      return failure(ContactApproachStatus::kInvalidStructure, "invalid ZOH hold/control ball: " + reason);
    }
    begin = h.end_s;
  }
  const double last_begin = r.holds.size() > 1 ? r.holds[r.holds.size() - 2].end_s : initial.now_s;
  if (r.points.back().time_s != r.holds.back().end_s || !std::isfinite(r.terminal_interval_begin_s) ||
    r.terminal_interval_begin_s < last_begin || r.terminal_interval_begin_s > r.holds.back().end_s)
  {
    return failure(ContactApproachStatus::kTerminalMismatch, "terminal interval not within final hold/complete grid");
  }
  ContactApproachPlan plan; plan.now_s = initial.now_s; plan.begin_s = initial.now_s; plan.end_s = r.holds.back().end_s;
  plan.entry_control = in.previous_control; plan.entry_thrust_error_n = in.previous_thrust_error_n;
  plan.entry_rate_error_radps = in.previous_rate_error_radps;
  TerminalNominalState state = in.state; ContactRigidBodyErrorBounds error = in.uav;
  TerminalNominalControl previous = in.previous_control;
  double previous_thrust = in.previous_thrust_error_n; double previous_rate = in.previous_rate_error_radps;
  std::size_t hold = 0;
  for (std::size_t k = 0; k + 1 < r.points.size(); ++k) {
    const double a = r.points[k].time_s; const double b = r.points[k + 1].time_s; const double dt = b - a;
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(dt) || dt <= 0.0 ||
      dt > kMaximumRefinedStepS || b > r.holds[hold].end_s ||
      (k && r.points[k].point_index <= r.points[k - 1].point_index))
    {
      return failure(ContactApproachStatus::kInvalidStructure, "refined grid invalid or missing hold boundary");
    }
    const auto & h = r.holds[hold];
    ContactApproachCell cell; cell.hold_sequence = hold + 1; cell.left = initial;
    cell.left.point_index = r.points[k].point_index; cell.left.execution_anchor_time_s = a;
    cell.left.interval_begin_s = a; cell.left.interval_end_s = a;
    cell.left.execution.state = state; cell.left.execution.control = h.control;
    cell.left.execution.previous_control = previous; cell.left.execution.thrust_error_n = h.thrust_error_n;
    cell.left.execution.previous_thrust_error_n = previous_thrust; cell.left.execution.previous_rate_error_radps = previous_rate;
    cell.left.execution.rate_command_error_radps = h.rate_error_radps; cell.left.execution.uav = error;
    TerminalNominalState next;
    if (!TerminalNominalModel::rk4_step(state, h.control, in.parameters, dt, &next, &reason)) {
      return failure(ContactApproachStatus::kDynamicsMismatch, "refined RK4 rejected: " + reason);
    }
    // SO3距离与加速度误差的区间最大值，传播同一初始/held-control draw，不能逐节点缩球。
    const double time = up(dt);
    // Propagate a measured-rate radius separately from the held command error. For diagonal
    // inertia, clip is nonexpansive; bound both gyroscopic terms on the enclosing rate ball.
    const auto inertia = in.parameters.inertia_com_body_kgm2.diagonal();
    const double ratio = inertia.maxCoeff() / inertia.minCoeff();
    const double radius = error.angular_velocity_radps;
    const double gyro_error = ratio * (2. * state.body_rate_frd_radps.norm() + radius) * radius;
    const double alpha_error = 12. * ratio * (radius + h.rate_error_radps) + 2. * gyro_error;
    const double rate_bound = add(radius, mul(time, up(alpha_error)));
    const double theta = std::min(3.14159265358979323846,
      add(add(error.orientation_rad, mul(rate_bound, time)), kNumericalAllowance));
    const double acceleration = add(up(h.thrust_error_n / in.parameters.mass_kg),
      mul(up(add(std::abs(h.control.collective_thrust_n), h.thrust_error_n) / in.parameters.mass_kg), std::min(2.0, theta)));
    ContactRigidBodyErrorBounds next_error = error;
    next_error.orientation_rad = theta;
    next_error.angular_velocity_radps = rate_bound;
    next_error.position_m = add(add(add(error.position_m, mul(error.velocity_mps, time)),
      mul(mul(acceleration, mul(time, time)), 0.5)), kNumericalAllowance);
    next_error.velocity_mps = add(add(error.velocity_mps, mul(acceleration, time)), kNumericalAllowance);
    if (!error_valid(next_error) || !std::isfinite(acceleration)) {
      return failure(ContactApproachStatus::kNumericInvalid, "propagated execution ball overflow/nonfinite");
    }
    cell.right = cell.left; cell.right.point_index = r.points[k + 1].point_index;
    cell.right.execution_anchor_time_s = b; cell.right.interval_begin_s = b; cell.right.interval_end_s = b;
    cell.right.execution.state = next; cell.right.execution.uav = next_error;
    plan.cells.push_back(cell); state = next; error = next_error;
    if (b == h.end_s && hold + 1 < r.holds.size()) {
      previous = h.control; previous_thrust = h.thrust_error_n; previous_rate = h.rate_error_radps; ++hold;
    }
  }
  if (r.points.back().point_index <= r.points[r.points.size() - 2].point_index || hold + 1 != r.holds.size()) {
    return failure(ContactApproachStatus::kInvalidStructure, "incomplete ordered prediction grid/hold coverage");
  }
  plan.terminal = plan.cells.back().right; plan.terminal.interval_begin_s = r.terminal_interval_begin_s;
  ContactCandidateRolloutResult result; result.coverage = ContactApproachCoverage::evaluate(guard, plan);
  if (result.coverage.valid) {result.plan = std::move(plan);}
  return result;
}
}  // namespace aruco_precision_landing_cpp
