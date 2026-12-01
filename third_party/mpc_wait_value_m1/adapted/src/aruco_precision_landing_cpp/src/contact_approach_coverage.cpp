// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_approach_coverage.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
double up(double x) {return std::nextafter(x, std::numeric_limits<double>::infinity());}
double add(double a, double b) {return a == 0.0 ? b : (b == 0.0 ? a : up(a + b));}
double mul(double a, double b) {return a == 0.0 || b == 0.0 ? 0.0 : up(a * b);}
double norm(const Eigen::Vector3d & v)
{
  if (v.isZero(0.0)) {return 0.0;}
  double s = 0.0;
  for (double x : v) {s = add(s, mul(x, x));}
  return up(std::sqrt(s));
}
double difference_norm(const Eigen::Vector3d & a, const Eigen::Vector3d & b)
{
  Eigen::Vector3d d;
  for (int k = 0; k < 3; ++k) {d(k) = a(k) == b(k) ? 0.0 : up(std::abs(a(k) - b(k)));}
  return norm(d);
}
double budget(double x) {return add(1e-9, mul(2e-12, std::abs(x)));}
double down(double x, double deduction)
{
  return std::nextafter(x - deduction, -std::numeric_limits<double>::infinity());
}
bool nonnegative(double x) {return std::isfinite(x) && x >= 0.0;}
bool control_equal(const TerminalNominalControl & a, const TerminalNominalControl & b)
{
  return a.collective_thrust_n == b.collective_thrust_n && a.body_rate_sp_frd_radps == b.body_rate_sp_frd_radps;
}
bool state_equal(const TerminalNominalState & a, const TerminalNominalState & b)
{
  return a.body_rate_frd_radps == b.body_rate_frd_radps && a.position_com_ned_m == b.position_com_ned_m && a.velocity_com_ned_mps == b.velocity_com_ned_mps &&
         (a.orientation_body_frd_to_ned.coeffs() == b.orientation_body_frd_to_ned.coeffs() ||
         a.orientation_body_frd_to_ned.coeffs() == -b.orientation_body_frd_to_ned.coeffs());
}
bool motion_equal(const ContactMotionEnvelope & a, const ContactMotionEnvelope & b)
{
  return a.speed_mps == b.speed_mps && a.acceleration_mps2 == b.acceleration_mps2 &&
         a.angular_speed_radps == b.angular_speed_radps && a.angular_acceleration_radps2 == b.angular_acceleration_radps2;
}
bool same_source(const ContactPredictionUse & a, const ContactPredictionUse & b)
{
  return a.epoch == b.epoch && a.clock == b.clock && a.expected_generation == b.expected_generation &&
         a.source_sequence == b.source_sequence && a.now_s == b.now_s &&
         a.relative_clock_error_s == b.relative_clock_error_s && a.contact_time_error_s == b.contact_time_error_s;
}
bool same_physics(const ContactUncertaintyInput & a, const ContactUncertaintyInput & b)
{
  return a.parameters.evidence == b.parameters.evidence &&
         TerminalNominalModel::pack_parameters(a.parameters) == TerminalNominalModel::pack_parameters(b.parameters);
}
bool same_hold(const ContactUncertaintyInput & a, const ContactUncertaintyInput & b)
{
  return control_equal(a.control, b.control) && control_equal(a.previous_control, b.previous_control) &&
         a.thrust_error_n == b.thrust_error_n && a.rate_command_error_radps == b.rate_command_error_radps &&
         a.previous_thrust_error_n == b.previous_thrust_error_n && a.previous_rate_error_radps == b.previous_rate_error_radps;
}
bool point_use(const ContactPredictionUse & u)
{
  return u.interval_begin_s == u.execution_anchor_time_s && u.interval_end_s == u.execution_anchor_time_s;
}
ContactApproachResult failure(ContactApproachStatus status, const std::string & reason, std::size_t cell = 0)
{
  ContactApproachResult r; r.status = status; r.reason = reason; r.failure_cell = cell; return r;
}
template<typename Vector> bool feasible(const Vector & v)
{
  for (double x : v) {if (!std::isfinite(x) || x <= budget(x)) {return false;}}
  return true;
}
}  // namespace

ContactApproachResult ContactApproachCoverage::evaluate(ContactPredictionGuard & guard, const ContactApproachPlan & p)
{
#ifdef __FAST_MATH__
  return failure(ContactApproachStatus::kNumericInvalid, "FAST_MATH has no outward arithmetic qualification");
#endif
  if (!std::numeric_limits<double>::is_iec559 || std::fegetround() != FE_TONEAREST) {
    return failure(ContactApproachStatus::kNumericInvalid, "requires IEEE binary64 and FE_TONEAREST");
  }
  if (!std::isfinite(p.now_s) || p.now_s <= 0.0 || !std::isfinite(p.begin_s) || !std::isfinite(p.end_s) ||
    p.begin_s < p.now_s || p.end_s <= p.begin_s || p.cells.empty() || p.cells.size() > kMaximumCells ||
    !nonnegative(p.entry_thrust_error_n) || !nonnegative(p.entry_rate_error_radps))
  {
    return failure(ContactApproachStatus::kInvalidStructure, "invalid complete interval/entry/cell capacity");
  }
  const auto & first = p.cells.front().left;
  if (first.now_s != p.now_s || first.execution_anchor_time_s != p.begin_s ||
    p.cells.back().right.execution_anchor_time_s != p.end_s || p.terminal.interval_end_s != p.end_s ||
    !same_source(first, p.terminal))
  {
    return failure(ContactApproachStatus::kInvalidStructure, "incomplete source/time identity or terminal extent");
  }
  std::size_t last_hold_begin = 0;
  for (std::size_t k = 0; k < p.cells.size(); ++k) {
    const auto & c = p.cells[k]; const auto & l = c.left; const auto & r = c.right;
    const double dt = r.execution_anchor_time_s - l.execution_anchor_time_s;
    if (c.hold_sequence == 0 || !point_use(l) || !point_use(r) || !std::isfinite(dt) || dt <= 0.0 ||
      dt > TerminalNominalModel::kNominalDtS || !same_source(first, l) || !same_source(first, r) ||
      !same_physics(first.execution, l.execution) || !same_physics(first.execution, r.execution))
    {
      return failure(ContactApproachStatus::kInvalidStructure, "cell/source/physics/time contract invalid", k);
    }
    if (!same_hold(l.execution, r.execution) || !motion_equal(l.execution.uav_motion, r.execution.uav_motion)) {
      return failure(ContactApproachStatus::kHistoryMismatch, "cell crosses held control/history/envelope", k);
    }
    const auto & previous = k ? p.cells[k - 1].right : l;
    if (k && (previous.execution_anchor_time_s != l.execution_anchor_time_s || previous.point_index != l.point_index ||
      !state_equal(previous.execution.state, l.execution.state)))
    {
      return failure(ContactApproachStatus::kInvalidStructure, "coverage hole/overlap or discontinuous boundary", k);
    }
    const bool new_hold = k == 0 || c.hold_sequence != p.cells[k - 1].hold_sequence;
    if (k && new_hold && (p.cells[k - 1].hold_sequence == std::numeric_limits<std::uint64_t>::max() ||
      c.hold_sequence != p.cells[k - 1].hold_sequence + 1))
    {
      return failure(ContactApproachStatus::kHistoryMismatch, "held control sequence skipped/regressed", k);
    }
    if (new_hold) {
      const auto & actual = k ? previous.execution.control : p.entry_control;
      const double thrust = k ? previous.execution.thrust_error_n : p.entry_thrust_error_n;
      const double rate = k ? previous.execution.rate_command_error_radps : p.entry_rate_error_radps;
      if (!control_equal(l.execution.previous_control, actual) || l.execution.previous_thrust_error_n < thrust ||
        l.execution.previous_rate_error_radps < rate)
      {
        return failure(ContactApproachStatus::kHistoryMismatch, "entry/previous does not enclose actual held control", k);
      }
      last_hold_begin = k;
    } else if (!same_hold(previous.execution, l.execution)) {
      return failure(ContactApproachStatus::kHistoryMismatch, "same hold changed current/previous ball", k);
    }
  }
  bool terminal_anchor_found = false;
  for (std::size_t k = last_hold_begin; k < p.cells.size(); ++k) {
    for (const auto * u : {&p.cells[k].left, &p.cells[k].right}) {
      terminal_anchor_found = terminal_anchor_found ||
        (u->execution_anchor_time_s == p.terminal.execution_anchor_time_s && u->point_index == p.terminal.point_index &&
        state_equal(u->execution.state, p.terminal.execution.state) && same_hold(u->execution, p.terminal.execution) &&
        p.terminal.execution.uav.position_m >= u->execution.uav.position_m &&
        p.terminal.execution.uav.velocity_mps >= u->execution.uav.velocity_mps &&
        p.terminal.execution.uav.orientation_rad >= u->execution.uav.orientation_rad &&
        p.terminal.execution.uav.angular_velocity_radps >= u->execution.uav.angular_velocity_radps);
    }
  }
  for (std::size_t k = last_hold_begin; k < p.cells.size(); ++k) {
    if (p.cells[k].right.execution_anchor_time_s < p.terminal.interval_begin_s) {continue;}
    const auto & m = p.cells[k].left.execution.uav_motion; const auto & t = p.terminal.execution.uav_motion;
    if (t.speed_mps < m.speed_mps || t.acceleration_mps2 < m.acceleration_mps2 ||
      t.angular_speed_radps < m.angular_speed_radps || t.angular_acceleration_radps2 < m.angular_acceleration_radps2)
    {
      return failure(ContactApproachStatus::kTerminalMismatch, "terminal motion envelope smaller than witness cells");
    }
  }
  if (!terminal_anchor_found || p.terminal.interval_begin_s < p.cells[last_hold_begin].left.execution_anchor_time_s ||
    !same_physics(first.execution, p.terminal.execution))
  {
    return failure(ContactApproachStatus::kTerminalMismatch, "terminal set/anchor not within final held-control witness");
  }
  ContactApproachResult result; result.path_lower.setConstant(std::numeric_limits<double>::infinity());
  for (std::size_t k = 0; k < p.cells.size(); ++k) {
    const auto & c = p.cells[k]; const auto l = guard.prepare(c.left); const auto r = guard.prepare(c.right);
    if (!l.contact_input || !r.contact_input) {
      return failure(ContactApproachStatus::kPredictionRejected, "endpoint prediction rejected: " + l.reason + "; " + r.reason, k);
    }
    const auto & il = *l.contact_input; const auto & ir = *r.contact_input;
    const double dt = c.right.execution_anchor_time_s - c.left.execution_anchor_time_s;
    TerminalNominalState rolled; std::string reason;
    if (!TerminalNominalModel::rk4_step(il.state, il.control, il.parameters, dt, &rolled, &reason)) {
      return failure(ContactApproachStatus::kDynamicsMismatch, "mean RK4 failed: " + reason, k);
    }
    const Eigen::Quaterniond dq = rolled.orientation_body_frd_to_ned.conjugate() * ir.state.orientation_body_frd_to_ned;
    ContactApproachCellResult cell;
    cell.mean_closure_errors << (rolled.position_com_ned_m - ir.state.position_com_ned_m).norm(),
      (rolled.velocity_com_ned_mps - ir.state.velocity_com_ned_mps).norm(), 2.0 * std::atan2(dq.vec().norm(), std::abs(dq.w()));
    if ((rolled.body_rate_frd_radps - ir.state.body_rate_frd_radps).norm() > 1.e-10 ||
      !cell.mean_closure_errors.allFinite() || cell.mean_closure_errors.maxCoeff() > 1e-10) {
      return failure(ContactApproachStatus::kDynamicsMismatch, "mean endpoint disagrees with held-control dynamics", k);
    }
    const double h = add(up(dt), add(il.time_error_s, ir.time_error_s)); cell.enclosing_duration_s = h;
    const auto & u = il.uav_motion; const auto & d = il.deck_motion;
    const double tl = add(il.uav.orientation_rad, mul(u.angular_speed_radps, il.time_error_s));
    const double rate = std::max(add(il.uav.angular_velocity_radps, mul(u.angular_acceleration_radps2, il.time_error_s)),
      add(ir.uav.angular_velocity_radps, mul(u.angular_acceleration_radps2, ir.time_error_s)));
    const double speed = std::max(add(norm(il.state.velocity_com_ned_mps), add(il.uav.velocity_mps, mul(u.acceleration_mps2, il.time_error_s))),
      add(norm(ir.state.velocity_com_ned_mps), add(ir.uav.velocity_mps, mul(u.acceleration_mps2, ir.time_error_s))));
    const double thrust = add(std::abs(il.control.collective_thrust_n), il.thrust_error_n);
    const double thrust_mass = up(thrust / il.parameters.mass_kg);
    const Eigen::Vector3d a0 = Eigen::Vector3d{0, 0, il.parameters.gravity_mps2} -
      il.state.orientation_body_frd_to_ned.toRotationMatrix().col(2) * (il.control.collective_thrust_n / il.parameters.mass_kg);
    const double needed_acceleration = std::min(add(il.parameters.gravity_mps2, thrust_mass),
      add(norm(a0), add(up(il.thrust_error_n / il.parameters.mass_kg),
      mul(thrust_mass, std::min(2.0, add(tl, mul(u.angular_speed_radps, h)))))));
    if (!std::isfinite(h) || u.acceleration_mps2 < needed_acceleration ||
      u.speed_mps < add(speed, mul(u.acceleration_mps2, mul(h, 0.5))) ||
      u.angular_speed_radps < add(std::max(norm(il.state.body_rate_frd_radps), norm(ir.state.body_rate_frd_radps)), rate) ||
      u.angular_acceleration_radps2 + 1.e-10 < norm(ir.state.body_rate_frd_radps - il.state.body_rate_frd_radps) / dt)
    {
      return failure(ContactApproachStatus::kEnvelopeInvalid, "whole-cell UAV motion envelope inconsistent with ZOH physics/balls", k);
    }
    cell.path_lower = l.margins.path_lower.cwiseMin(r.margins.path_lower);
    for (int foot = 0; foot < 1; ++foot) {
      const double arm_norm = difference_norm(il.parameters.support_points_body_m[foot], il.parameters.r_bg_body_m);
      const double s = add(add(u.speed_mps, d.speed_mps), mul(u.angular_speed_radps, arm_norm));
      // 真正rotation保持杆臂范数；用世界位置三角界避免把浮点旋转乘法当新scalar证书。
      const double radius_l = add(add(difference_norm(il.state.position_com_ned_m, il.deck.position_ned_m), arm_norm),
        add(add(il.uav.position_m, mul(u.speed_mps, il.time_error_s)),
        add(il.deck_error.position_m, mul(d.speed_mps, il.time_error_s))));
      const double radius_r = add(add(difference_norm(ir.state.position_com_ned_m, ir.deck.position_ned_m), arm_norm),
        add(add(ir.uav.position_m, mul(u.speed_mps, ir.time_error_s)),
        add(ir.deck_error.position_m, mul(d.speed_mps, ir.time_error_s))));
      const double radius = add(std::max(radius_l, radius_r), mul(s, mul(h, 0.5)));
      const double curvature = add(add(mul(add(d.angular_acceleration_radps2, mul(d.angular_speed_radps, d.angular_speed_radps)), radius),
        mul(mul(2.0, d.angular_speed_radps), s)),
        add(add(u.acceleration_mps2, d.acceleration_mps2), mul(add(u.angular_acceleration_radps2,
        mul(u.angular_speed_radps, u.angular_speed_radps)), arm_norm)));
      cell.curvature_mps2(foot) = curvature;
      const double displacement = mul(mul(curvature, mul(h, h)), 0.125);
      const double scales[]{0.2, il.parameters.deck_half_length_x_m, il.parameters.deck_half_length_x_m,
        il.parameters.deck_half_width_y_m, il.parameters.deck_half_width_y_m};
      for (int j = 0; j < 5; ++j) {const int index = 5 * foot + j;
        cell.path_lower(index) = down(cell.path_lower(index), up(displacement / scales[j]));}
    }
    const double attitude = std::min(kPi, add(std::max(l.margins.attitude_error_upper_rad, r.margins.attitude_error_upper_rad),
      mul(add(u.angular_speed_radps, d.angular_speed_radps), mul(h, 0.5))));
    cell.path_lower(36) = std::min(cell.path_lower(36), down(1.0, mul(up(attitude / (2.0 * kPi / 3.0)), up(attitude / (2.0 * kPi / 3.0)))));
    cell.path_lower(37) = std::min(cell.path_lower(37), 0.75); cell.path_lower(38) = std::min(cell.path_lower(38), 1.25);
    for (double & x : cell.path_lower) {x = down(x, budget(x));}
    if (!cell.path_lower.allFinite() || !cell.curvature_mps2.allFinite() || !nonnegative(h)) {
      return failure(ContactApproachStatus::kNumericInvalid, "continuous envelope overflow/nonfinite", k);
    }
    result.path_lower = result.path_lower.cwiseMin(cell.path_lower); result.cells.push_back(cell);
  }
  const auto terminal = guard.prepare(p.terminal);
  if (!terminal.contact_input) {return failure(ContactApproachStatus::kPredictionRejected, "terminal prediction rejected: " + terminal.reason);}
  result.terminal_lower = terminal.margins.terminal_lower;
  for (double & x : result.terminal_lower) {x = down(x, budget(x));}
  if (!result.terminal_lower.allFinite()) {return failure(ContactApproachStatus::kNumericInvalid, "nonfinite terminal envelope");}
  result.status = ContactApproachStatus::kEvaluated; result.valid = true;
  result.path_feasible = feasible(result.path_lower); result.terminal_feasible = feasible(result.terminal_lower);
  return result;
}
}  // namespace aruco_precision_landing_cpp
