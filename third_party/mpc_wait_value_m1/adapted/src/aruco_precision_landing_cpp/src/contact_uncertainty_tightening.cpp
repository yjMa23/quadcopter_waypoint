// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "aruco_precision_landing_cpp/contact_uncertainty_tightening.hpp"

#include <algorithm>
#include <cmath>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kPi = 3.14159265358979323846;

bool nonnegative(double x)
{
  return std::isfinite(x) && x >= 0.0;
}

bool valid_bounds(const ContactRigidBodyErrorBounds & b)
{
  return nonnegative(b.position_m) && nonnegative(b.velocity_mps) &&
         nonnegative(b.orientation_rad) && b.orientation_rad <= kPi &&
         nonnegative(b.angular_velocity_radps);
}

bool valid_envelope(const ContactMotionEnvelope & m)
{
  return nonnegative(m.speed_mps) && nonnegative(m.acceleration_mps2) &&
         nonnegative(m.angular_speed_radps) && nonnegative(m.angular_acceleration_radps2);
}

bool expand(
  const ContactRigidBodyErrorBounds & b, const ContactMotionEnvelope & m, double dt,
  double speed, double angular_speed, ContactRigidBodyErrorBounds * expanded)
{
  if (!valid_bounds(b) || !valid_envelope(m) ||
    m.speed_mps < speed + b.velocity_mps ||
    m.angular_speed_radps < angular_speed + b.angular_velocity_radps)
  {
    return false;
  }
  *expanded = {b.position_m + m.speed_mps * dt,
    b.velocity_mps + m.acceleration_mps2 * dt,
    b.orientation_rad + m.angular_speed_radps * dt,
    b.angular_velocity_radps + m.angular_acceleration_radps2 * dt};
  // 在饱和姿态球前检查overflow，避免min(pi,inf)掩盖非法输入。
  if (!nonnegative(expanded->position_m) || !nonnegative(expanded->velocity_mps) ||
    !nonnegative(expanded->orientation_rad) || !nonnegative(expanded->angular_velocity_radps))
  {
    return false;
  }
  expanded->orientation_rad = std::min(kPi, expanded->orientation_rad);
  return true;
}

double chord(double angle)
{
  return 2.0 * std::sin(0.5 * std::min(kPi, angle));
}

ContactUncertaintyResult failure(const std::string & reason)
{
  ContactUncertaintyResult r;
  r.failure_reason = reason;
  return r;
}
}  // namespace

ContactUncertaintyResult ContactUncertaintyTightening::evaluate(const ContactUncertaintyInput & i)
{
  // 旋转弦长界只覆盖SO(3)；不借用原solver较宽松的1e-8单位范数门。
  const double unit_budget = 64.0 * std::numeric_limits<double>::epsilon();
  if (!std::isfinite(i.state.orientation_body_frd_to_ned.norm()) ||
    !std::isfinite(i.deck.orientation_deck_up_to_ned.norm()) ||
    std::abs(i.state.orientation_body_frd_to_ned.norm() - 1.0) > unit_budget ||
    std::abs(i.deck.orientation_deck_up_to_ned.norm() - 1.0) > unit_budget)
  {
    return failure("contact set mean quaternion must represent SO3 within 64 epsilon");
  }
  std::string reason;
  Eigen::Matrix<double, 39, 1> nominal_path;
  Eigen::Matrix<double, 42, 1> nominal_terminal;
  if (!TerminalNominalModel::path_margins(
      i.state, i.previous_control, i.control, i.deck, i.parameters, &nominal_path, &reason) ||
    !TerminalNominalModel::terminal_margins(
      i.state, i.control, i.deck, i.parameters, &nominal_terminal, &reason))
  {
    return failure("invalid nominal input: " + reason);
  }
  if (!nonnegative(i.rate_command_error_radps) || !nonnegative(i.thrust_error_n) || !nonnegative(i.previous_thrust_error_n) ||
    !nonnegative(i.previous_rate_error_radps) || !nonnegative(i.time_error_s))
  {
    return failure("control/time error radius must be finite and nonnegative");
  }
  ContactRigidBodyErrorBounds uav, deck;
  if (!expand(i.uav, i.uav_motion, i.time_error_s, i.state.velocity_com_ned_mps.norm(),
      i.state.body_rate_frd_radps.norm(), &uav) ||
    !expand(i.deck_error, i.deck_motion, i.time_error_s, i.deck.velocity_ned_mps.norm(),
      i.deck.angular_velocity_deck_radps.norm(), &deck))
  {
    return failure("invalid error bounds or inconsistent time motion envelope");
  }
  const auto contact = TerminalNominalModel::contact_output(i.state, i.control, i.deck, i.parameters);
  TerminalImpactOutput impact;
  if (!contact.valid || !TerminalNominalModel::impact_output(
      i.state, i.control, i.deck, i.parameters, &impact, &reason))
  {
    return failure("invalid contact/impact: " + reason);
  }
  ContactUncertaintyResult r;
  r.path_lower = nominal_path;
  r.terminal_lower = nominal_terminal;
  const Eigen::Matrix3d rb = i.state.orientation_body_frd_to_ned.toRotationMatrix();
  const Eigen::Matrix3d rd = i.deck.orientation_deck_up_to_ned.toRotationMatrix();
  const Eigen::Vector3d omega = i.state.body_rate_frd_radps;
  const auto & p = i.parameters;
  // Slot zero is the single support and slot one is the target tracking reference.
  for (int k : {0, 1}) {
    const Eigen::Vector3d arm =
      (k == 1 ? p.r_bc_body_m : p.support_points_body_m[k]) - p.r_bg_body_m;
    const Eigen::Vector3d rho = rd.transpose() *
      (i.state.position_com_ned_m + rb * arm - i.deck.position_ned_m);
    const Eigen::Vector3d b = rd.transpose() *
      (i.state.velocity_com_ned_mps + rb * omega.cross(arm) - i.deck.velocity_ned_mps);
    const double dp = uav.position_m + deck.position_m +
      chord(uav.orientation_rad) * arm.norm() + chord(deck.orientation_rad) * rho.norm();
    const double db = uav.velocity_mps + deck.velocity_mps +
      chord(uav.orientation_rad) * omega.cross(arm).norm() +
      uav.angular_velocity_radps * arm.norm() + chord(deck.orientation_rad) * b.norm();
    // 甲板材料速度取投影点；位置扰动会改变omega×P*rho，必须保留交叉误差项。
    const double dv = db + i.deck.angular_velocity_deck_radps.norm() * dp +
      deck.angular_velocity_radps * (rho.head<2>().norm() + dp);
    r.position_error_bounds_m(k) = dp;
    r.velocity_error_bounds_mps(k) = dv;
    if (k == 0) {
      Eigen::Matrix<double, 5, 1> geometry;
      geometry << dp / 0.2, dp / p.deck_half_length_x_m, dp / p.deck_half_length_x_m,
        dp / p.deck_half_width_y_m, dp / p.deck_half_width_y_m;
      r.path_lower.segment<5>(5 * k) -= geometry;
      r.terminal_lower.segment<5>(5 * k) -= geometry;
      r.terminal_lower(20 + k) -= dp / 0.01;
      r.terminal_lower(24 + 2 * k) -= dv / 0.05;
      r.terminal_lower(25 + 2 * k) -= dv / 0.05;
      const double vt = contact.output.support_points[k].tangential_relative_velocity_deck_mps.norm();
      r.terminal_lower(32 + k) = 1.0 - std::pow((vt + dv) / 0.15, 2);
    }
  }
  const double theta = uav.orientation_rad + deck.orientation_rad;
  if (!std::isfinite(theta)) {return failure("orientation radius sum overflow");}
  r.attitude_error_upper_rad = std::min(kPi, contact.output.attitude_error_rad.norm() + theta);
  const double dw = chord(theta) * omega.norm() +
    uav.angular_velocity_radps + deck.angular_velocity_radps;
  r.angular_error_upper_radps = contact.output.angular_rate_error_deck_radps.norm() + dw;
  r.path_lower(36) = 1.0 - std::pow(r.attitude_error_upper_rad / (2.0 * kPi / 3.0), 2);
  r.terminal_lower(36) = 1.0 - std::pow(
    (contact.output.position_error_deck_m.head<2>().norm() + r.position_error_bounds_m(1)) / 0.15, 2);
  r.terminal_lower(37) = 1.0 - std::pow(r.attitude_error_upper_rad / 0.10, 2);
  r.terminal_lower(38) = 1.0 - std::pow(r.angular_error_upper_radps / 0.20, 2);

  const Eigen::Vector3d arm = p.r_bc_body_m - p.r_bg_body_m;
  const Eigen::Vector3d h = arm.cross(rb.transpose() * rd.col(2));
  Eigen::LLT<Eigen::Matrix3d> llt(p.inertia_com_body_kgm2);
  const Eigen::Matrix3d inverse = llt.solve(Eigen::Matrix3d::Identity());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(inverse);
  if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
    return failure("inertia inverse spectral bound invalid");
  }
  const double dh = arm.norm() * chord(theta);
  const double denominator = 1.0 / p.mass_kg + h.dot(inverse * h);
  const double denominator_error = eig.eigenvalues().maxCoeff() * (2.0 * h.norm() * dh + dh * dh);
  if (!std::isfinite(denominator) || !std::isfinite(denominator_error)) {
    return failure("effective mass bound overflow");
  }
  r.effective_mass_upper_kg = std::max(impact.effective_mass_kg,
    1.0 / std::max(1.0 / p.mass_kg, denominator - denominator_error));
  r.normal_velocity_lower_mps = impact.signed_normal_velocity_mps - r.velocity_error_bounds_mps(1);
  r.normal_velocity_upper_mps = impact.signed_normal_velocity_mps + r.velocity_error_bounds_mps(1);
  const double lower = r.normal_velocity_lower_mps;
  const double upper = r.normal_velocity_upper_mps;
  const double approach = 0.5 * (std::hypot(lower, p.smooth_positive_epsilon_mps) - lower);
  const double separating = 0.5 * (std::hypot(upper, p.smooth_positive_epsilon_mps) + upper);
  r.terminal_lower(39) = 1.0 - (1.0 + p.restitution) * r.effective_mass_upper_kg * approach / 0.1;
  r.terminal_lower(40) = 1.0 - 0.5 * r.effective_mass_upper_kg * approach * approach / 0.005;
  r.terminal_lower(41) = 1.0 - (separating + p.restitution * approach) / 0.02;

  const double current[4]{i.thrust_error_n, i.rate_command_error_radps,
    i.rate_command_error_radps, i.rate_command_error_radps};
  const double previous[4]{i.previous_thrust_error_n, i.previous_rate_error_radps,
    i.previous_rate_error_radps, i.previous_rate_error_radps};
  const double scale[4]{TerminalNominalModel::kThrustMaxN, 6., 6., 4.};
  const double slew[4]{.1 * TerminalNominalModel::kThrustMaxN, .6, .6, .4};
  for (int k = 0; k < 4; ++k) {
    r.path_lower(20 + 2 * k) -= current[k] / scale[k];
    r.path_lower(21 + 2 * k) -= current[k] / scale[k];
    r.path_lower(28 + 2 * k) -= (current[k] + previous[k]) / slew[k];
    r.path_lower(29 + 2 * k) -= (current[k] + previous[k]) / slew[k];
  }
  if (!r.path_lower.allFinite() || !r.terminal_lower.allFinite() ||
    !r.position_error_bounds_m.allFinite() || !r.velocity_error_bounds_mps.allFinite() ||
    !std::isfinite(r.attitude_error_upper_rad) || !std::isfinite(r.angular_error_upper_radps) ||
    !std::isfinite(r.effective_mass_upper_kg) || !std::isfinite(lower) || !std::isfinite(upper))
  {
    return failure("contact uncertainty algebra overflow/nonfinite");
  }
  // 数值舍入亦不得把任一名义门放宽；全点非负仍不是连续路径或实际接触证书。
  r.path_lower = r.path_lower.cwiseMin(nominal_path);
  r.terminal_lower = r.terminal_lower.cwiseMin(nominal_terminal);
  r.valid = true;
  // 精确边界在独立实现之间可能改变符号；误差带内只记录未分辨，不输出可用窗口证据。
  r.feasible = true;
  bool definitely_infeasible = false;
  for (double margin : r.path_lower) {
    const double budget = 1e-9 + 2e-12 * std::abs(margin);
    r.feasible = r.feasible && margin > budget;
    definitely_infeasible = definitely_infeasible || margin < -budget;
  }
  for (double margin : r.terminal_lower) {
    const double budget = 1e-9 + 2e-12 * std::abs(margin);
    r.feasible = r.feasible && margin > budget;
    definitely_infeasible = definitely_infeasible || margin < -budget;
  }
  r.numerically_resolved = r.feasible || definitely_infeasible;
  return r;
}
}  // namespace aruco_precision_landing_cpp
