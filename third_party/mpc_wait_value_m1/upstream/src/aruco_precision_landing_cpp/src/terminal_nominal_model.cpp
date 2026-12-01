// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#include "aruco_precision_landing_cpp/terminal_nominal_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <Eigen/Cholesky>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kQuaternionNormTolerance = 1.0e-8;
constexpr double kMinimumQuaternionNorm = 1.0e-12;
constexpr double kGeometryToleranceM = 1.0e-12;
constexpr double kPi = 3.14159265358979323846;

bool finite_quaternion(const Eigen::Quaterniond & q)
{
  return std::isfinite(q.w()) && std::isfinite(q.x()) &&
         std::isfinite(q.y()) && std::isfinite(q.z()) && std::isfinite(q.norm());
}

bool unit_quaternion(const Eigen::Quaterniond & q)
{
  return finite_quaternion(q) && q.norm() >= kMinimumQuaternionNorm &&
         std::abs(q.norm() - 1.0) <= kQuaternionNormTolerance;
}

bool finite_control(const TerminalNominalControl & control)
{
  return std::isfinite(control.collective_thrust_n) &&
         control.body_rate_sp_frd_radps.allFinite();
}

bool geometry_supported(const TerminalNominalParameters & p)
{
  if (!p.r_bc_body_m.allFinite() || !p.r_dc_deck_m.allFinite() ||
    !p.r_bg_body_m.allFinite() || !std::isfinite(p.deck_half_length_x_m) ||
    !std::isfinite(p.deck_half_width_y_m) ||
    p.deck_half_length_x_m <= 0.0 || p.deck_half_width_y_m <= 0.0 ||
    std::abs(p.r_dc_deck_m.z()) > kGeometryToleranceM)
  {
    return false;
  }

  std::array<Eigen::Vector3d, 3> directions;
  for (std::size_t i = 0; i < p.support_points_body_m.size(); ++i) {
    const auto & point = p.support_points_body_m[i];
    if (!point.allFinite() ||
      std::abs(point.z() - p.r_bc_body_m.z()) > kGeometryToleranceM)
    {
      return false;
    }
    for (std::size_t j = 0; j < i; ++j) {
      const Eigen::Vector3d delta = point - p.support_points_body_m[j];
      const double length = delta.stableNorm();
      if (!delta.allFinite() || !std::isfinite(length) || length <= kGeometryToleranceM) {
        return false;
      }
      if (j == 0) {
        directions[i - 1] = delta / length;
      }
    }
  }

  for (std::size_t i = 0; i < directions.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (directions[i].cross(directions[j]).norm() > 1.0e-12) {
        return true;
      }
    }
  }
  return false;
}

void set_reason(std::string * reason, const std::string & value)
{
  if (reason != nullptr) {
    *reason = value;
  }
}

Eigen::Matrix<double, 10, 1> derivative_vector(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalNominalParameters & parameters, bool * ok)
{
  Eigen::Matrix<double, 10, 1> result;
  result.setConstant(std::numeric_limits<double>::quiet_NaN());
  *ok = false;

  const Eigen::Quaterniond q = state.orientation_body_frd_to_ned;
  if (!finite_quaternion(q) || q.norm() < kMinimumQuaternionNorm) {
    return result;
  }
  const Eigen::Quaterniond q_unit = q.normalized();
  const Eigen::Matrix3d r_n_b = q_unit.toRotationMatrix();
  const Eigen::Vector3d thrust_body_n{0.0, 0.0, -control.collective_thrust_n};
  const Eigen::Vector3d acceleration =
    Eigen::Vector3d{0.0, 0.0, parameters.gravity_mps2} +
    r_n_b * thrust_body_n / parameters.mass_kg;

  Eigen::Quaterniond omega_q{
    0.0,
    control.body_rate_sp_frd_radps.x(),
    control.body_rate_sp_frd_radps.y(),
    control.body_rate_sp_frd_radps.z()};
  Eigen::Quaterniond q_dot = q * omega_q;
  q_dot.coeffs() *= 0.5;

  result.segment<3>(0) = state.velocity_com_ned_mps;
  result.segment<3>(3) = acceleration;
  result(6) = q_dot.w();
  result(7) = q_dot.x();
  result(8) = q_dot.y();
  result(9) = q_dot.z();
  *ok = result.allFinite();
  return result;
}

TerminalNominalState state_from_vector(const Eigen::Matrix<double, 10, 1> & x)
{
  TerminalNominalState state;
  state.position_com_ned_m = x.segment<3>(0);
  state.velocity_com_ned_mps = x.segment<3>(3);
  state.orientation_body_frd_to_ned = Eigen::Quaterniond{x(6), x(7), x(8), x(9)};
  return state;
}

ContactRelativeStateResult invalid_contact(
  ContactRelativeStateFailure failure, const std::string & reason)
{
  ContactRelativeStateResult result;
  result.failure = failure;
  result.failure_reason = reason;
  return result;
}

bool all_finite(const TerminalImpactOutput & impact)
{
  const std::array<double, 11> values{
    impact.signed_normal_velocity_mps,
    impact.tangential_velocity_squared_m2ps2,
    impact.effective_mass_kg,
    impact.smooth_approach_speed_mps,
    impact.smooth_normal_impulse_ns,
    impact.smooth_incident_energy_j,
    impact.smooth_separating_speed_mps,
    impact.raw_approach_speed_mps,
    impact.raw_normal_impulse_ns,
    impact.raw_incident_energy_j,
    impact.raw_separating_speed_mps};
  return std::all_of(values.begin(), values.end(), [](double value) {
    return std::isfinite(value);
  });
}

bool contact_and_impact(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
  ContactRelativeStateResult * contact, TerminalImpactOutput * impact, std::string * reason)
{
  *contact = TerminalNominalModel::contact_output(state, control, deck, parameters);
  if (!contact->valid) {
    set_reason(reason, "contact output invalid: " + contact->failure_reason);
    return false;
  }
  if (!TerminalNominalModel::impact_output(
      state, control, deck, parameters, impact, reason))
  {
    return false;
  }
  return true;
}

}  // namespace

TerminalNominalParameters TerminalNominalModel::synthetic_development_parameters()
{
  TerminalNominalParameters parameters;
  parameters.evidence = "SYNTHETIC_DEVELOPMENT";
  parameters.mass_kg = 1.5;
  parameters.gravity_mps2 = 9.81;
  parameters.inertia_com_body_kgm2 =
    (Eigen::Vector3d{0.025, 0.030, 0.045}).asDiagonal();
  parameters.r_bg_body_m = {0.02, -0.01, 0.03};
  parameters.support_points_body_m =
    ContactRelativeState::x500_marine_default_geometry().support_points_body_frd_m;
  parameters.r_bc_body_m = {0.0, 0.0, 0.227};
  parameters.r_dc_deck_m = Eigen::Vector3d::Zero();
  parameters.deck_half_length_x_m = 1.2;
  parameters.deck_half_width_y_m = 1.2;
  parameters.restitution = 0.15;
  parameters.smooth_positive_epsilon_mps = 1.0e-4;
  return parameters;
}

bool TerminalNominalModel::validate_parameters(
  const TerminalNominalParameters & p, std::string * reason)
{
  if (p.evidence != "SYNTHETIC_DEVELOPMENT") {
    set_reason(reason, "evidence must equal SYNTHETIC_DEVELOPMENT");
    return false;
  }
  if (!std::isfinite(p.mass_kg) || !std::isfinite(p.gravity_mps2) ||
    !std::isnormal(p.mass_kg) || !std::isnormal(p.gravity_mps2) ||
    p.mass_kg <= 0.0 || p.gravity_mps2 <= 0.0 ||
    !std::isfinite(p.mass_kg * p.gravity_mps2) ||
    !std::isfinite(1.0 / p.mass_kg))
  {
    set_reason(reason, "mass/gravity must be positive, finite and numerically usable");
    return false;
  }
  if (!p.inertia_com_body_kgm2.allFinite() ||
    (p.inertia_com_body_kgm2 - p.inertia_com_body_kgm2.transpose()).cwiseAbs().maxCoeff() >
    1.0e-12)
  {
    set_reason(reason, "inertia must be finite and symmetric");
    return false;
  }
  Eigen::LLT<Eigen::Matrix3d> llt(p.inertia_com_body_kgm2);
  if (llt.info() != Eigen::Success) {
    set_reason(reason, "inertia must be SPD");
    return false;
  }
  const Eigen::Matrix3d inverse =
    llt.solve(Eigen::Matrix3d::Identity());
  if (!inverse.allFinite() || !std::isfinite(p.inertia_com_body_kgm2.determinant())) {
    set_reason(reason, "inertia inverse/determinant is numerically invalid");
    return false;
  }
  if (!geometry_supported(p)) {
    set_reason(reason, "contact/deck geometry is invalid");
    return false;
  }
  if (!std::isfinite(p.restitution) || p.restitution < 0.0 || p.restitution > 1.0 ||
    !std::isfinite(p.smooth_positive_epsilon_mps) ||
    p.smooth_positive_epsilon_mps <= 0.0)
  {
    set_reason(reason, "restitution must be in [0,1] and smoothing epsilon positive");
    return false;
  }

  // These checks reject finite-but-overflowing parameter combinations without inventing physical limits.
  const std::array<double, 8> numeric_checks{
    p.r_bg_body_m.squaredNorm(), p.r_bc_body_m.squaredNorm(), p.r_dc_deck_m.squaredNorm(),
    p.deck_half_length_x_m * p.deck_half_length_x_m,
    p.deck_half_width_y_m * p.deck_half_width_y_m,
    p.smooth_positive_epsilon_mps * p.smooth_positive_epsilon_mps,
    p.inertia_com_body_kgm2.squaredNorm(), inverse.squaredNorm()};
  if (!std::all_of(numeric_checks.begin(), numeric_checks.end(), [](double value) {
      return std::isfinite(value);
    }))
  {
    set_reason(reason, "finite parameters would overflow required algebra");
    return false;
  }
  for (const auto & support : p.support_points_body_m) {
    if (!std::isfinite(support.squaredNorm())) {
      set_reason(reason, "support geometry overflows required algebra");
      return false;
    }
  }
  return true;
}

bool TerminalNominalModel::validate_state(
  const TerminalNominalState & state, std::string * reason)
{
  if (!state.position_com_ned_m.allFinite() || !state.velocity_com_ned_mps.allFinite()) {
    set_reason(reason, "state position/velocity must be finite");
    return false;
  }
  if (!unit_quaternion(state.orientation_body_frd_to_ned)) {
    set_reason(reason, "state quaternion must be finite and unit within 1e-8");
    return false;
  }
  if (!std::isfinite(state.position_com_ned_m.squaredNorm()) ||
    !std::isfinite(state.velocity_com_ned_mps.squaredNorm()))
  {
    set_reason(reason, "state magnitude overflows required algebra");
    return false;
  }
  return true;
}

bool TerminalNominalModel::validate_control(
  const TerminalNominalControl & control, std::string * reason)
{
  if (!finite_control(control) ||
    !std::isfinite(control.body_rate_sp_frd_radps.squaredNorm()))
  {
    set_reason(reason, "control must be finite and numerically usable");
    return false;
  }
  return true;
}

bool TerminalNominalModel::validate_deck_node(
  const TerminalDeckNode & deck, std::string * reason)
{
  if (!deck.position_ned_m.allFinite() || !deck.velocity_ned_mps.allFinite() ||
    !deck.angular_velocity_deck_radps.allFinite() ||
    !deck.desired_contact_position_deck_m.allFinite() ||
    !deck.desired_contact_velocity_deck_mps.allFinite())
  {
    set_reason(reason, "deck node vectors must be finite");
    return false;
  }
  if (!unit_quaternion(deck.orientation_deck_up_to_ned)) {
    set_reason(reason, "deck quaternion must be finite and unit within 1e-8");
    return false;
  }
  const std::array<double, 5> checks{
    deck.position_ned_m.squaredNorm(), deck.velocity_ned_mps.squaredNorm(),
    deck.angular_velocity_deck_radps.squaredNorm(),
    deck.desired_contact_position_deck_m.squaredNorm(),
    deck.desired_contact_velocity_deck_mps.squaredNorm()};
  if (!std::all_of(checks.begin(), checks.end(), [](double value) {
      return std::isfinite(value);
    }))
  {
    set_reason(reason, "deck node magnitude overflows required algebra");
    return false;
  }
  return true;
}

bool TerminalNominalModel::continuous_dynamics(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalNominalParameters & parameters, TerminalNominalDerivative * derivative,
  std::string * reason)
{
  if (derivative == nullptr) {
    set_reason(reason, "derivative output is null");
    return false;
  }
  if (!validate_parameters(parameters, reason) ||
    !validate_state(state, reason) || !validate_control(control, reason))
  {
    return false;
  }
  bool ok = false;
  const auto flat = derivative_vector(state, control, parameters, &ok);
  if (!ok) {
    set_reason(reason, "continuous dynamics produced non-finite output");
    return false;
  }
  derivative->position_dot_ned_mps = flat.segment<3>(0);
  derivative->velocity_dot_ned_mps2 = flat.segment<3>(3);
  derivative->quaternion_dot = Eigen::Quaterniond{flat(6), flat(7), flat(8), flat(9)};
  return true;
}

bool TerminalNominalModel::rk4_step(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalNominalParameters & parameters, double dt_s,
  TerminalNominalState * next_state, std::string * reason)
{
  if (next_state == nullptr) {
    set_reason(reason, "next_state output is null");
    return false;
  }
  if (!validate_parameters(parameters, reason) ||
    !validate_state(state, reason) || !validate_control(control, reason) ||
    !std::isfinite(dt_s) || dt_s <= 0.0)
  {
    if (!std::isfinite(dt_s) || dt_s <= 0.0) {
      set_reason(reason, "RK4 dt must be positive and finite");
    }
    return false;
  }

  const Eigen::Matrix<double, 10, 1> x = pack_state(state);
  auto evaluate = [&](const Eigen::Matrix<double, 10, 1> & value, bool * ok) {
      const TerminalNominalState intermediate = state_from_vector(value);
      if (!intermediate.position_com_ned_m.allFinite() ||
        !intermediate.velocity_com_ned_mps.allFinite() ||
        !finite_quaternion(intermediate.orientation_body_frd_to_ned) ||
        intermediate.orientation_body_frd_to_ned.norm() < kMinimumQuaternionNorm)
      {
        *ok = false;
        Eigen::Matrix<double, 10, 1> bad;
        bad.setConstant(std::numeric_limits<double>::quiet_NaN());
        return bad;
      }
      return derivative_vector(intermediate, control, parameters, ok);
    };

  bool ok1 = false;
  const auto k1 = evaluate(x, &ok1);
  bool ok2 = false;
  const auto k2 = evaluate(x + 0.5 * dt_s * k1, &ok2);
  bool ok3 = false;
  const auto k3 = evaluate(x + 0.5 * dt_s * k2, &ok3);
  bool ok4 = false;
  const auto k4 = evaluate(x + dt_s * k3, &ok4);
  if (!(ok1 && ok2 && ok3 && ok4)) {
    set_reason(reason, "RK4 intermediate dynamics became non-finite or quaternion degenerate");
    return false;
  }

  const Eigen::Matrix<double, 10, 1> integrated =
    x + dt_s * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
  if (!integrated.allFinite()) {
    set_reason(reason, "RK4 integrated state is non-finite");
    return false;
  }

  *next_state = state_from_vector(integrated);
  if (!finite_quaternion(next_state->orientation_body_frd_to_ned) ||
    next_state->orientation_body_frd_to_ned.norm() < kMinimumQuaternionNorm)
  {
    set_reason(reason, "RK4 quaternion cannot be normalized");
    return false;
  }
  next_state->orientation_body_frd_to_ned.normalize();
  return validate_state(*next_state, reason);
}

ContactRelativeStateResult TerminalNominalModel::contact_output(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
  double sample_time_s)
{
  std::string reason;
  if (!validate_parameters(parameters, &reason)) {
    return invalid_contact(ContactRelativeStateFailure::kInvalidGeometry, reason);
  }
  if (!validate_state(state, &reason) || !validate_control(control, &reason) ||
    !validate_deck_node(deck, &reason) || !std::isfinite(sample_time_s))
  {
    return invalid_contact(ContactRelativeStateFailure::kNonFiniteInput, reason);
  }

  const Eigen::Matrix3d r_n_b =
    state.orientation_body_frd_to_ned.toRotationMatrix();
  const Eigen::Matrix3d r_n_d =
    deck.orientation_deck_up_to_ned.toRotationMatrix();

  ContactRelativeStateInput input;
  input.geometry.uav_contact_reference_body_frd_m = parameters.r_bc_body_m;
  input.geometry.support_points_body_frd_m = parameters.support_points_body_m;
  input.geometry.deck_target_contact_reference_deck_m = parameters.r_dc_deck_m;
  input.geometry.deck_half_length_x_m = parameters.deck_half_length_x_m;
  input.geometry.deck_half_width_y_m = parameters.deck_half_width_y_m;

  input.uav.position_ned_m =
    state.position_com_ned_m - r_n_b * parameters.r_bg_body_m;
  input.uav.linear_velocity_origin_ned_mps =
    state.velocity_com_ned_mps -
    r_n_b * control.body_rate_sp_frd_radps.cross(parameters.r_bg_body_m);
  input.uav.orientation_body_frd_to_ned = state.orientation_body_frd_to_ned;
  input.uav.angular_velocity_body_frd_radps = control.body_rate_sp_frd_radps;
  input.uav.pose_valid = true;
  input.uav.twist_valid = true;
  input.uav.pose_sample_time_s = sample_time_s;
  input.uav.twist_sample_time_s = sample_time_s;

  input.deck.position_ned_m = deck.position_ned_m;
  input.deck.linear_velocity_origin_ned_mps = deck.velocity_ned_mps;
  input.deck.orientation_deck_up_to_ned = deck.orientation_deck_up_to_ned;
  input.deck.angular_velocity_ned_radps = r_n_d * deck.angular_velocity_deck_radps;
  input.deck.pose_valid = true;
  input.deck.twist_valid = true;
  input.deck.pose_sample_time_s = sample_time_s;
  input.deck.twist_sample_time_s = sample_time_s;

  input.timing.evaluation_time_s = sample_time_s;
  input.timing.maximum_input_age_s = 0.0;
  input.timing.maximum_time_skew_s = 0.0;
  return ContactRelativeState::compute(input);
}

bool TerminalNominalModel::impact_output(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
  TerminalImpactOutput * impact, std::string * reason)
{
  if (impact == nullptr) {
    set_reason(reason, "impact output is null");
    return false;
  }
  if (!validate_parameters(parameters, reason) || !validate_state(state, reason) ||
    !validate_control(control, reason) || !validate_deck_node(deck, reason))
  {
    return false;
  }

  const Eigen::Matrix3d r_n_b = state.orientation_body_frd_to_ned.toRotationMatrix();
  const Eigen::Matrix3d r_n_d = deck.orientation_deck_up_to_ned.toRotationMatrix();
  const Eigen::Matrix3d r_d_n = r_n_d.transpose();
  const Eigen::Vector3d omega_d_n = r_n_d * deck.angular_velocity_deck_radps;
  const Eigen::Vector3d r_gc_b = parameters.r_bc_body_m - parameters.r_bg_body_m;

  const Eigen::Vector3d p_cu_n =
    state.position_com_ned_m + r_n_b * r_gc_b;
  const Eigen::Vector3d v_cu_n =
    state.velocity_com_ned_mps +
    r_n_b * control.body_rate_sp_frd_radps.cross(r_gc_b);

  const Eigen::Vector3d rho_d = r_d_n * (p_cu_n - deck.position_ned_m);
  const Eigen::Vector3d deck_projection_arm_d{rho_d.x(), rho_d.y(), 0.0};
  const Eigen::Vector3d deck_material_velocity_n =
    deck.velocity_ned_mps +
    omega_d_n.cross(r_n_d * deck_projection_arm_d);
  const Eigen::Vector3d relative_velocity_d =
    r_d_n * (v_cu_n - deck_material_velocity_n);

  const Eigen::Vector3d normal_n = r_n_d.col(2);
  const Eigen::Vector3d normal_b = r_n_b.transpose() * normal_n;
  const Eigen::Vector3d cross = r_gc_b.cross(normal_b);
  Eigen::LLT<Eigen::Matrix3d> llt(parameters.inertia_com_body_kgm2);
  if (llt.info() != Eigen::Success) {
    set_reason(reason, "impact inertia solve failed");
    return false;
  }
  const double kappa =
    1.0 / parameters.mass_kg + cross.dot(llt.solve(cross));
  if (!std::isfinite(kappa) || kappa <= 0.0) {
    set_reason(reason, "impact effective-mass denominator invalid");
    return false;
  }

  impact->signed_normal_velocity_mps = relative_velocity_d.z();
  impact->tangential_velocity_squared_m2ps2 =
    relative_velocity_d.head<2>().squaredNorm();
  impact->effective_mass_kg = 1.0 / kappa;
  const double vn = impact->signed_normal_velocity_mps;
  const double eps = parameters.smooth_positive_epsilon_mps;
  const double root = std::hypot(vn, eps);
  impact->smooth_approach_speed_mps = 0.5 * (root - vn);
  const double separating_positive = 0.5 * (root + vn);
  impact->smooth_normal_impulse_ns =
    (1.0 + parameters.restitution) * impact->effective_mass_kg *
    impact->smooth_approach_speed_mps;
  impact->smooth_incident_energy_j =
    0.5 * impact->effective_mass_kg *
    impact->smooth_approach_speed_mps * impact->smooth_approach_speed_mps;
  impact->smooth_separating_speed_mps =
    separating_positive + parameters.restitution * impact->smooth_approach_speed_mps;

  impact->raw_approach_speed_mps = std::max(-vn, 0.0);
  impact->raw_normal_impulse_ns =
    (1.0 + parameters.restitution) * impact->effective_mass_kg *
    impact->raw_approach_speed_mps;
  impact->raw_incident_energy_j =
    0.5 * impact->effective_mass_kg *
    impact->raw_approach_speed_mps * impact->raw_approach_speed_mps;
  impact->raw_separating_speed_mps =
    std::max(vn, 0.0) + parameters.restitution * impact->raw_approach_speed_mps;

  if (!all_finite(*impact)) {
    set_reason(reason, "impact surrogate produced non-finite output");
    return false;
  }
  return true;
}

bool TerminalNominalModel::stage_residual(
  const TerminalNominalState & state, const TerminalNominalControl & previous_control,
  const TerminalNominalControl & control, const TerminalDeckNode & deck,
  const TerminalNominalParameters & parameters, Eigen::Matrix<double, 20, 1> * residual,
  std::string * reason)
{
  if (residual == nullptr) {
    set_reason(reason, "stage residual output is null");
    return false;
  }
  if (!validate_control(previous_control, reason)) {
    return false;
  }
  ContactRelativeStateResult contact;
  TerminalImpactOutput unused;
  if (!contact_and_impact(
      state, control, deck, parameters, &contact, &unused, reason))
  {
    return false;
  }
  const auto u = pack_control(control);
  const auto a = pack_control(previous_control);
  Eigen::Matrix<double, 4, 1> hover;
  hover << parameters.mass_kg * parameters.gravity_mps2, 0.0, 0.0, 0.0;
  Eigen::Matrix<double, 4, 1> effort_scale;
  effort_scale << parameters.mass_kg * parameters.gravity_mps2, 1.5, 1.5, 1.5;
  Eigen::Matrix<double, 4, 1> slew_scale;
  slew_scale << 3.0, 0.15, 0.15, 0.15;

  residual->segment<3>(0) =
    (contact.output.position_error_deck_m - deck.desired_contact_position_deck_m) / 0.2;
  residual->segment<3>(3) =
    (contact.output.inertial_relative_velocity_deck_mps -
    deck.desired_contact_velocity_deck_mps) / 0.2;
  residual->segment<3>(6) = contact.output.attitude_error_rad / 0.2;
  residual->segment<3>(9) = contact.output.angular_rate_error_deck_radps / 0.3;
  residual->segment<4>(12) = (u - hover).cwiseQuotient(effort_scale);
  residual->segment<4>(16) = (u - a).cwiseQuotient(slew_scale);
  if (!residual->allFinite()) {
    set_reason(reason, "stage residual is non-finite");
    return false;
  }
  return true;
}

bool TerminalNominalModel::terminal_residual(
  const TerminalNominalState & state, const TerminalNominalControl & terminal_control,
  const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
  Eigen::Matrix<double, 15, 1> * residual, std::string * reason)
{
  if (residual == nullptr) {
    set_reason(reason, "terminal residual output is null");
    return false;
  }
  ContactRelativeStateResult contact;
  TerminalImpactOutput impact;
  if (!contact_and_impact(
      state, terminal_control, deck, parameters, &contact, &impact, reason))
  {
    return false;
  }
  residual->segment<3>(0) =
    (contact.output.position_error_deck_m - deck.desired_contact_position_deck_m) / 0.2;
  residual->segment<3>(3) =
    (contact.output.inertial_relative_velocity_deck_mps -
    deck.desired_contact_velocity_deck_mps) / 0.2;
  residual->segment<3>(6) = contact.output.attitude_error_rad / 0.2;
  residual->segment<3>(9) = contact.output.angular_rate_error_deck_radps / 0.3;
  (*residual)(12) = impact.smooth_normal_impulse_ns / 0.1;
  (*residual)(13) = impact.smooth_incident_energy_j / 0.005;
  (*residual)(14) = impact.smooth_separating_speed_mps / 0.02;
  if (!residual->allFinite()) {
    set_reason(reason, "terminal residual is non-finite");
    return false;
  }
  return true;
}

bool TerminalNominalModel::path_margins(
  const TerminalNominalState & state, const TerminalNominalControl & previous_control,
  const TerminalNominalControl & control, const TerminalDeckNode & deck,
  const TerminalNominalParameters & parameters, Eigen::Matrix<double, 39, 1> * margins,
  std::string * reason)
{
  if (margins == nullptr) {
    set_reason(reason, "path margins output is null");
    return false;
  }
  if (!validate_control(previous_control, reason)) {
    return false;
  }
  const auto contact = contact_output(state, control, deck, parameters);
  if (!contact.valid) {
    set_reason(reason, "contact output invalid: " + contact.failure_reason);
    return false;
  }
  int index = 0;
  for (const auto & support : contact.output.support_points) {
    const double x = support.position_deck_m.x();
    const double y = support.position_deck_m.y();
    (*margins)(index++) = support.signed_gap_m / 0.2;
    (*margins)(index++) = (parameters.deck_half_length_x_m - x) /
      parameters.deck_half_length_x_m;
    (*margins)(index++) = (parameters.deck_half_length_x_m + x) /
      parameters.deck_half_length_x_m;
    (*margins)(index++) = (parameters.deck_half_width_y_m - y) /
      parameters.deck_half_width_y_m;
    (*margins)(index++) = (parameters.deck_half_width_y_m + y) /
      parameters.deck_half_width_y_m;
  }

  const Eigen::Matrix<double, 4, 1> u = pack_control(control);
  const Eigen::Matrix<double, 4, 1> a = pack_control(previous_control);
  Eigen::Matrix<double, 4, 1> lower, upper, scale, slew;
  lower << 0.0, -1.5, -1.5, -1.5;
  upper << 30.0, 1.5, 1.5, 1.5;
  scale << 30.0, 1.5, 1.5, 1.5;
  slew << 3.0, 0.15, 0.15, 0.15;
  for (int i = 0; i < 4; ++i) {
    (*margins)(index++) = (u(i) - lower(i)) / scale(i);
    (*margins)(index++) = (upper(i) - u(i)) / scale(i);
  }
  for (int i = 0; i < 4; ++i) {
    (*margins)(index++) = 1.0 - (u(i) - a(i)) / slew(i);
    (*margins)(index++) = 1.0 + (u(i) - a(i)) / slew(i);
  }
  const double attitude_limit = 2.0 * kPi / 3.0;
  (*margins)(index++) =
    1.0 - contact.output.attitude_error_rad.squaredNorm() /
    (attitude_limit * attitude_limit);
  const double q_norm_squared = state.orientation_body_frd_to_ned.squaredNorm();
  (*margins)(index++) = q_norm_squared - 0.25;
  (*margins)(index++) = 2.25 - q_norm_squared;

  if (index != 39 || !margins->allFinite()) {
    set_reason(reason, "path margins are non-finite or layout mismatch");
    return false;
  }
  return true;
}

bool TerminalNominalModel::terminal_margins(
  const TerminalNominalState & state, const TerminalNominalControl & terminal_control,
  const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
  Eigen::Matrix<double, 42, 1> * margins, std::string * reason)
{
  if (margins == nullptr) {
    set_reason(reason, "terminal margins output is null");
    return false;
  }
  ContactRelativeStateResult contact;
  TerminalImpactOutput impact;
  if (!contact_and_impact(
      state, terminal_control, deck, parameters, &contact, &impact, reason))
  {
    return false;
  }

  int index = 0;
  for (const auto & support : contact.output.support_points) {
    const double x = support.position_deck_m.x();
    const double y = support.position_deck_m.y();
    (*margins)(index++) = support.signed_gap_m / 0.2;
    (*margins)(index++) = (parameters.deck_half_length_x_m - x) /
      parameters.deck_half_length_x_m;
    (*margins)(index++) = (parameters.deck_half_length_x_m + x) /
      parameters.deck_half_length_x_m;
    (*margins)(index++) = (parameters.deck_half_width_y_m - y) /
      parameters.deck_half_width_y_m;
    (*margins)(index++) = (parameters.deck_half_width_y_m + y) /
      parameters.deck_half_width_y_m;
  }
  for (const auto & support : contact.output.support_points) {
    (*margins)(index++) = (0.01 - support.signed_gap_m) / 0.01;
  }
  for (const auto & support : contact.output.support_points) {
    const double vn = support.normal_relative_velocity_mps;
    (*margins)(index++) = (vn + 0.05) / 0.05;
    (*margins)(index++) = (0.02 - vn) / 0.05;
  }
  for (const auto & support : contact.output.support_points) {
    const double vt2 = support.tangential_relative_velocity_deck_mps.head<2>().squaredNorm();
    (*margins)(index++) = 1.0 - vt2 / (0.15 * 0.15);
  }
  (*margins)(index++) =
    1.0 - contact.output.position_error_deck_m.head<2>().squaredNorm() / (0.15 * 0.15);
  (*margins)(index++) =
    1.0 - contact.output.attitude_error_rad.squaredNorm() / (0.10 * 0.10);
  (*margins)(index++) =
    1.0 - contact.output.angular_rate_error_deck_radps.squaredNorm() / (0.20 * 0.20);
  (*margins)(index++) = 1.0 - impact.smooth_normal_impulse_ns / 0.1;
  (*margins)(index++) = 1.0 - impact.smooth_incident_energy_j / 0.005;
  (*margins)(index++) = 1.0 - impact.smooth_separating_speed_mps / 0.02;

  if (index != 42 || !margins->allFinite()) {
    set_reason(reason, "terminal margins are non-finite or layout mismatch");
    return false;
  }
  return true;
}

Eigen::Matrix<double, 10, 1> TerminalNominalModel::pack_state(
  const TerminalNominalState & state)
{
  Eigen::Matrix<double, 10, 1> x;
  x.segment<3>(0) = state.position_com_ned_m;
  x.segment<3>(3) = state.velocity_com_ned_mps;
  x(6) = state.orientation_body_frd_to_ned.w();
  x(7) = state.orientation_body_frd_to_ned.x();
  x(8) = state.orientation_body_frd_to_ned.y();
  x(9) = state.orientation_body_frd_to_ned.z();
  return x;
}

Eigen::Matrix<double, 4, 1> TerminalNominalModel::pack_control(
  const TerminalNominalControl & control)
{
  Eigen::Matrix<double, 4, 1> u;
  u << control.collective_thrust_n,
    control.body_rate_sp_frd_radps.x(),
    control.body_rate_sp_frd_radps.y(),
    control.body_rate_sp_frd_radps.z();
  return u;
}

Eigen::Matrix<double, 19, 1> TerminalNominalModel::pack_deck_node(
  const TerminalDeckNode & deck)
{
  Eigen::Matrix<double, 19, 1> d;
  d.segment<3>(0) = deck.position_ned_m;
  d.segment<3>(3) = deck.velocity_ned_mps;
  d(6) = deck.orientation_deck_up_to_ned.w();
  d(7) = deck.orientation_deck_up_to_ned.x();
  d(8) = deck.orientation_deck_up_to_ned.y();
  d(9) = deck.orientation_deck_up_to_ned.z();
  d.segment<3>(10) = deck.angular_velocity_deck_radps;
  d.segment<3>(13) = deck.desired_contact_position_deck_m;
  d.segment<3>(16) = deck.desired_contact_velocity_deck_mps;
  return d;
}

Eigen::Matrix<double, 33, 1> TerminalNominalModel::pack_parameters(
  const TerminalNominalParameters & p)
{
  Eigen::Matrix<double, 33, 1> out;
  out(0) = p.mass_kg;
  out(1) = p.gravity_mps2;
  out(2) = p.inertia_com_body_kgm2(0, 0);
  out(3) = p.inertia_com_body_kgm2(1, 1);
  out(4) = p.inertia_com_body_kgm2(2, 2);
  out(5) = p.inertia_com_body_kgm2(0, 1);
  out(6) = p.inertia_com_body_kgm2(0, 2);
  out(7) = p.inertia_com_body_kgm2(1, 2);
  out.segment<3>(8) = p.r_bg_body_m;
  out.segment<3>(11) = p.r_bc_body_m;
  out.segment<3>(14) = p.r_dc_deck_m;
  int index = 17;
  for (const auto & support : p.support_points_body_m) {
    out.segment<3>(index) = support;
    index += 3;
  }
  out(29) = p.deck_half_length_x_m;
  out(30) = p.deck_half_width_y_m;
  out(31) = p.restitution;
  out(32) = p.smooth_positive_epsilon_mps;
  return out;
}

Eigen::Matrix<double, 39, 1> TerminalNominalModel::pack_contact_output(
  const ContactRelativeStateOutput & contact)
{
  Eigen::Matrix<double, 39, 1> out;
  out.segment<3>(0) = contact.position_error_deck_m;
  out.segment<3>(3) = contact.inertial_relative_velocity_deck_mps;
  out.segment<3>(6) = contact.attitude_error_rad;
  out.segment<3>(9) = contact.angular_rate_error_deck_radps;
  out.segment<3>(12) = contact.position_error_derivative_deck_mps;
  int index = 15;
  for (const auto & support : contact.support_points) {
    out.segment<3>(index) = support.position_deck_m;
    index += 3;
    out(index++) = support.tangential_relative_velocity_deck_mps.x();
    out(index++) = support.tangential_relative_velocity_deck_mps.y();
    out(index++) = support.normal_relative_velocity_mps;
  }
  return out;
}

Eigen::Matrix<double, 7, 1> TerminalNominalModel::pack_impact_output(
  const TerminalImpactOutput & impact)
{
  Eigen::Matrix<double, 7, 1> out;
  out << impact.signed_normal_velocity_mps,
    impact.tangential_velocity_squared_m2ps2,
    impact.effective_mass_kg,
    impact.smooth_approach_speed_mps,
    impact.smooth_normal_impulse_ns,
    impact.smooth_incident_energy_j,
    impact.smooth_separating_speed_mps;
  return out;
}

}  // namespace aruco_precision_landing_cpp
