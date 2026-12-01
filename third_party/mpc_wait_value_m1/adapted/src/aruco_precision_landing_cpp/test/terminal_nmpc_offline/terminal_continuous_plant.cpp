// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#include "terminal_continuous_plant.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <Eigen/Cholesky>
#include <Eigen/LU>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kComparisonBudget = 1.0e-10;
using StateVector = Eigen::Matrix<double, 10, 1>;
using LongMatrix = Eigen::Matrix<long double, 3, 3>;
using LongVector = Eigen::Matrix<long double, 3, 1>;

bool fail(std::string * reason, const char * message)
{
  if (reason != nullptr) {
    try {*reason = message;} catch (...) {}  // 失败原因分配失败也不破坏事务失败语义。
  }
  return false;
}

bool valid_control(const TerminalNominalControl & u)
{
  return std::isfinite(u.collective_thrust_n) && u.body_rate_sp_frd_radps.allFinite() &&
         std::isfinite(u.body_rate_sp_frd_radps.squaredNorm());
}

bool valid_state(const TerminalNominalState & x)
{
  const auto & q = x.orientation_body_frd_to_ned;
  return x.position_com_ned_m.allFinite() && x.velocity_com_ned_mps.allFinite() &&
         std::isfinite(x.position_com_ned_m.squaredNorm()) &&
         std::isfinite(x.velocity_com_ned_mps.squaredNorm()) && q.coeffs().allFinite() &&
         std::isfinite(q.norm()) && std::abs(q.norm() - 1.0) <= 1.0e-8;
}

bool valid_parameters(const TerminalNominalParameters & p)
{
  if (p.evidence != "SYNTHETIC_DEVELOPMENT" || !std::isnormal(p.mass_kg) ||
    !std::isnormal(p.gravity_mps2) || p.mass_kg <= 0.0 || p.gravity_mps2 <= 0.0 ||
    !std::isfinite(1.0 / p.mass_kg) || !std::isfinite(p.mass_kg * p.gravity_mps2) ||
    !p.inertia_com_body_kgm2.allFinite() || !std::isfinite(p.inertia_com_body_kgm2.squaredNorm()) ||
    !std::isfinite(p.inertia_com_body_kgm2.determinant()) ||
    (p.inertia_com_body_kgm2 - p.inertia_com_body_kgm2.transpose()).cwiseAbs().maxCoeff() > 1.0e-12 ||
    !p.r_bg_body_m.allFinite() || !p.r_bc_body_m.allFinite() || !p.r_dc_deck_m.allFinite() ||
    !std::isfinite(p.r_bg_body_m.squaredNorm()) || !std::isfinite(p.r_bc_body_m.squaredNorm()) ||
    !std::isfinite(p.r_dc_deck_m.squaredNorm()) || std::abs(p.r_dc_deck_m.z()) > 1.0e-12 ||
    !std::isfinite(p.deck_half_length_x_m) || !std::isfinite(p.deck_half_width_y_m) ||
    p.deck_half_length_x_m <= 0.0 || p.deck_half_width_y_m <= 0.0 ||
    !std::isfinite(p.deck_half_length_x_m * p.deck_half_length_x_m) ||
    !std::isfinite(p.deck_half_width_y_m * p.deck_half_width_y_m) ||
    !std::isfinite(p.restitution) || p.restitution < 0.0 || p.restitution > 1.0 ||
    !std::isfinite(p.smooth_positive_epsilon_mps) || p.smooth_positive_epsilon_mps <= 0.0 ||
    !std::isfinite(p.smooth_positive_epsilon_mps * p.smooth_positive_epsilon_mps))
  {
    return false;
  }
  Eigen::LLT<Eigen::Matrix3d> llt(p.inertia_com_body_kgm2);
  if (llt.info() != Eigen::Success ||
    !p.inertia_com_body_kgm2.inverse().allFinite() ||
    !std::isfinite(p.inertia_com_body_kgm2.inverse().squaredNorm())) {return false;}
  std::array<Eigen::Vector3d, 3> directions;
  for (std::size_t i = 0; i < 4; ++i) {
    const auto & point = p.support_points_body_m[i];
    if (!point.allFinite() || !std::isfinite(point.squaredNorm()) ||
      std::abs(point.z() - p.r_bc_body_m.z()) > 1.0e-12) {return false;}
    for (std::size_t j = 0; j < i; ++j) {
      const Eigen::Vector3d delta = point - p.support_points_body_m[j];
      const double length = delta.stableNorm();
      if (!delta.allFinite() || !std::isfinite(length) || length <= 1.0e-12) {return false;}
      if (j == 0) {directions[i - 1] = delta / length;}
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (directions[i].cross(directions[j]).norm() > 1.0e-12) {return true;}
    }
  }
  return false;
}

bool inputs_valid(
  const TerminalNominalState & x, const TerminalNominalControl & u,
  const TerminalNominalParameters & p, double dt, std::string * reason)
{
  if (!valid_parameters(p)) {return fail(reason, "invalid synthetic parameters or geometry");}
  if (!valid_state(x)) {return fail(reason, "invalid COM state or nonunit quaternion");}
  if (!valid_control(u)) {return fail(reason, "invalid ideal-rate control");}
  if (!std::isfinite(dt) || dt <= 0.0) {return fail(reason, "invalid positive integration interval");}
  return true;
}

template<typename Scalar>
Eigen::Matrix<Scalar, 3, 3> rotation(Scalar w, Scalar x, Scalar y, Scalar z)
{
  const Scalar norm = std::sqrt(w * w + x * x + y * y + z * z);
  w /= norm; x /= norm; y /= norm; z /= norm;
  Eigen::Matrix<Scalar, 3, 3> r;
  r << 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y);
  return r;
}

Eigen::Matrix3d body_rotation(const TerminalNominalState & x)
{
  const auto & q = x.orientation_body_frd_to_ned;
  return rotation(q.w(), q.x(), q.y(), q.z());
}

StateVector pack(const TerminalNominalState & x)
{
  StateVector v;
  const auto & q = x.orientation_body_frd_to_ned;
  v << x.position_com_ned_m, x.velocity_com_ned_mps, q.w(), q.x(), q.y(), q.z();
  return v;
}

bool unpack(const StateVector & v, TerminalNominalState * x)
{
  if (!v.allFinite()) {return false;}
  const double qnorm = v.tail<4>().norm();
  if (!std::isfinite(qnorm) || qnorm < 1.0e-12) {return false;}
  x->position_com_ned_m = v.head<3>();
  x->velocity_com_ned_mps = v.segment<3>(3);
  x->orientation_body_frd_to_ned = Eigen::Quaterniond{
    v(6) / qnorm, v(7) / qnorm, v(8) / qnorm, v(9) / qnorm};
  return valid_state(*x);
}

bool rhs(
  const StateVector & x, const TerminalNominalControl & u,
  const TerminalNominalParameters & p, StateVector * result)
{
  if (!x.allFinite() || !std::isfinite(x.tail<4>().norm()) || x.tail<4>().norm() < 1.0e-12) {
    return false;
  }
  const double w = x(6), a = x(7), b = x(8), c = x(9);
  const double wx = u.body_rate_sp_frd_radps.x();
  const double wy = u.body_rate_sp_frd_radps.y();
  const double wz = u.body_rate_sp_frd_radps.z();
  result->head<3>() = x.segment<3>(3);
  result->segment<3>(3) = Eigen::Vector3d{0.0, 0.0, p.gravity_mps2} -
    (u.collective_thrust_n / p.mass_kg) * rotation(w, a, b, c).col(2);
  // q导数使用原中间值，只有力方向使用单位q，保持声明的连续系统。
  result->tail<4>() << -0.5 * (a * wx + b * wy + c * wz),
    0.5 * (w * wx + b * wz - c * wy), 0.5 * (w * wy + c * wx - a * wz),
    0.5 * (w * wz + a * wy - b * wx);
  return result->allFinite();
}

bool uses_translation(TerminalSyntheticDeckMotion m)
{
  return m == TerminalSyntheticDeckMotion::kConstantTranslation || m == TerminalSyntheticDeckMotion::kCombined;
}
bool uses_heave(TerminalSyntheticDeckMotion m)
{
  return m == TerminalSyntheticDeckMotion::kHeave || m == TerminalSyntheticDeckMotion::kCombined;
}
bool uses_attitude(TerminalSyntheticDeckMotion m)
{
  return m == TerminalSyntheticDeckMotion::kRollPitch || m == TerminalSyntheticDeckMotion::kCombined;
}

bool deck_at(
  const TerminalSyntheticDeckParameters & m, double t, TerminalDeckNode * deck,
  Eigen::Matrix3d * rd, std::string * reason)
{
  const auto id = static_cast<int>(m.motion);
  const std::array<double, 9> scalars{m.heave_amplitude_m, m.heave_angular_frequency_radps,
    m.heave_phase_rad, m.roll_amplitude_rad, m.roll_angular_frequency_radps, m.roll_phase_rad,
    m.pitch_amplitude_rad, m.pitch_angular_frequency_radps, m.pitch_phase_rad};
  if (id < 0 || id > static_cast<int>(TerminalSyntheticDeckMotion::kCombined) ||
    !m.origin_ned_m.allFinite() || !m.translation_velocity_ned_mps.allFinite() ||
    !std::isfinite(t) || t < 0.0 ||
    !std::all_of(scalars.begin(), scalars.end(), [](double x) {return std::isfinite(x);}))
  {
    return fail(reason, "invalid known-synthetic deck motion/time");
  }
  deck->position_ned_m = m.origin_ned_m;
  deck->velocity_ned_mps.setZero();
  if (uses_translation(m.motion)) {
    deck->position_ned_m += t * m.translation_velocity_ned_mps;
    deck->velocity_ned_mps = m.translation_velocity_ned_mps;
  }
  if (uses_heave(m.motion)) {
    const double phase = m.heave_angular_frequency_radps * t + m.heave_phase_rad;
    deck->position_ned_m.z() += m.heave_amplitude_m * std::sin(phase);
    deck->velocity_ned_mps.z() += m.heave_amplitude_m * m.heave_angular_frequency_radps * std::cos(phase);
  }
  double phi = 0.0, theta = 0.0, phi_dot = 0.0, theta_dot = 0.0;
  if (uses_attitude(m.motion)) {
    const double a = m.roll_angular_frequency_radps * t + m.roll_phase_rad;
    const double b = m.pitch_angular_frequency_radps * t + m.pitch_phase_rad;
    phi = m.roll_amplitude_rad * std::sin(a);
    theta = m.pitch_amplitude_rad * std::sin(b);
    phi_dot = m.roll_amplitude_rad * m.roll_angular_frequency_radps * std::cos(a);
    theta_dot = m.pitch_amplitude_rad * m.pitch_angular_frequency_radps * std::cos(b);
  }
  const double cp = std::cos(phi), sp = std::sin(phi), ct = std::cos(theta), st = std::sin(theta);
  // 直接展开diag(1,-1,-1)*Rx(phi)*Ry(theta)，与原四元数生成路径独立。
  *rd << ct, 0.0, st, -sp * st, -cp, sp * ct, cp * st, -sp, -cp * ct;
  deck->orientation_deck_up_to_ned = Eigen::Quaterniond(*rd);
  deck->orientation_deck_up_to_ned.normalize();
  deck->angular_velocity_deck_radps = {phi_dot * ct, theta_dot, phi_dot * st};
  deck->desired_contact_position_deck_m.setZero();
  deck->desired_contact_velocity_deck_mps.setZero();
  if (!rd->allFinite() || !deck->position_ned_m.allFinite() ||
    !deck->velocity_ned_mps.allFinite() || !deck->angular_velocity_deck_radps.allFinite())
  {
    return fail(reason, "deck algebra overflow");
  }
  return true;
}

bool rotation_log(const Eigen::Matrix3d & r, Eigen::Vector3d * out)
{
  const double cosine = std::clamp((r.trace() - 1.0) * 0.5, -1.0, 1.0);
  Eigen::Vector3d v{(r(2, 1) - r(1, 2)) * 0.5,
    (r(0, 2) - r(2, 0)) * 0.5, (r(1, 0) - r(0, 1)) * 0.5};
  const double sine = v.norm();
  const double angle = std::atan2(sine, cosine);
  // 原path域止于120度，pi分支不提供伪造轴；小角度直接用稳定极限。
  if (!r.allFinite() || !std::isfinite(angle) || angle >= kPi - 1.0e-8) {return false;}
  *out = sine < 1.0e-10 ? v : (angle / sine) * v;
  return out->allFinite();
}

}  // namespace

bool TerminalContinuousPlant::step(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalNominalParameters & parameters, double dt_s,
  TerminalNominalState * next_state, std::string * reason)
{
  if (next_state == nullptr) {return fail(reason, "null plant output");}
  if (!inputs_valid(state, control, parameters, dt_s, reason)) {return false;}
  const StateVector x = pack(state);
  StateVector k1, k2, k3, k4;
  if (!rhs(x, control, parameters, &k1) ||
    !rhs(x + dt_s * 0.5 * k1, control, parameters, &k2) ||
    !rhs(x + dt_s * 0.5 * k2, control, parameters, &k3) ||
    !rhs(x + dt_s * k3, control, parameters, &k4))
  {
    return fail(reason, "nonfinite RK4 intermediate");
  }
  TerminalNominalState next;
  if (!unpack(x + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), &next)) {
    return fail(reason, "nonfinite or degenerate RK4 output");
  }
  *next_state = next;
  return true;
}

bool TerminalContinuousPlant::exact_zoh(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalNominalParameters & parameters, double dt_s,
  TerminalNominalState * next_state, std::string * reason)
{
  if (next_state == nullptr) {return fail(reason, "null exact ZOH output");}
  if (!inputs_valid(state, control, parameters, dt_s, reason)) {return false;}
  const long double h = dt_s;
  const LongVector omega = control.body_rate_sp_frd_radps.cast<long double>();
  const long double norm = omega.norm(), angle = norm * h;
  if (!std::isfinite(angle) || angle > 0.13L) {return fail(reason, "ZOH series outside |omega|dt<=0.13");}
  LongMatrix skew;
  skew << 0.0L, -omega.z(), omega.y(), omega.z(), 0.0L, -omega.x(), -omega.y(), omega.x(), 0.0L;
  LongMatrix power = LongMatrix::Identity(), j1 = LongMatrix::Zero(), j2 = LongMatrix::Zero();
  long double c1 = 1.0L, c2 = 0.5L;
  for (int k = 0; k < 20; ++k) {
    j1 += (h * c1) * power;
    j2 += (h * h * c2) * power;
    power = (power * (h * skew)).eval();
    c1 /= static_cast<long double>(k + 2);
    c2 /= static_cast<long double>(k + 3);
  }
  // 首省略项k=20，后续绝对和由exp(angle)支配；这里只界定解析截断，不声称浮点总误差。
  long double exp_tail = std::exp(angle);
  for (int k = 1; k <= 20; ++k) {exp_tail *= angle / static_cast<long double>(k);}
  const long double thrust_mass = static_cast<long double>(control.collective_thrust_n) / parameters.mass_kg;
  const long double velocity_tail = std::abs(thrust_mass) * h * exp_tail / 21.0L;
  const long double position_tail = std::abs(thrust_mass) * h * h * exp_tail / (21.0L * 22.0L);
  if (!std::isfinite(velocity_tail) || !std::isfinite(position_tail) ||
    velocity_tail > kComparisonBudget || position_tail > kComparisonBudget)
  {
    return fail(reason, "ZOH analytic truncation exceeds frozen comparison budget");
  }
  const auto & q = state.orientation_body_frd_to_ned;
  const LongMatrix r0 = rotation<long double>(q.w(), q.x(), q.y(), q.z());
  const LongVector p0 = state.position_com_ned_m.cast<long double>();
  const LongVector v0 = state.velocity_com_ned_mps.cast<long double>();
  const LongVector gravity{0.0L, 0.0L, parameters.gravity_mps2};
  const LongVector axis{0.0L, 0.0L, 1.0L};
  StateVector next;
  next.head<3>() = (p0 + h * v0 + 0.5L * h * h * gravity - thrust_mass * r0 * j2 * axis).cast<double>();
  next.segment<3>(3) = (v0 + h * gravity - thrust_mass * r0 * j1 * axis).cast<double>();
  const long double dw = std::cos(angle * 0.5L);
  const LongVector dv = norm == 0.0L ? LongVector::Zero().eval() :
    ((std::sin(angle * 0.5L) / norm) * omega).eval();
  const long double qw = q.w(), qx = q.x(), qy = q.y(), qz = q.z();
  next.tail<4>() << static_cast<double>(qw * dw - qx * dv.x() - qy * dv.y() - qz * dv.z()),
    static_cast<double>(qw * dv.x() + qx * dw + qy * dv.z() - qz * dv.y()),
    static_cast<double>(qw * dv.y() + qy * dw + qz * dv.x() - qx * dv.z()),
    static_cast<double>(qw * dv.z() + qz * dw + qx * dv.y() - qy * dv.x());
  TerminalNominalState result;
  if (!unpack(next, &result)) {return fail(reason, "nonfinite exact ZOH output");}
  *next_state = result;
  return true;
}

bool TerminalContinuousPlant::evaluate(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalNominalControl & previous_control, const TerminalNominalParameters & parameters,
  const TerminalSyntheticDeckParameters & motion, double relative_time_s,
  TerminalContinuousEvaluation * evaluation, std::string * reason)
{
  if (evaluation == nullptr) {return fail(reason, "null evaluation output");}
  if (!inputs_valid(state, control, parameters, 1.0, reason) || !valid_control(previous_control)) {
    return fail(reason, "invalid evaluation input");
  }
  TerminalContinuousEvaluation out;
  Eigen::Matrix3d rd;
  if (!deck_at(motion, relative_time_s, &out.deck, &rd, reason)) {return false;}
  const Eigen::Matrix3d rb = body_rotation(state), rdn = rd.transpose();
  const Eigen::Vector3d omega = control.body_rate_sp_frd_radps;
  const Eigen::Vector3d omega_d = out.deck.angular_velocity_deck_radps;
  const Eigen::Vector3d arm_c = parameters.r_bc_body_m - parameters.r_bg_body_m;
  const Eigen::Vector3d pc = state.position_com_ned_m + rb * arm_c;
  const Eigen::Vector3d vc = state.velocity_com_ned_mps + rb * omega.cross(arm_c);
  out.position_error_deck_m = rdn * (pc - out.deck.position_ned_m) - parameters.r_dc_deck_m;
  out.velocity_error_deck_mps = rdn * (vc - out.deck.velocity_ned_mps) - omega_d.cross(parameters.r_dc_deck_m);
  out.angular_rate_error_deck_radps = rdn * rb * omega - omega_d;
  Eigen::Matrix3d ideal = Eigen::Matrix3d::Identity(); ideal(1, 1) = -1.0; ideal(2, 2) = -1.0;
  if (!rotation_log(rdn * rb * ideal, &out.attitude_error_rad)) {return fail(reason, "unsupported/nonfinite SO(3) log");}
  std::array<Eigen::Vector3d, 4> rho;
  for (std::size_t i = 0; i < 4; ++i) {
    const Eigen::Vector3d arm = parameters.support_points_body_m[i] - parameters.r_bg_body_m;
    rho[i] = rdn * (state.position_com_ned_m + rb * arm - out.deck.position_ned_m);
    const Eigen::Vector3d vi = state.velocity_com_ned_mps + rb * omega.cross(arm);
    const Eigen::Vector3d relative = rdn * (vi - out.deck.velocity_ned_mps) -
      omega_d.cross(Eigen::Vector3d{rho[i].x(), rho[i].y(), 0.0});
    out.gap_m[i] = rho[i].z(); out.normal_speed_mps[i] = relative.z();
    out.tangential_speed_mps[i] = relative.head<2>().norm();
    const std::array<double, 5> margins{rho[i].z() / 0.2,
      (parameters.deck_half_length_x_m - rho[i].x()) / parameters.deck_half_length_x_m,
      (parameters.deck_half_length_x_m + rho[i].x()) / parameters.deck_half_length_x_m,
      (parameters.deck_half_width_y_m - rho[i].y()) / parameters.deck_half_width_y_m,
      (parameters.deck_half_width_y_m + rho[i].y()) / parameters.deck_half_width_y_m};
    std::copy(margins.begin(), margins.end(), out.path_margins.begin() + 5 * i);
    std::copy(margins.begin(), margins.end(), out.terminal_margins.begin() + 5 * i);
    out.terminal_margins[20 + i] = (0.01 - rho[i].z()) / 0.01;
    out.terminal_margins[24 + 2 * i] = (relative.z() + 0.05) / 0.05;
    out.terminal_margins[25 + 2 * i] = (0.02 - relative.z()) / 0.05;
    out.terminal_margins[32 + i] = 1.0 - relative.head<2>().squaredNorm() / (0.15 * 0.15);
  }
  const std::array<double, 4> u{control.collective_thrust_n, omega.x(), omega.y(), omega.z()};
  const std::array<double, 4> a{previous_control.collective_thrust_n,
    previous_control.body_rate_sp_frd_radps.x(), previous_control.body_rate_sp_frd_radps.y(),
    previous_control.body_rate_sp_frd_radps.z()};
  const std::array<double, 4> lo{0.0, -1.5, -1.5, -1.5}, hi{30.0, 1.5, 1.5, 1.5};
  const std::array<double, 4> scale{30.0, 1.5, 1.5, 1.5}, slew{3.0, 0.15, 0.15, 0.15};
  for (std::size_t i = 0; i < 4; ++i) {
    out.path_margins[20 + 2 * i] = (u[i] - lo[i]) / scale[i];
    out.path_margins[21 + 2 * i] = (hi[i] - u[i]) / scale[i];
    out.path_margins[28 + 2 * i] = 1.0 - (u[i] - a[i]) / slew[i];
    out.path_margins[29 + 2 * i] = 1.0 + (u[i] - a[i]) / slew[i];
  }
  out.path_margins[36] = 1.0 - out.attitude_error_rad.squaredNorm() / std::pow(2.0 * kPi / 3.0, 2);
  out.path_margins[37] = state.orientation_body_frd_to_ned.squaredNorm() - 0.25;
  out.path_margins[38] = 2.25 - state.orientation_body_frd_to_ned.squaredNorm();
  const Eigen::Vector3d center_rho = rdn * (pc - out.deck.position_ned_m);
  const Eigen::Vector3d center_relative = rdn * (vc - out.deck.velocity_ned_mps) -
    omega_d.cross(Eigen::Vector3d{center_rho.x(), center_rho.y(), 0.0});
  out.normal_center_speed_mps = center_relative.z();
  out.tangential_center_speed_mps = center_relative.head<2>().norm();
  const Eigen::Vector3d cross = arm_c.cross(rb.transpose() * rd.col(2));
  const double denominator = 1.0 / parameters.mass_kg +
    cross.dot(parameters.inertia_com_body_kgm2.inverse() * cross);
  if (!std::isfinite(denominator) || denominator <= 0.0) {return fail(reason, "invalid effective mass");}
  const double mass = 1.0 / denominator, vn = center_relative.z();
  const double root = std::hypot(vn, parameters.smooth_positive_epsilon_mps);
  const double smooth = 0.5 * (root - vn), raw = std::max(-vn, 0.0);
  out.smooth_impulse_ns = (1.0 + parameters.restitution) * mass * smooth;
  out.smooth_energy_j = 0.5 * mass * smooth * smooth;
  out.smooth_separating_speed_mps = 0.5 * (root + vn) + parameters.restitution * smooth;
  out.raw_impulse_ns = (1.0 + parameters.restitution) * mass * raw;
  out.raw_energy_j = 0.5 * mass * raw * raw;
  out.raw_separating_speed_mps = std::max(vn, 0.0) + parameters.restitution * raw;
  out.terminal_margins[36] = 1.0 - out.position_error_deck_m.head<2>().squaredNorm() / (0.15 * 0.15);
  out.terminal_margins[37] = 1.0 - out.attitude_error_rad.squaredNorm() / (0.10 * 0.10);
  out.terminal_margins[38] = 1.0 - out.angular_rate_error_deck_radps.squaredNorm() / (0.20 * 0.20);
  out.terminal_margins[39] = 1.0 - out.smooth_impulse_ns / 0.1;
  out.terminal_margins[40] = 1.0 - out.smooth_energy_j / 0.005;
  out.terminal_margins[41] = 1.0 - out.smooth_separating_speed_mps / 0.02;
  const auto finite = [](double value) {return std::isfinite(value);};
  const std::array<double, 8> impact{out.normal_center_speed_mps, out.tangential_center_speed_mps,
    out.smooth_impulse_ns, out.smooth_energy_j, out.smooth_separating_speed_mps,
    out.raw_impulse_ns, out.raw_energy_j, out.raw_separating_speed_mps};
  if (!out.position_error_deck_m.allFinite() || !out.velocity_error_deck_mps.allFinite() ||
    !out.angular_rate_error_deck_radps.allFinite() ||
    !std::all_of(out.path_margins.begin(), out.path_margins.end(), finite) ||
    !std::all_of(out.terminal_margins.begin(), out.terminal_margins.end(), finite) ||
    !std::all_of(impact.begin(), impact.end(), finite)) {return fail(reason, "evaluation algebra overflow");}
  *evaluation = out;
  return true;
}

bool TerminalContinuousPlant::interval_lower_bounds(
  const TerminalNominalState & left, const TerminalNominalState & right,
  const TerminalNominalControl & control, const TerminalNominalParameters & parameters,
  const TerminalSyntheticDeckParameters & motion, double t_left_s, double dt_s,
  std::array<double, 20> * lower_bounds, std::string * reason)
{
  if (lower_bounds == nullptr) {return fail(reason, "null interval output");}
  if (!inputs_valid(left, control, parameters, dt_s, reason) || !valid_state(right) ||
    control.collective_thrust_n < 0.0) {return fail(reason, "invalid ZOH interval state/control");}
  TerminalDeckNode dl, dr; Eigen::Matrix3d rdl, rdr;
  if (!deck_at(motion, t_left_s, &dl, &rdl, reason) ||
    !deck_at(motion, t_left_s + dt_s, &dr, &rdr, reason)) {return false;}
  double vd = uses_translation(motion.motion) ? motion.translation_velocity_ned_mps.norm() : 0.0;
  const double ah = uses_heave(motion.motion) ? std::abs(motion.heave_amplitude_m) : 0.0;
  const double wh = std::abs(motion.heave_angular_frequency_radps);
  vd += ah * wh; const double ad = ah * wh * wh;
  const double ar = uses_attitude(motion.motion) ? std::abs(motion.roll_amplitude_rad) : 0.0;
  const double ap = uses_attitude(motion.motion) ? std::abs(motion.pitch_amplitude_rad) : 0.0;
  const double wr = std::abs(motion.roll_angular_frequency_radps), wp = std::abs(motion.pitch_angular_frequency_radps);
  const double od = std::hypot(ar * wr, ap * wp);
  const double alphad = std::hypot(std::hypot(ar * wr * wr, ap * wp * wp), ar * wr * ap * wp);
  const double ob = control.body_rate_sp_frd_radps.norm();
  const double ag = parameters.gravity_mps2 + control.collective_thrust_n / parameters.mass_kg;
  std::array<double, 20> bounds;
  for (std::size_t i = 0; i < 4; ++i) {
    const Eigen::Vector3d arm = parameters.support_points_body_m[i] - parameters.r_bg_body_m;
    const Eigen::Vector3d rl = left.position_com_ned_m + body_rotation(left) * arm - dl.position_ned_m;
    const Eigen::Vector3d rho_l = rdl.transpose() * rl;
    const Eigen::Vector3d rho_r = rdr.transpose() *
      (right.position_com_ned_m + body_rotation(right) * arm - dr.position_ned_m);
    const double vr = left.velocity_com_ned_mps.norm() + ag * dt_s + vd + ob * arm.norm();
    const double rr = rl.norm() + vr * dt_s;
    const double m = (alphad + od * od) * rr + 2.0 * od * vr + ag + ob * ob * arm.norm() + ad;
    const double budget = m * dt_s * dt_s / 8.0 + kComparisonBudget;
    const double l = parameters.deck_half_length_x_m, w = parameters.deck_half_width_y_m;
    const std::array<double, 5> bl{rho_l.z(), l - rho_l.x(), l + rho_l.x(), w - rho_l.y(), w + rho_l.y()};
    const std::array<double, 5> br{rho_r.z(), l - rho_r.x(), l + rho_r.x(), w - rho_r.y(), w + rho_r.y()};
    for (std::size_t j = 0; j < 5; ++j) {bounds[5 * i + j] = std::min(bl[j], br[j]) - budget;}
  }
  if (!std::all_of(bounds.begin(), bounds.end(), [](double x) {return std::isfinite(x);})) {
    return fail(reason, "nonfinite interval numerical bound");
  }
  *lower_bounds = bounds;
  return true;
}

}  // namespace aruco_precision_landing_cpp
