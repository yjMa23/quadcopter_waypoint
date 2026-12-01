// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
// Selectively ported from 97fcc33f3c5ae32a223e8fa8ccd3e3756f1624ae.
#include "aruco_precision_landing_cpp/contact_relative_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include "aruco_precision_landing_cpp/deck_plane_geometry.hpp"

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr double kMinimumQuaternionNorm = 1.0e-9;
constexpr double kSmallRotationRad = 1.0e-10;
constexpr double kMarineDeckHalfExtentM = 1.2;

bool vector_finite(const Eigen::Vector3d & vector) {return vector.allFinite();}

bool quaternion_finite(const Eigen::Quaterniond & q)
{
  return std::isfinite(q.w()) && std::isfinite(q.x()) &&
         std::isfinite(q.y()) && std::isfinite(q.z());
}

bool valid_quaternion(const Eigen::Quaterniond & q)
{
  return quaternion_finite(q) && std::isfinite(q.norm()) &&
         q.norm() >= kMinimumQuaternionNorm;
}

ContactRelativeStateResult failure(ContactRelativeStateFailure code, const std::string & reason)
{
  ContactRelativeStateResult result;
  result.failure = code;
  result.failure_reason = reason;
  return result;
}

bool geometry_finite(const ContactRelativeGeometry & geometry)
{
  if (!vector_finite(geometry.uav_contact_reference_body_frd_m) ||
    !vector_finite(geometry.deck_target_contact_reference_deck_m) ||
    !std::isfinite(geometry.deck_half_length_x_m) ||
    !std::isfinite(geometry.deck_half_width_y_m))
  {
    return false;
  }
  for (const auto & point : geometry.support_points_body_frd_m) {
    if (!vector_finite(point)) {return false;}
  }
  return true;
}

bool geometry_supported(const ContactRelativeGeometry & geometry)
{
  constexpr double kPlaneToleranceM = 1.0e-12;
  if (!geometry_finite(geometry) || geometry.deck_half_length_x_m <= 0.0 ||
    geometry.deck_half_width_y_m <= 0.0 ||
    std::abs(geometry.deck_target_contact_reference_deck_m.z()) > kPlaneToleranceM)
  {
    return false;
  }
  const auto & points = geometry.support_points_body_frd_m;
  std::array<Eigen::Vector3d, 3> directions;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (std::abs(points[i].z() - geometry.uav_contact_reference_body_frd_m.z()) >
      kPlaneToleranceM)
    {
      return false;
    }
    for (std::size_t j = 0; j < i; ++j) {
      const Eigen::Vector3d delta = points[i] - points[j];
      const double length = delta.stableNorm();
      if (!delta.allFinite() || !std::isfinite(length) || length <= kPlaneToleranceM) {
        return false;
      }
      if (j == 0) {directions[i - 1] = delta / length;}
    }
  }
  // Unit directions avoid squaring physical lengths during the rank check.
  for (std::size_t i = 0; i < directions.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (directions[i].cross(directions[j]).norm() > 1.0e-12) {return true;}
    }
  }
  return false;
}

bool output_finite(const ContactRelativeStateOutput & output)
{
  if (!output.position_error_deck_m.allFinite() ||
    !output.inertial_relative_velocity_deck_mps.allFinite() ||
    !output.position_error_derivative_deck_mps.allFinite() ||
    !output.attitude_error_rad.allFinite() || !output.angular_rate_error_deck_radps.allFinite())
  {
    return false;
  }
  for (const auto & support : output.support_points) {
    if (!support.position_deck_m.allFinite() || !std::isfinite(support.signed_gap_m) ||
      !std::isfinite(support.normal_relative_velocity_mps) ||
      !support.tangential_relative_velocity_deck_mps.allFinite())
    {
      return false;
    }
  }
  return true;
}

bool timing_finite(const ContactRelativeStateInput & input)
{
  return std::isfinite(input.uav.pose_sample_time_s) &&
         std::isfinite(input.uav.twist_sample_time_s) &&
         std::isfinite(input.deck.pose_sample_time_s) &&
         std::isfinite(input.deck.twist_sample_time_s) &&
         std::isfinite(input.timing.evaluation_time_s) &&
         std::isfinite(input.timing.maximum_input_age_s) &&
         std::isfinite(input.timing.maximum_time_skew_s);
}
}  // namespace

ContactRelativeGeometry ContactRelativeState::x500_marine_default_geometry()
{
  ContactRelativeGeometry geometry;
  geometry.support_points_body_frd_m =
    DeckPlaneGeometry::x500_default_contact_points_body_frd_m();
  geometry.uav_contact_reference_body_frd_m = Eigen::Vector3d::Zero();
  for (const auto & support : geometry.support_points_body_frd_m) {
    geometry.uav_contact_reference_body_frd_m += support;
  }
  geometry.uav_contact_reference_body_frd_m /=
    static_cast<double>(geometry.support_points_body_frd_m.size());
  geometry.deck_target_contact_reference_deck_m = Eigen::Vector3d::Zero();
  geometry.deck_half_length_x_m = kMarineDeckHalfExtentM;
  geometry.deck_half_width_y_m = kMarineDeckHalfExtentM;
  return geometry;
}

Eigen::Vector3d ContactRelativeState::rotation_log(const Eigen::Matrix3d & rotation)
{
  if (!rotation.allFinite()) {
    return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  }
  const Eigen::Matrix3d orthogonality_error =
    rotation.transpose() * rotation - Eigen::Matrix3d::Identity();
  const double determinant = rotation.determinant();
  if (!orthogonality_error.allFinite() || !std::isfinite(determinant) ||
    orthogonality_error.cwiseAbs().maxCoeff() > 1.0e-10 || std::abs(determinant - 1.0) > 1.0e-10)
  {
    return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  }
  Eigen::Quaterniond quaternion(rotation);
  quaternion.normalize();
  if (quaternion.w() < 0.0) {quaternion.coeffs() *= -1.0;}
  const double vector_norm = quaternion.vec().norm();
  if (vector_norm < kSmallRotationRad) {return 2.0 * quaternion.vec();}
  const double angle = 2.0 * std::atan2(vector_norm, quaternion.w());
  return angle * quaternion.vec() / vector_norm;
}

ContactRelativeStateResult ContactRelativeState::compute(const ContactRelativeStateInput & input)
{
  if (!input.uav.pose_valid || !input.uav.twist_valid ||
    !input.deck.pose_valid || !input.deck.twist_valid)
  {
    return failure(ContactRelativeStateFailure::kInvalidSource,
      "caller marked at least one pose/twist source invalid");
  }
  if (!vector_finite(input.uav.position_ned_m) ||
    !vector_finite(input.uav.linear_velocity_origin_ned_mps) ||
    !vector_finite(input.uav.angular_velocity_body_frd_radps) ||
    !vector_finite(input.deck.position_ned_m) ||
    !vector_finite(input.deck.linear_velocity_origin_ned_mps) ||
    !vector_finite(input.deck.angular_velocity_ned_radps) || !timing_finite(input))
  {
    return failure(ContactRelativeStateFailure::kNonFiniteInput, "non-finite state or timing input");
  }
  if (!valid_quaternion(input.uav.orientation_body_frd_to_ned) ||
    !valid_quaternion(input.deck.orientation_deck_up_to_ned))
  {
    return failure(ContactRelativeStateFailure::kInvalidQuaternion, "invalid pose quaternion");
  }
  if (!geometry_supported(input.geometry)) {
    return failure(ContactRelativeStateFailure::kInvalidGeometry,
      "geometry requires positive finite deck extents, planar references and four distinct noncollinear equal-height supports");
  }
  if (input.timing.maximum_input_age_s < 0.0 || input.timing.maximum_time_skew_s < 0.0) {
    return failure(ContactRelativeStateFailure::kNonFiniteInput, "negative timing tolerance");
  }
  if (input.timing.caller_detected_time_regression) {
    return failure(ContactRelativeStateFailure::kTimeRegression,
      "caller reported sample-time regression; pure core keeps no history");
  }
  const std::array<double, 4> sample_times{
    input.uav.pose_sample_time_s, input.uav.twist_sample_time_s,
    input.deck.pose_sample_time_s, input.deck.twist_sample_time_s};
  const auto [minimum_time, maximum_time] =
    std::minmax_element(sample_times.begin(), sample_times.end());
  if (*maximum_time - *minimum_time > input.timing.maximum_time_skew_s) {
    return failure(ContactRelativeStateFailure::kTimeMismatch, "pose/twist sample-time skew exceeds contract");
  }
  for (double sample_time_s : sample_times) {
    if (sample_time_s > input.timing.evaluation_time_s) {
      return failure(ContactRelativeStateFailure::kFutureTimestamp, "sample timestamp is newer than evaluation time");
    }
    if (input.timing.evaluation_time_s - sample_time_s > input.timing.maximum_input_age_s) {
      return failure(ContactRelativeStateFailure::kStaleInput, "sample age exceeds contract");
    }
  }
  const Eigen::Quaterniond q_n_b = input.uav.orientation_body_frd_to_ned.normalized();
  const Eigen::Quaterniond q_n_d = input.deck.orientation_deck_up_to_ned.normalized();
  const Eigen::Matrix3d r_n_b = q_n_b.toRotationMatrix();
  const Eigen::Matrix3d r_n_d = q_n_d.toRotationMatrix();
  const Eigen::Matrix3d r_d_n = r_n_d.transpose();
  const Eigen::Vector3d omega_b_n = r_n_b * input.uav.angular_velocity_body_frd_radps;
  const Eigen::Vector3d omega_d_n = input.deck.angular_velocity_ned_radps;
  const Eigen::Vector3d omega_d_d = r_d_n * omega_d_n;
  const Eigen::Vector3d uav_contact_arm_n = r_n_b * input.geometry.uav_contact_reference_body_frd_m;
  const Eigen::Vector3d deck_contact_arm_n = r_n_d * input.geometry.deck_target_contact_reference_deck_m;
  const Eigen::Vector3d uav_contact_position_n = input.uav.position_ned_m + uav_contact_arm_n;
  const Eigen::Vector3d deck_contact_position_n = input.deck.position_ned_m + deck_contact_arm_n;
  const Eigen::Vector3d uav_contact_velocity_n =
    input.uav.linear_velocity_origin_ned_mps + omega_b_n.cross(uav_contact_arm_n);
  const Eigen::Vector3d deck_contact_velocity_n =
    input.deck.linear_velocity_origin_ned_mps + omega_d_n.cross(deck_contact_arm_n);

  ContactRelativeStateResult result;
  result.output.position_error_deck_m = r_d_n * (uav_contact_position_n - deck_contact_position_n);
  result.output.inertial_relative_velocity_deck_mps = r_d_n * (uav_contact_velocity_n - deck_contact_velocity_n);
  result.output.position_error_derivative_deck_mps =
    result.output.inertial_relative_velocity_deck_mps -
    omega_d_d.cross(result.output.position_error_deck_m);
  Eigen::Matrix3d ideal_r_d_b = Eigen::Matrix3d::Identity();
  ideal_r_d_b(1, 1) = -1.0;
  ideal_r_d_b(2, 2) = -1.0;
  const Eigen::Matrix3d r_d_b = r_d_n * r_n_b;
  result.output.attitude_error_rad = rotation_log(r_d_b * ideal_r_d_b.transpose());
  result.output.angular_rate_error_deck_radps = r_d_n * (omega_b_n - omega_d_n);
  for (std::size_t index = 0; index < result.output.support_points.size(); ++index) {
    const Eigen::Vector3d support_arm_n = r_n_b * input.geometry.support_points_body_frd_m[index];
    const Eigen::Vector3d support_position_n = input.uav.position_ned_m + support_arm_n;
    const Eigen::Vector3d rho_d = r_d_n * (support_position_n - input.deck.position_ned_m);
    const Eigen::Vector3d projected_deck_arm_d{rho_d.x(), rho_d.y(), 0.0};
    const Eigen::Vector3d projected_deck_arm_n = r_n_d * projected_deck_arm_d;
    const Eigen::Vector3d support_velocity_n =
      input.uav.linear_velocity_origin_ned_mps + omega_b_n.cross(support_arm_n);
    const Eigen::Vector3d deck_material_velocity_n =
      input.deck.linear_velocity_origin_ned_mps + omega_d_n.cross(projected_deck_arm_n);
    const Eigen::Vector3d relative_velocity_d = r_d_n * (support_velocity_n - deck_material_velocity_n);
    auto & output = result.output.support_points[index];
    output.signed_gap_m = rho_d.z();
    output.position_deck_m = rho_d;
    output.normal_relative_velocity_mps = relative_velocity_d.z();
    output.tangential_relative_velocity_deck_mps = {relative_velocity_d.x(), relative_velocity_d.y(), 0.0};
    output.footprint_contained = std::abs(rho_d.x()) <= input.geometry.deck_half_length_x_m &&
      std::abs(rho_d.y()) <= input.geometry.deck_half_width_y_m;
  }
  if (!output_finite(result.output)) {
    return failure(ContactRelativeStateFailure::kNonFiniteOutput,
      "computed contact state/support kinematics is non-finite (overflow or invalid rotation)");
  }
  result.valid = true;
  return result;
}
}  // namespace aruco_precision_landing_cpp
