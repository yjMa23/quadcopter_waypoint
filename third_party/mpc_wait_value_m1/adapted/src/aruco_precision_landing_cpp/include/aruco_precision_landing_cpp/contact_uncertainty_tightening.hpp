// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_UNCERTAINTY_TIGHTENING_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_UNCERTAINTY_TIGHTENING_HPP_

#include <limits>
#include "aruco_precision_landing_cpp/terminal_nominal_model.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 刚体误差球：NED位置/速度m、m/s，SO(3)测地角rad，本体系角速度rad/s。 */
struct ContactRigidBodyErrorBounds
{
  double position_m{0.0};
  double velocity_mps{0.0};
  double orientation_rad{0.0};
  double angular_velocity_radps{0.0};
};

/** @brief 整个时间误差区间的确定性运动上界；调用方提供区间证据，本类不估计/校准。 */
struct ContactMotionEnvelope
{
  double speed_mps{0.0};
  double acceleration_mps2{0.0};
  double angular_speed_radps{0.0};
  double angular_acceleration_radps2{0.0};
};

/**
 * @brief 同时刻COM/控制/deck与误差集合；位置/速度NED、姿态body/deck→NED。
 *
 * body角速度误差在FRD，deck角速度误差按各自deck-up坐标数值定义。
 * Actual and commanded angular rates have independent error radii；其余控制误差为推力N/rate范数rad/s。
 * mean四元数单位范数误差不超过64*double epsilon；m/I/几何固定且仅SYNTHETIC_DEVELOPMENT；不隐式证明来源、age、epoch或trusted horizon。
 */
struct ContactUncertaintyInput
{
  TerminalNominalState state{};
  TerminalNominalControl control{};
  TerminalNominalControl previous_control{};
  TerminalDeckNode deck{};
  TerminalNominalParameters parameters{};
  ContactRigidBodyErrorBounds uav{};
  ContactRigidBodyErrorBounds deck_error{};
  double thrust_error_n{0.0};
  double rate_command_error_radps{0.0};  // Distinct from the measured angular-state error ball.
  double previous_thrust_error_n{0.0};
  double previous_rate_error_radps{0.0};
  double time_error_s{0.0};
  ContactMotionEnvelope uav_motion{};
  ContactMotionEnvelope deck_motion{};
};

/** @brief 点集合下界；valid只表示计算有效，失败NaN不可消费，feasible要求超过文档数值预算，未分辨点拒绝且不授权COMMIT。 */
struct ContactUncertaintyResult
{
  bool valid{false};
  bool feasible{false};
  bool numerically_resolved{false};
  std::string failure_reason;
  Eigen::Matrix<double, 39, 1> path_lower{
    Eigen::Matrix<double, 39, 1>::Constant(std::numeric_limits<double>::quiet_NaN())};
  Eigen::Matrix<double, 42, 1> terminal_lower{
    Eigen::Matrix<double, 42, 1>::Constant(std::numeric_limits<double>::quiet_NaN())};
  Eigen::Vector2d position_error_bounds_m{
    Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN())};
  Eigen::Vector2d velocity_error_bounds_mps{
    Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN())};
  double attitude_error_upper_rad{std::numeric_limits<double>::quiet_NaN()};
  double angular_error_upper_radps{std::numeric_limits<double>::quiet_NaN()};
  double effective_mass_upper_kg{std::numeric_limits<double>::quiet_NaN()};
  double normal_velocity_lower_mps{std::numeric_limits<double>::quiet_NaN()};
  double normal_velocity_upper_mps{std::numeric_limits<double>::quiet_NaN()};
};

/** @brief 无ROS/solver/GT的数据无关集合代数，完整收紧原path39和terminal42。 */
class ContactUncertaintyTightening
{
public:
  /**
   * @brief 用旋转弦长/杆臂/材料速度/有效质量界计算逐项保守下界。
   * @param input 文档CONTACT_UNCERTAINTY_TIGHTENING定义的同帧同时刻mean/误差/时间界。
   * @return 非法、非有限、溢出或不一致运动界返回valid=false/NaN；负margin为合法违规。
   * @note 只检验单点集合，不证明连续路径、概率、执行可达性或真实触地，无控制副作用。
   */
  static ContactUncertaintyResult evaluate(const ContactUncertaintyInput & input);
};

}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_UNCERTAINTY_TIGHTENING_HPP_
