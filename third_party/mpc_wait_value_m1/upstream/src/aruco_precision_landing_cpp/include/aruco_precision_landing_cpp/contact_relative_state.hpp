// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_RELATIVE_STATE_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_RELATIVE_STATE_HPP_

#include <array>
#include <string>
#include <Eigen/Geometry>

namespace aruco_precision_landing_cpp
{

/** @brief 接触相对状态输入/计算失败分类；失败 payload 不可消费。 */
enum class ContactRelativeStateFailure
{
  kNone, kInvalidSource, kNonFiniteInput, kInvalidQuaternion, kInvalidGeometry,
  kFutureTimestamp, kTimeMismatch, kStaleInput, kTimeRegression, kNonFiniteOutput
};

/**
 * @brief UAV body-origin 刚体状态，位置 m、速度 m/s、角速度 rad/s、时间 s。
 * position/linear velocity 使用 NED；quaternion 把 FRD 转至 NED；omega 在 FRD。
 * 原点是 B，不自动等于质心 G。调用者负责同一时钟域和来源资格。
 */
struct ContactUavStateInput
{
  Eigen::Vector3d position_ned_m{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation_body_frd_to_ned{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d linear_velocity_origin_ned_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_velocity_body_frd_radps{Eigen::Vector3d::Zero()};
  double pose_sample_time_s{0.0};
  double twist_sample_time_s{0.0};
  bool pose_valid{false};
  bool twist_valid{false};
};

/** @brief 甲板 pose/twist；线量与 omega 均在 NED，quaternion 为 deck-up→NED。 */
struct ContactDeckStateInput
{
  Eigen::Vector3d position_ned_m{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation_deck_up_to_ned{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d linear_velocity_origin_ned_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_velocity_ned_radps{Eigen::Vector3d::Zero()};
  double pose_sample_time_s{0.0};
  double twist_sample_time_s{0.0};
  bool pose_valid{false};
  bool twist_valid{false};
};

/**
 * @brief 米制平面矩形几何。B 系四足互异、非共线、与 UAV reference 等高。
 * deck reference 在 D.z=0；默认几何无效。reference/foot 越界不代表计算无效。
 */
struct ContactRelativeGeometry
{
  Eigen::Vector3d uav_contact_reference_body_frd_m{Eigen::Vector3d::Zero()};
  std::array<Eigen::Vector3d, 4> support_points_body_frd_m{{
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()}};
  Eigen::Vector3d deck_target_contact_reference_deck_m{Eigen::Vector3d::Zero()};
  double deck_half_length_x_m{0.0};
  double deck_half_width_y_m{0.0};
};

/** @brief 同时域 future/stale/skew 门；跨调用回退只能由调用者显式上报。 */
struct ContactRelativeTimingInput
{
  double evaluation_time_s{0.0};
  double maximum_input_age_s{0.0};
  double maximum_time_skew_s{0.0};
  bool caller_detected_time_regression{false};
};

/** @brief ROS-free 核心的完整输入，不隐式订阅或提供默认有效来源。 */
struct ContactRelativeStateInput
{
  ContactUavStateInput uav{};
  ContactDeckStateInput deck{};
  ContactRelativeGeometry geometry{};
  ContactRelativeTimingInput timing{};
};

/**
 * @brief 单足输出：D 中位置/切向速度；gap 向上为正；normal speed 分离为正。
 * deck 速度取平面投影处材料速度场，不加入投影坐标移动速度。
 */
struct ContactSupportPointOutput
{
  double signed_gap_m{0.0};
  Eigen::Vector3d position_deck_m{Eigen::Vector3d::Zero()};
  double normal_relative_velocity_mps{0.0};
  Eigen::Vector3d tangential_relative_velocity_deck_mps{Eigen::Vector3d::Zero()};
  bool footprint_contained{false};
};

/** @brief 12D error 与 transport derivative；ev 是相对惯性速度，不是 ep 坐标导数。 */
struct ContactRelativeStateOutput
{
  Eigen::Vector3d position_error_deck_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d inertial_relative_velocity_deck_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d position_error_derivative_deck_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d attitude_error_rad{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_rate_error_deck_radps{Eigen::Vector3d::Zero()};
  std::array<ContactSupportPointOutput, 4> support_points{};
};

/** @brief valid 只表示计算有效；负 gap/footprint=false 仍是有效但违规的几何。 */
struct ContactRelativeStateResult
{
  bool valid{false};
  ContactRelativeStateFailure failure{ContactRelativeStateFailure::kNone};
  std::string failure_reason;
  ContactRelativeStateOutput output{};
};

/** @brief 无 ROS/Gazebo/GT/publisher 的接触状态纯数学核心。 */
class ContactRelativeState
{
public:
  /** @brief 使用冻结 X500 四支持点及 Marine 1.2 m 半边长；不赋予真实机型资格。 */
  static ContactRelativeGeometry x500_marine_default_geometry();

  /**
   * @brief 计算 contact reference、四足和 rotating-frame transport。
   * 理想 FRD/deck-up 相对旋转 diag(1,-1,-1)。有限非退化 quaternion 可归一化；
   * 该宽松旧合同不替代新模型/ownership 的单位范数入口门。失败 output 不可消费。
   * @param input 调用者已对齐的 frame/单位/时刻与来源标志。
   * @return 输入合法且全部输出有限时 valid=true；不是接触安全判定。
   */
  static ContactRelativeStateResult compute(const ContactRelativeStateInput & input);

  /**
   * @brief SO(3) 主值 log。要求 max_abs(R^T R-I)、abs(det(R)-1) 均≤1e-10。
   * 非法/非有限矩阵返回 NaN；近/精确 pi 可 round-trip，但 pi 处轴号非唯一，
   * 不是全域可微声明。主值角在 [0,pi]。
   */
  static Eigen::Vector3d rotation_log(const Eigen::Matrix3d & rotation);
};

}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_RELATIVE_STATE_HPP_
