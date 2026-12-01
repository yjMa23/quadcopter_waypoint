// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#ifndef ARUCO_PRECISION_LANDING_CPP__TERMINAL_NOMINAL_MODEL_HPP_
#define ARUCO_PRECISION_LANDING_CPP__TERMINAL_NOMINAL_MODEL_HPP_

#include <array>
#include <string>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "aruco_precision_landing_cpp/contact_relative_state.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief Terminal nominal model 输入/计算失败分类；失败结果不可作为控制或安全证据。 */
enum class TerminalNominalFailure
{
  kNone,
  kInvalidParameters,
  kInvalidState,
  kInvalidControl,
  kInvalidDeckNode,
  kInvalidQuaternion,
  kContactFailure,
  kNonFiniteOutput
};

/** @brief 冻结的 13D COM 物理状态，NED 位置/速度与 Hamilton body-FRD→NED 四元数。 */
struct TerminalNominalState
{
  Eigen::Vector3d position_com_ned_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity_com_ned_mps{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation_body_frd_to_ned{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d body_rate_frd_radps{Eigen::Vector3d::Zero()};
};

/** @brief 冻结的 4D 控制：物理总推力 N 与 body-FRD 角速度指令 rad/s。 */
struct TerminalNominalControl
{
  double collective_thrust_n{0.0};
  Eigen::Vector3d body_rate_sp_frd_radps{Eigen::Vector3d::Zero()};
};

/** @brief EXACT_SYNTHETIC_NODES 单节点；deck 角速度在 D=deck-up 中表达。 */
struct TerminalDeckNode
{
  Eigen::Vector3d position_ned_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity_ned_mps{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation_deck_up_to_ned{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d angular_velocity_deck_radps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d desired_contact_position_deck_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d desired_contact_velocity_deck_mps{Eigen::Vector3d::Zero()};
};

/**
 * @brief SYNTHETIC_DEVELOPMENT 模型/几何参数。
 *
 * 这些数值仅用于 ROS-free 名义数学开发，不代表真实 X500/PX4 组合机型已完成质量、
 * 惯量、推力映射、rate-loop 或接触参数辨识。
 */
struct TerminalNominalParameters
{
  std::string evidence;
  double mass_kg{0.0};
  double gravity_mps2{0.0};
  Eigen::Matrix3d inertia_com_body_kgm2{Eigen::Matrix3d::Zero()};
  Eigen::Vector3d r_bg_body_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d r_bc_body_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d r_dc_deck_m{Eigen::Vector3d::Zero()};
  std::array<Eigen::Vector3d, 1> support_points_body_m{{Eigen::Vector3d::Zero()}};
  double deck_half_length_x_m{0.0};
  double deck_half_width_y_m{0.0};
  double restitution{0.0};
  double smooth_positive_epsilon_mps{0.0};
};

/** @brief 13D 连续动力学导数；quaternion derivative 与 state 一样按 wxyz 语义。 */
struct TerminalNominalDerivative
{
  Eigen::Vector3d position_dot_ned_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity_dot_ned_mps2{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond quaternion_dot{0.0, 0.0, 0.0, 0.0};
  Eigen::Vector3d body_rate_dot_frd_radps2{Eigen::Vector3d::Zero()};
};

/** @brief 单等效接触点 impact/capture surrogate，同时保留原始 signed 量。 */
struct TerminalImpactOutput
{
  double signed_normal_velocity_mps{0.0};
  double tangential_velocity_squared_m2ps2{0.0};
  double effective_mass_kg{0.0};
  double smooth_approach_speed_mps{0.0};
  double smooth_normal_impulse_ns{0.0};
  double smooth_incident_energy_j{0.0};
  double smooth_separating_speed_mps{0.0};
  double raw_approach_speed_mps{0.0};
  double raw_normal_impulse_ns{0.0};
  double raw_incident_energy_j{0.0};
  double raw_separating_speed_mps{0.0};
};

/**
 * @brief ROS-free Terminal NMPC 名义模型与确定性代价/约束参考实现。
 *
 * 只实现 docs/reference/TERMINAL_NMPC_PROBLEM_FORMULATION.md 冻结的 A 路线数学：
 * 13D COM 状态、4D thrust/body-rate、sampled wrench integration、G↔B、contact output、
 * 单点 impact surrogate、stage/terminal residual 及 hard-margin 计算。
 * 不发布 ROS/PX4 命令，不实现 landing solver/controller。
 */
class TerminalNominalModel
{
public:
  // Source-defined 089 SIM authority. The 0.1 fraction is a planner slew limit per 50 ms.
  static constexpr double kThrustMaxN = 1.9 * .028200002387166023 * 9.81;

  static constexpr double kNominalDtS = 0.05;
  static constexpr int kNominalHorizonSteps = 20;
  static constexpr double kNominalHorizonS = 1.0;

  /** @brief 返回文档冻结的 synthetic development 参数；evidence 固定为 SYNTHETIC_DEVELOPMENT。 */
  static TerminalNominalParameters synthetic_development_parameters();

  /** @brief 参数有限性、evidence、SPD 惯量、几何和数值适定性检查。 */
  static bool validate_parameters(
    const TerminalNominalParameters & parameters, std::string * reason = nullptr);

  /** @brief 外部状态入口检查；要求四元数单位范数误差不超过 1e-8。 */
  static bool validate_state(const TerminalNominalState & state, std::string * reason = nullptr);

  /** @brief 控制有限性检查；数值 hard bounds 由 path_margins 单独表达。 */
  static bool validate_control(
    const TerminalNominalControl & control, std::string * reason = nullptr);

  /** @brief EXACT_SYNTHETIC_NODES 节点有限性/单位四元数检查。 */
  static bool validate_deck_node(
    const TerminalDeckNode & deck, std::string * reason = nullptr);

  /**
   * @brief 连续动力学 p_dot=v, v_dot=g e_z + R[0,0,-T]/m,
   * q_dot=0.5*q⊗[0,omega_sp]。
   * @return true 表示输入/输出有限且入口合同有效。
   */
  static bool continuous_dynamics(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalNominalParameters & parameters, TerminalNominalDerivative * derivative,
    std::string * reason = nullptr);

  /**
   * @brief Advance a held command at 10 ms wrench sampling with normalized midpoint quaternions.
   * @param dt_s 正且有限；OCP 正式离散固定使用 0.05 s，其他步长只用于收敛测试。
   */
  static bool rk4_step(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalNominalParameters & parameters, double dt_s,
    TerminalNominalState * next_state, std::string * reason = nullptr);

  /**
   * @brief 将 COM 状态显式转换到 ContactRelativeState 的 body-origin 输入并计算 39D 几何。
   * 使用 p_B=p_G-R r_BG，v_B=v_G-R(omega×r_BG)，不会省略杆臂速度项。
   */
  static ContactRelativeStateResult contact_output(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
    double sample_time_s = 1.0);

  /**
   * @brief 计算单等效接触点 impact/capture surrogate。
   * normal speed 正=分离、负=接近；分离状态 raw/smooth 冲量均不产生吸引项。
   */
  static bool impact_output(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
    TerminalImpactOutput * impact, std::string * reason = nullptr);

  /** @brief 冻结 20D stage residual；contact twist 使用当前 u_k，slew 使用 u_k-a_k。 */
  static bool stage_residual(
    const TerminalNominalState & state, const TerminalNominalControl & previous_control,
    const TerminalNominalControl & control, const TerminalDeckNode & deck,
    const TerminalNominalParameters & parameters, Eigen::Matrix<double, 20, 1> * residual,
    std::string * reason = nullptr);

  /** @brief 冻结 15D terminal residual；只使用 a_N=u_(N-1)，不存在 u_N。 */
  static bool terminal_residual(
    const TerminalNominalState & state, const TerminalNominalControl & terminal_control,
    const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
    Eigen::Matrix<double, 15, 1> * residual, std::string * reason = nullptr);

  /** @brief 冻结 39D path margins，全部 >=0 才满足名义 hard constraint。 */
  static bool path_margins(
    const TerminalNominalState & state, const TerminalNominalControl & previous_control,
    const TerminalNominalControl & control, const TerminalDeckNode & deck,
    const TerminalNominalParameters & parameters, Eigen::Matrix<double, 39, 1> * margins,
    std::string * reason = nullptr);

  /** @brief 冻结 42D terminal margins；impact/单代理 signed 量均按问题定义计算。 */
  static bool terminal_margins(
    const TerminalNominalState & state, const TerminalNominalControl & terminal_control,
    const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
    Eigen::Matrix<double, 42, 1> * margins, std::string * reason = nullptr);

  /** @brief 按固定布局把状态写成 13D [p,v,q(wxyz),omega_FRD]。 */
  static Eigen::Matrix<double, 13, 1> pack_state(const TerminalNominalState & state);

  /** @brief 按固定布局把控制写成 4D [T,omega_xyz]。 */
  static Eigen::Matrix<double, 4, 1> pack_control(const TerminalNominalControl & control);

  /** @brief 按固定 19D 节点布局打包 synthetic deck/reference。 */
  static Eigen::Matrix<double, 19, 1> pack_deck_node(const TerminalDeckNode & deck);

  /** @brief 按固定 33D physical parameter 布局打包；用于 C/C++ symbolic 一致性测试。 */
  static Eigen::Matrix<double, 33, 1> pack_parameters(const TerminalNominalParameters & parameters);

  /** @brief 将 ContactRelativeState 输出按文档固定顺序扁平化为 39D。 */
  static Eigen::Matrix<double, 21, 1> pack_contact_output(
    const ContactRelativeStateOutput & contact);

  /** @brief 将 7D smooth impact vector 按 [vn,vt2,m_eff,s,J,E,v_sep] 顺序打包。 */
  static Eigen::Matrix<double, 7, 1> pack_impact_output(const TerminalImpactOutput & impact);
};

}  // namespace aruco_precision_landing_cpp

#endif  // ARUCO_PRECISION_LANDING_CPP__TERMINAL_NOMINAL_MODEL_HPP_
