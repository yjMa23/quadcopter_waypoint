// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#ifndef TERMINAL_NMPC_OFFLINE__TERMINAL_CONTINUOUS_PLANT_HPP_
#define TERMINAL_NMPC_OFFLINE__TERMINAL_CONTINUOUS_PLANT_HPP_

#include <array>
#include <string>

#include "aruco_precision_landing_cpp/terminal_synthetic_deck_trajectory.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 离线实际状态的独立几何、冲击代理和原39/42维约束评价，不代表真实接触。 */
struct TerminalContinuousEvaluation
{
  TerminalDeckNode deck{};
  std::array<double, 39> path_margins{};
  std::array<double, 42> terminal_margins{};
  std::array<double, 4> gap_m{};
  std::array<double, 4> normal_speed_mps{};
  std::array<double, 4> tangential_speed_mps{};
  Eigen::Vector3d position_error_deck_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity_error_deck_mps{Eigen::Vector3d::Zero()};
  Eigen::Vector3d attitude_error_rad{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_rate_error_deck_radps{Eigen::Vector3d::Zero()};
  double normal_center_speed_mps{0.0};
  double tangential_center_speed_mps{0.0};
  double smooth_impulse_ns{0.0};
  double smooth_energy_j{0.0};
  double smooth_separating_speed_mps{0.0};
  double raw_impulse_ns{0.0};
  double raw_energy_j{0.0};
  double raw_separating_speed_mps{0.0};
};

/**
 * @brief 私有offline ideal-rate连续plant与独立评价器，只有DTO/Eigen与原模型共享。
 * @details 不调用原动力学、RK4、contact、margin或SO(3)函数；不发布控制，不保存history。
 * 输入Hamilton wxyz表示FRD到NED；Ground Truth仅用于显式synthetic离线plant/评价。
 */
class TerminalContinuousPlant
{
public:
  /**
   * @brief 以零阶保持推力/角速度完成独立classical RK4小步，完整步后归一化四元数。
   * @param state COM NED位置/速度及单位FRD到NED四元数。
   * @param control 物理推力N、ideal body-rate rad/s；不实施控制裁剪。
   * @param parameters 冻结synthetic物理/几何参数。
   * @param dt_s 正有限积分步长；主plant使用0.005，独立重放使用0.0025 s。
   * @param next_state 成功时写下一状态，失败时保持原值；nullptr失败。
   * @param reason 可选失败原因输出。
   * @return 输入、完整小步和输出有效时true；无控制发布或history副作用，不跨接口抛异常。
   */
  static bool step(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalNominalParameters & parameters, double dt_s,
    TerminalNominalState * next_state, std::string * reason = nullptr);

  /**
   * @brief long-double 20项J1/J2与右乘角速度指数构造独立ZOH解析参考。
   * @details 要求|omega|dt<=0.13；显式计算级数截断余项，1e-10浮点对照预算不是形式化误差界。
   * @param state 与step相同的COM NED状态和FRD到NED单位四元数。
   * @param control 零阶保持物理推力和ideal body-rate。
   * @param parameters 冻结synthetic物理/几何参数。
   * @param dt_s 正有限保持时长。
   * @param next_state 成功时写参考状态，失败不修改。
   * @param reason 可选失败原因。
   * @return 有限且处于声明级数域时true；无积分history或控制副作用。
   */
  static bool exact_zoh(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalNominalParameters & parameters, double dt_s,
    TerminalNominalState * next_state, std::string * reason = nullptr);

  /**
   * @brief 独立解析甲板和接触公式评价实际状态，保留全部原path39/terminal42及raw量。
   * @param state 实际COM状态和FRD到NED单位四元数。
   * @param control 本周期实际执行控制；末态传最后实际控制。
   * @param previous_control 周期前控制记忆；末态传最后实际控制。
   * @param parameters 冻结synthetic物理/几何；末态control及previous均可设最后实际控制。
   * @param motion 已知synthetic运动参数，不允许online GT来源。
   * @param relative_time_s 非负有限epoch-relative评价时刻。
   * @param evaluation 成功写完整评价；失败不修改。
   * @param reason 可选失败原因。
   * @return 有限且几何/SO(3)可计算时true；负margin/raw gap照实返回，不裁剪或代替验收。
   */
  static bool evaluate(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalNominalControl & previous_control, const TerminalNominalParameters & parameters,
    const TerminalSyntheticDeckParameters & motion, double relative_time_s,
    TerminalContinuousEvaluation * evaluation, std::string * reason = nullptr);

  /**
   * @brief 单一零阶保持区间内四足gap/footprint的NUMERICAL_INTERVAL_ENVELOPE低估。
   * @details 每足顺序[gap,L-x,L+x,W-y,W+y]，单位m；减M*dt²/8及冻结1e-10预算。
   * caller须另核对解析端点；本函数不将步长一致性或该预算称严格浮点/概率证书。
   * @param left 同一控制区间起点实际状态。
   * @param right 同一保持控制的终点状态，不能跨rate跳变或伪造端点。
   * @param control 固定保持的ideal-rate控制；推力非负是本二阶界的假设。
   * @param parameters 冻结synthetic物理/几何参数。
   * @param motion 已知synthetic运动参数。
   * @param t_left_s 非负epoch-relative起点。
   * @param dt_s 正有限区间长。
   * @param lower_bounds 成功写20个原始米制低估；负值为UNRESOLVED，不裁剪；失败不修改。
   * @param reason 可选失败原因。
   * @return 有限且界可计算时true；不修改plant/history或实际验收状态。
   */
  static bool interval_lower_bounds(
    const TerminalNominalState & left, const TerminalNominalState & right,
    const TerminalNominalControl & control, const TerminalNominalParameters & parameters,
    const TerminalSyntheticDeckParameters & motion, double t_left_s, double dt_s,
    std::array<double, 20> * lower_bounds, std::string * reason = nullptr);
};

}  // namespace aruco_precision_landing_cpp

#endif  // TERMINAL_NMPC_OFFLINE__TERMINAL_CONTINUOUS_PLANT_HPP_
