// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#ifndef ARUCO_PRECISION_LANDING_CPP__TERMINAL_SYNTHETIC_DECK_TRAJECTORY_HPP_
#define ARUCO_PRECISION_LANDING_CPP__TERMINAL_SYNTHETIC_DECK_TRAJECTORY_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "aruco_precision_landing_cpp/terminal_nominal_model.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 离线 exact-node synthetic deck motion 类型。 */
enum class TerminalSyntheticDeckMotion
{
  kStatic,
  kConstantTranslation,
  kHeave,
  kRollPitch,
  kCombined
};

/** @brief deterministic synthetic trajectory 参数；全部仅用于 SYNTHETIC_DEVELOPMENT。 */
struct TerminalSyntheticDeckParameters
{
  TerminalSyntheticDeckMotion motion{TerminalSyntheticDeckMotion::kStatic};
  Eigen::Vector3d origin_ned_m{Eigen::Vector3d::Zero()};
  Eigen::Vector3d translation_velocity_ned_mps{Eigen::Vector3d::Zero()};
  double heave_amplitude_m{0.0};
  double heave_angular_frequency_radps{0.0};
  double heave_phase_rad{0.0};
  double roll_amplitude_rad{0.0};
  double roll_angular_frequency_radps{0.0};
  double roll_phase_rad{0.0};
  double pitch_amplitude_rad{0.0};
  double pitch_angular_frequency_radps{0.0};
  double pitch_phase_rad{0.0};
};

/**
 * @brief Terminal NMPC N+1个fixed-grid节点；解析known或显式offline derived estimated合同。
 *
 * node_times_s 使用 epoch-relative 时间；epoch_origin/source/evaluation 使用同一正值时钟域。
 * estimated合同的known_synthetic必须false，不提供truth或安全资格；完整来源另须guard。
 * trajectory 不提供插值、hold-last、SLERP、GT 或 simulator phase。
 */
struct SyntheticDeckTrajectory
{
  std::vector<double> node_times_s;
  std::vector<TerminalDeckNode> nodes;
  std::uint64_t epoch{0};
  double epoch_origin_s{0.0};
  double source_time_s{0.0};
  double evaluation_time_s{0.0};
  std::string provenance;
  std::string prediction_contract;
  bool known_synthetic{false};
};

/** @brief ROS-free deterministic synthetic deck trajectory generator/validator。 */
class TerminalSyntheticDeckTrajectory
{
public:
  /** @brief 真实动态凭证验证的显式离线观测节点，资格仍由guard独立核验。 */
  static constexpr const char * kObservedBoundedPredictionContract =
    "OFFLINE_OBSERVED_BOUNDED_ESTIMATED_NODES";
  static constexpr const char * kSimulationJointPredictionContract =
    "OFFLINE_SIMULATION_JOINT_DERIVED_ESTIMATED_NODES:bdc45f9d80fe44b5e58535c9caeeaf497b9c97cd941c02d4c63b1ce511cde67b";
  static constexpr const char * kControllerDevelopmentPredictionContract =
    "OFFLINE_SIMULATION_JOINT_DERIVED_ESTIMATED_NODES:c70fab895cc89c5a50222d88d0a47b0d54df5ff480223b1c91211ef1d16c9af5";
  static constexpr const char * kSingerJointPredictionContract =
    "OFFLINE_SIMULATION_JOINT_DERIVED_ESTIMATED_NODES:43728c1bad555fc19af2c1d0407d73a408a1f5d461aea5613eb6add78ca87a84";
  static constexpr const char * kSelectedProcessNoisePredictionContract =
    "OFFLINE_SIMULATION_JOINT_DERIVED_ESTIMATED_NODES:81bcc962eb0899d21a6a2f3b01d585a596e9006194493c80e2f4dfa54e8ef11e";
  /**
   * @brief 生成 N+1 EXACT_SYNTHETIC_NODES。
   * @param parameters 解析运动参数。
   * @param t0_s epoch-relative 第一个节点时刻。
   * @param epoch 正整数 epoch。
   * @param epoch_origin_s 正时钟原点。
   * @param provenance 非空 synthetic 来源描述。
   * @return 完整 deterministic trajectory；非法参数返回结构仍可由 validate 拒绝。
   */
  static SyntheticDeckTrajectory generate(
    const TerminalSyntheticDeckParameters & parameters,
    double t0_s,
    std::uint64_t epoch,
    double epoch_origin_s,
    const std::string & provenance);

  /**
   * @brief 严格验证known原合同或唯一false-known derived估计合同、时间/来源/四元数和fixed grid。
   * @param expected_epoch 请求期望 epoch；0 本身非法。
   * @note 估计合同要求exact age0；只证明有限节点合法，完整scope另由guard验证。
   */
  static bool validate(
    const SyntheticDeckTrajectory & trajectory,
    std::uint64_t expected_epoch,
    std::string * reason = nullptr);

  /** @brief 返回 level deck 的 deck-up→NED Hamilton 四元数：[0,1,0,0]。 */
  static Eigen::Quaterniond level_deck_orientation();
};

}  // namespace aruco_precision_landing_cpp

#endif  // ARUCO_PRECISION_LANDING_CPP__TERMINAL_SYNTHETIC_DECK_TRAJECTORY_HPP_
