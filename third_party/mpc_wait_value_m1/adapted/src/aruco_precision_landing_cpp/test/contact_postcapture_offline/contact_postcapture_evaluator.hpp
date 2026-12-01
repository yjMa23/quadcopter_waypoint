// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef CONTACT_POSTCAPTURE_OFFLINE__EVALUATOR_HPP_
#define CONTACT_POSTCAPTURE_OFFLINE__EVALUATOR_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "terminal_continuous_plant.hpp"
#include "postcapture_dwell_evidence.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 未辨识的四足synthetic接触/rate参数，只能用于ROS-free代理评价。 */
struct PostcaptureParameters
{
  double stiffness_npm{4000.0};
  double damping_ns_pm{35.0};
  double friction{0.5};
  double tangent_epsilon_mps{0.005};
  double rate_time_constant_s{0.04};
};

/** @brief 实际COM/q/omega状态；contacted仅记录首次物理事件，不把分离抹成ideal-rate。 */
struct PostcaptureState
{
  TerminalNominalState physical{};
  Eigen::Vector3d omega_body_radps{Eigen::Vector3d::Zero()};
  bool contacted{false};
};

/** @brief 外部实际采用cache身份，绝对时间同epoch；没有owner授权或控制发布副作用。 */
struct PostcaptureCacheIdentity
{
  std::uint64_t epoch{0}, source_epoch{0}, adoption_sequence{0};
  std::string source;
  double created_time_s{0.0}, adopted_time_s{0.0}, input_time_s{0.0};
};

/** @brief 四足原始几何/接触力、实际导数、13维功/冲量速率与原39/42参考诊断。 */
struct PostcaptureEvaluation
{
  std::array<Eigen::Vector3d, 4> rho{}, relative_velocity{}, force_ned{};
  Eigen::Vector4d normal_force_n{Eigen::Vector4d::Zero()};
  Eigen::Matrix<double, 13, 1> derivative{Eigen::Matrix<double, 13, 1>::Zero()};
  // [四足normal impulse,external linear NED impulse,external angular NED impulse,Wc,Wd,D]
  Eigen::Matrix<double, 13, 1> integral_rate{Eigen::Matrix<double, 13, 1>::Zero()};
  TerminalContinuousEvaluation original{};
  double energy_j{0.0};
};

/** @brief 原积分器已接受半步端点；quiet空值不是违反点，不输出连续正资格。 */
struct PostcaptureDwellPoint
{
  double time_s{0.0};
  std::optional<bool> quiet;
};

/** @brief 一次实际步的event split/积分记录；失败保持caller状态，trial和原因仍可封存。 */
struct PostcaptureStep
{
  PostcaptureState next{};
  Eigen::Matrix<double, 13, 1> integrals{Eigen::Matrix<double, 13, 1>::Zero()};
  bool first_contact{false};
  double event_time_s{-1.0}, precontact_duration_s{0.0}, exact_error{0.0};
  PostcaptureState event_state{};
  int event_foot{-1};
  std::vector<double> post_dt;
  std::vector<PostcaptureDwellPoint> dwell_points;
  int internal_rejected{0};
  double max_local_ratio{0.0};
  std::string failure;
};

/**
 * @brief 独立实际接触代理evaluator，首触前复用原plant，之后保留实际角动力学。
 * @details 仅数学/评价，不控制、不采用命令、不注入nominal终端、GT endpoint或接触确认。
 */
class ContactPostcaptureEvaluator
{
public:
  /**
   * @brief 原四足/力/姿态/角速度采样quiet判定，供三个实际评价调用者共用。
   * @param contacted 实际首触历史；evaluation为同一actual状态的evaluator结果。
   * @return 原门逐项成立时true，合法违反时false；指标/footprint非法时nullopt。
   * @note 只读、无控制副作用；不把单点quiet当连续驻留或着陆证书。
   */
  static std::optional<bool> sampled_quiet(bool contacted,
    const PostcaptureEvaluation & evaluation,const TerminalNominalParameters & model);
  /**
   * @brief 成功步中实际处于首触后的秒数；首触前时间不参与采样驻留累计。
   * @param step 原成功步，dt_s为相同实际步长(0,.005]秒。
   * @return 合法分段时返回dt_s−precontact_duration_s；失败、越界或矛盾标志返回nullopt。
   * @note 只验证时间分段，无状态/I/O副作用，不证明步内quiet或连续驻留资格。
   */
  static std::optional<double> sampled_contact_duration_s(
    const PostcaptureStep & step,double dt_s);
  /** @brief 检查实际cache来源/epoch/采用时序；非法输入返回false，无副作用。 */
  static bool valid_identity(const PostcaptureCacheIdentity & identity);
  /** @brief 按[p,v,q(wxyz),actual omega]打包实际状态，无状态变换。 */
  static Eigen::Matrix<double, 13, 1> pack(const PostcaptureState & state);
  /**
   * @brief 按冻结接触公式评价原始力/功/导数；postcontact原margin仅诊断。
   * @param state 实际状态，未触时omega必须与已采用rate逐值相同。
   * @param u/old 已采用物理控制及上一采用控制，原box/slew保持。
   * @param model 原33物理参数，contact 新synthetic参数，motion 显式offline甲板。
   * @param time_s epoch-relative时刻；out成功写全部量，失败不修改。
   * @return 有限/合法时true，不抛控制异常，不生成任何控制。
   */
  static bool evaluate(const PostcaptureState & state, const TerminalNominalControl & u,
    const TerminalNominalControl & old, const TerminalNominalParameters & model,
    const PostcaptureParameters & contact, const TerminalSyntheticDeckParameters & motion,
    double time_s, PostcaptureEvaluation * out);
  /**
   * @brief 原ZOH首触前步/区间事件定位及触后RK4；不投影、重置或裁剪实际状态。
   * @param dt_s 正有限且≤.005s，事件左右段同已采用cache。
   * @param result 成功时写next/积分/event；失败只写失败trial，不产生advance。
   * @return 完整实际步可计算时true；UNRESOLVED/甲板外事件等返回false，旧state保持。
   */
  static bool step(const PostcaptureState & state, const TerminalNominalControl & u,
    const TerminalNominalControl & old, const TerminalNominalParameters & model,
    const PostcaptureParameters & contact, const TerminalSyntheticDeckParameters & motion,
    double time_s, double dt_s, PostcaptureStep * result);
};
}  // namespace aruco_precision_landing_cpp
#endif
