// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_PREDICTION_GUARD_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_PREDICTION_GUARD_HPP_

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include "aruco_precision_landing_cpp/contact_uncertainty_tightening.hpp"
#include "aruco_precision_landing_cpp/deck_motion_estimator.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 调用方已对齐的时钟域；枚举不证明真实ROS/PX4时钟映射资格。 */
enum class ContactPredictionClock {kUnknown, kSynthetic, kRos};
/** @brief 预测位置帧；其他线/角量始终为甲板自身NED惯性量。 */
enum class ContactPredictionFrame {kUnknown, kLocalNed, kFrozenUavBodyOriginNed};
/** @brief 已有证据的覆盖语义；marginal origin不是联合trajectory/contact资格。 */
enum class ContactPredictionScope
{kNotCalibrated, kKnownSyntheticDeterministic, kEmpiricalMarginalOrigin, kSimulationJointContinuous, kOfflineBoundedContinuous};
/** @brief 明确区分离线开发和runtime；目前全部runtime joint/execution资格为空。 */
enum class ContactPredictionPurpose
{kOfflineKnownSynthetic, kRuntime, kOfflineSimulationJoint, kOfflineObservedNominal, kOfflineObservedBounded};
/** @brief 显式仿真消费用途；bounded由独立动态凭证验证，nominal仅用于原统计名义对照。 */
constexpr bool contact_prediction_uses_simulation_source(ContactPredictionPurpose purpose)
{
  return purpose == ContactPredictionPurpose::kOfflineSimulationJoint ||
         purpose == ContactPredictionPurpose::kOfflineObservedNominal ||
         purpose == ContactPredictionPurpose::kOfflineObservedBounded;
}
/** @brief 仿真统计集合的声明域；exact image-time odometry不代表真实状态资格。 */
enum class ContactPredictionDomain {kUnknown, kCanonicalSimulationExactOdometry};
/** @brief 输入/缓存/信任/时间拒绝分类；Accepted仍不授权COMMIT。 */
enum class ContactPredictionStatus
{
  kAccepted, kNoPrediction, kInvalidInput, kClockFault, kSequenceRegression,
  kStale, kTailOrOod, kNotCalibrated, kScopeNotQualified, kUntrustedHorizon,
  kCoverageMissing, kAnchorMismatch, kPredictionChanged
};

/** @brief 四个required渠道的scope/H，H相对prediction origin，单位s。 */
struct ContactPredictionChannel
{
  ContactPredictionScope scope{ContactPredictionScope::kNotCalibrated};
  double trusted_horizon_s{0.0};
};

/** @brief 冻结t0时刻UAV body-origin B的位置snapshot及误差m；不是COM。 */
struct ContactPredictionOrigin
{
  Eigen::Vector3d position_body_origin_ned_m{Eigen::Vector3d::Zero()};
  double position_error_m{0.0};
  double sample_time_s{0.0};
  std::uint64_t epoch{0};
  ContactPredictionClock clock{ContactPredictionClock::kUnknown};
  bool valid{false};
};

/** @brief NED原始误差球；orientation为SO(3)测地rad，angular_velocity是NED范数rad/s。 */
struct ContactPredictionErrorBounds
{
  double position_ned_m{0.0};
  double velocity_ned_mps{0.0};
  double orientation_rad{0.0};
  double angular_velocity_ned_radps{0.0};
};

/** @brief 同tau的mean/集合；mask的四位分别对应位置、速度、full SO3和角速度。 */
struct ContactPredictionPoint
{
  DeckMotionPredictionPoint mean{};
  ContactPredictionErrorBounds error{};
  std::uint8_t required_channels{0};
};

/**
 * @brief 独立预测packet，不依赖SyntheticDeckTrajectory或GT订阅。
 * @note obs/origin/publish/receive同epoch时钟，artifact hash仅traceability不是资格证书。
 * point.trusted不参与本模块；必须显式给四渠道scope/H以及whole-interval运动界。
 */
struct ContactPredictionPacket
{
  ContactPredictionClock clock{ContactPredictionClock::kUnknown};
  ContactPredictionFrame position_frame{ContactPredictionFrame::kUnknown};
  std::uint64_t epoch{0};
  std::uint64_t sequence{0};
  double observation_time_s{0.0};
  double origin_time_s{0.0};
  double publish_time_s{0.0};
  double receive_time_s{0.0};
  double maximum_observation_age_s{0.0};
  double maximum_transport_age_s{0.0};
  ContactPredictionOrigin frozen_origin{};
  std::array<ContactPredictionChannel, 4> channels{};
  std::vector<ContactPredictionPoint> points;
  ContactMotionEnvelope deck_motion{};
  std::string artifact_id;
  std::string artifact_sha256;
  ContactPredictionDomain simulation_domain{ContactPredictionDomain::kUnknown};
  std::string simulation_qualification_sha256;
  std::string simulation_derived_proof_sha256;
  bool prediction_valid{false};
  bool tail_or_ood{false};
};

/**
 * @brief 可信离线loader提供的当次完整来源凭证验证器，不能由packet布尔值替代。
 * @param packet 待消费的immutable候选；reason可返回具体身份/集合证明失配。
 * @return 仅已独立验证的当前receipt与全部packet字段一致为true；异常也清缓存拒绝。
 * @note 仅kOfflineObservedBounded可传入；不授runtime或真实控制采用资格。
 */
using ContactOfflinePredictionValidator =
  std::function<bool(const ContactPredictionPacket &, std::string * reason)>;

/** @brief 单次区间请求；execution仅使用UAV/控制/physics/运动界，其deck字段由packet替换。 */
struct ContactPredictionUse
{
  ContactPredictionClock clock{ContactPredictionClock::kUnknown};
  std::uint64_t epoch{0};
  std::uint64_t expected_generation{0};
  std::uint64_t source_sequence{0};
  std::size_t point_index{0};
  double now_s{0.0};
  double execution_anchor_time_s{0.0};
  double interval_begin_s{0.0};
  double interval_end_s{0.0};
  double relative_clock_error_s{0.0};
  double contact_time_error_s{0.0};
  ContactUncertaintyInput execution{};
};

/** @brief 失败无contact_input/NaN margins；Accepted仅为离线合法输入，不证明窗口/COMMIT。 */
struct ContactPredictionUseResult
{
  ContactPredictionStatus status{ContactPredictionStatus::kNoPrediction};
  std::string reason;
  std::optional<ContactUncertaintyInput> contact_input;
  ContactUncertaintyResult margins{};
  std::uint64_t epoch{0};
  std::uint64_t generation{0};
  std::uint64_t source_sequence{0};
  std::size_t point_index{0};
  bool runtime_qualified{false};
  ContactPredictionPurpose purpose{ContactPredictionPurpose::kOfflineKnownSynthetic};
  bool statistical_prediction_set_used{false};
};

/** @brief 单线程ROS-free预测缓存与fail-closed时间/资格guard；不发布控制、不推进plant。 */
class ContactPredictionGuard
{
public:
  static constexpr std::size_t kMaximumPoints = 256;
  static constexpr const char * kSimulationJointArtifactSha256 =
    "1410b2ac52f2d8411c4e3e3b37f59b8730277c00fabb8df5d5d204df06cdd868";
  static constexpr const char * kSimulationJointQualificationSha256 =
    "d7b2edd197cc5a4ed1015583522cbd1ea31ff57af4a0e53032d34fe0142308ad";
  static constexpr const char * kSimulationJointDerivedProofSha256 =
    "bdc45f9d80fe44b5e58535c9caeeaf497b9c97cd941c02d4c63b1ce511cde67b";
  static constexpr const char * kControllerDevelopmentDerivedProofSha256 =
    "c70fab895cc89c5a50222d88d0a47b0d54df5ff480223b1c91211ef1d16c9af5";
  static constexpr const char * kSingerJointArtifactSha256 =
    "6d150f79decf5bc7aa5b6e5d08134e9429e8640e74617a0f649aea1c552b1ccc";
  static constexpr const char * kSingerJointQualificationSha256 =
    "dd5d1b925e1988af94008a8c9b3f277b72ef6c7cde8507baad1594604edaf727";
  static constexpr const char * kSingerJointDerivedProofSha256 =
    "43728c1bad555fc19af2c1d0407d73a408a1f5d461aea5613eb6add78ca87a84";
  static constexpr const char * kSelectedProcessNoiseArtifactSha256 =
    "da020f2b387ec39bfebaac7d4099ac5bc864f79dc43ca6589e073ecd375dc67a";
  static constexpr const char * kSelectedProcessNoiseQualificationSha256 =
    "11089ed90cde24be67bb3b75fd5d2f22f562fdd40564997e2a68503a675b1239";
  static constexpr const char * kSelectedProcessNoiseDerivedProofSha256 =
    "81bcc962eb0899d21a6a2f3b01d585a596e9006194493c80e2f4dfa54e8ef11e";
  /** @brief 仅接纳固定仿真proof；哈希身份不替代loader的源认证。 */
  static bool registered_simulation_derived_proof(const std::string & sha)
  {return sha == kSimulationJointDerivedProofSha256 || sha == kControllerDevelopmentDerivedProofSha256 ||
    sha == kSingerJointDerivedProofSha256 || sha == kSelectedProcessNoiseDerivedProofSha256;}
  static constexpr double kSimulationJointMinimumPositionRadiusM = 0.05199825531284588;
  /**
   * @brief 创建明确epoch/domain/purpose；新仿真域只登记已独立验证的唯一derived proof。
   * @param expected_derived_proof_sha256 统计loader显式传入的proof身份；其他域必须为空。
   * @param offline_validator bounded用途必须提供的真实动态凭证核验；其他用途必须为空。
   * @throws std::invalid_argument epoch/clock/purpose/proof非法；不读取文件或产生控制副作用。
   */
  ContactPredictionGuard(
    std::uint64_t epoch, ContactPredictionClock clock, ContactPredictionPurpose purpose,
    std::string expected_derived_proof_sha256 = {},
    ContactOfflinePredictionValidator offline_validator = {});
  /**
   * @brief 逐字段核对同源nominal节点；新仿真域用与prepare相同的NED→deck方向。
   * @return 仅数值身份相同为true，旧known域保持forward-exact；不证明scope或COMMIT资格。
   */
  static bool mean_matches_deck_node(
    const ContactPredictionPoint & point, const TerminalDeckNode & node,
    ContactPredictionPurpose purpose);
  /**
   * @brief 校验并深复制完整packet；所有失败清可消费缓存，绝不返回上一帧payload。
   * @param now_s 同域当前s，必须非回退；未来/异常clock latch到reset。
   * @param reason 可选失败原因；成功清空。
   * @return Accepted表示全部offline资格/帧/时间/points合法，未检查控制可达性。
   */
  ContactPredictionStatus ingest(
    const ContactPredictionPacket & packet, double now_s, std::string * reason = nullptr);
  /**
   * @brief 绑定generation/sequence/index，转换NED→deck球，覆盖完整时间区间并实际调用core。
   * @return 非法/stale/超H或clock故障无payload；Accepted仍可能有负/未分辨margin。
   * @note interval内须single-held-control，whole motion envelope由调用方提供，不推断真实资格。
   */
  ContactPredictionUseResult prepare(const ContactPredictionUse & use);
  /**
   * @brief 显式清缓存/序号/clock latch并递增generation。
   * @throws std::invalid_argument epoch/domain非法；std::overflow_error generation耗尽。
   * 异常前保持原状态；相同epoch reset也不能复用旧generation请求，无控制副作用。
   */
  void reset(std::uint64_t epoch, ContactPredictionClock clock);
  /** @brief 当前软件generation；不证明进程唯一性或真实控制权。 */
  std::uint64_t generation() const {return generation_;}

private:
  ContactPredictionStatus reject(
    ContactPredictionStatus status, const std::string & reason, std::string * output_reason,
    bool clock_fault = false);
  std::uint64_t epoch_{0};
  std::uint64_t generation_{0};
  std::uint64_t highest_seen_sequence_{0};
  ContactPredictionClock clock_{ContactPredictionClock::kUnknown};
  ContactPredictionPurpose purpose_;
  std::string expected_derived_proof_sha256_;
  ContactOfflinePredictionValidator offline_validator_;
  double last_now_s_{0.0};
  bool clock_fault_{false};
  std::optional<ContactPredictionPacket> packet_;
};
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_PREDICTION_GUARD_HPP_
