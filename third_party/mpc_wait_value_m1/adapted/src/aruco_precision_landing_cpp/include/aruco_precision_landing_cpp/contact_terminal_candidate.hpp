// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_TERMINAL_CANDIDATE_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_TERMINAL_CANDIDATE_HPP_
#include <cmath>
#include "aruco_precision_landing_cpp/contact_candidate_rollout.hpp"
#include "aruco_precision_landing_cpp/terminal_nmpc_solver.hpp"

namespace aruco_precision_landing_cpp
{
/** @brief 必要可达球数值下界；not_excluded不证明存在可行控制。 */
struct ContactReachabilityResult
{
  bool valid{false};
  bool not_excluded{false};
  double distance_lower_m{NAN};
  double radius_upper_m{NAN};
  double separation_lower_m{NAN};
  std::string reason;
};
/** @brief 原四足速度/位置约束的竖直RK4松弛；未排除不表示存在可行控制。 */
struct ContactVerticalReachabilityResult
{
  bool valid{false};
  bool applicable{false};
  bool not_excluded{true};
  double required_position_lower_m{NAN};
  double terminal_velocity_upper_mps{NAN};
  double reachable_position_upper_m{NAN};
  double separation_lower_m{NAN};
  double velocity_separation_lower_mps{NAN};
  std::string reason;
};
/** @brief 同请求输入；显式合成dense source，无外部candidate/result或未来actual state。 */
struct ContactTerminalCandidateInput
{
  bool reserve_constraint_margins{false};  // 显式proposed策略；默认保持冻结名义候选构造。
  bool extrapolate_reservation_increments{false};  // 仅显式预留：为已观察扣量增长再预留同一增量。
  TerminalSolveRequest request;
  ContactPredictionPacket packet;
  ContactPredictionUse initial;
  std::vector<ContactRolloutPoint> points;
  double thrust_error_n{0.0};
  double rate_error_radps{0.0};
  double terminal_interval_begin_s{0.0};
  bool use_delayed_validated_history{false};  // 仅offset1显式预留：原相邻验证history移位，默认cold不变。
  bool use_fixed_step_validated_refinement{false};  // 仅预留同请求已验证primal收紧；nominal/默认MERIT不变。
  bool use_fixed_step_nominal{false};  // 显式离线nominal全步；原初值/history及所有门保持，默认MERIT。
  bool use_cold_gap_reservation{false};  // 仅offline offset0非认证预留；相邻lower按当前参考重表达，原cold预留已启用的脚留未来正余量。
  bool require_terminal_thrust_release{false};  // 显式observed候选构造：末段推力不高于模型重量，不授接触资格。
};
/** @brief 所有witness归属必须与当前反馈完全相同；不是控制权或PX4采用证明。 */
struct ContactTerminalContext
{
  ContactPredictionUse initial;
  double terminal_time_s{0.0};
  double thrust_error_n{0.0}, rate_error_radps{0.0};
  std::uint64_t request_sequence{0};
};
/** @brief 实例私有的完整同请求witness，只能由实际solve及完整coverage构造。 */
struct ContactTerminalWitness
{
  ContactPredictionUse initial;
  TerminalSolveRequest request;
  ContactPredictionPacket packet;
  TerminalSolveResult solve;
  ContactCandidateRolloutResult rollout;
  std::uint64_t generation{0};
  double terminal_time_s{0.0};
  ContactPredictionPurpose purpose{ContactPredictionPurpose::kOfflineKnownSynthetic};
  bool statistical_prediction_set_used{false};
};
enum class ContactTerminalStatus
{
  kInvalidInput, kPredictionRejected, kUnreachable, kSolverRejected, kCoverageRejected, kBound
};
/** @brief 无候选/命令payload的验收结果；完整wall time按原1s离线门。 */
struct ContactTerminalEvaluation
{
  ContactTerminalStatus status{ContactTerminalStatus::kInvalidInput};
  std::string reason;
  ContactReachabilityResult reachability;
  double elapsed_s{0.0};
  ContactVerticalReachabilityResult vertical_reachability;
};
/** @brief 单线程offline实例，独占solver/history/预测缓存和不可外部晋升的witness。 */
class ContactTerminalCandidate
{
public:
  /**
   * @brief 建立明确offline epoch/purpose；新仿真域须显式绑定已验证derived proof。
   * @param offline_validator 仅bounded离线用途的真实当次receipt验证；旧调用保持空。
   * @throws std::invalid_argument epoch/purpose/proof非法；backend缺失抛异常，无控制副作用。
   */
  explicit ContactTerminalCandidate(std::uint64_t epoch,
    ContactPredictionPurpose purpose = ContactPredictionPurpose::kOfflineKnownSynthetic,
    std::string expected_derived_proof_sha256 = {},
    ContactOfflinePredictionValidator offline_validator = {});
  /**
   * @brief 以冻结thrust/capture条件计算必要可达球；单位m/s/N，非充分可行条件。
   * @param initial 当前COM/初始p/v球与physical；terminal为原guard准备的deck/time集合。
   * @param duration_s T-t0，正且有限；公式和数值域见CONTACT_TERMINAL_CANDIDATE。
   * @return 非法/overflow无可用数值；正分离下界才排除，任何返回不授权COMMIT。
   */
  static ContactReachabilityResult screen(
    const ContactUncertaintyInput & initial, const ContactUncertaintyInput & terminal,
    double duration_s);
  /**
   * @brief 以原四足终端速度界和固定步RK4线性松弛计算COM竖直必要条件。
   * @param initial 原COM/初始p/v/姿态球、actual previous及推力/率误差与物理参数，单位m、m/s、rad、N。
   * @param terminal 原guard准备的deck pose/twist及误差球；不读取未来actual state。
   * @param active_steps 原N∈[1,20]，每步.05s；时间球非零或姿态域外只返回未排除。
   * @param terminal_thrust_upper_n 原末段名义推力上限N，defaults to the 089 command upper bound；非法上限拒绝。
   * @return 正位置/速度分离才排除；非法/overflow无数值，不产生候选、命令或状态副作用。
   * @note 原末速度LP、自由/逐步界及跨步slew对偶取min；推导见CONTACT_SLEW_COUPLED_CAPTURE。
   */
  static ContactVerticalReachabilityResult screen_vertical(
    const ContactUncertaintyInput & initial, const ContactUncertaintyInput & terminal,
    int active_steps,double terminal_thrust_upper_n=TerminalNominalModel::kThrustMaxN);
  /**
   * @brief 深复制并绑定输入，实际solve同request，构造原controls的完整rollout。
   * @return Bound才保存私有witness；其余清witness及solver history，绝不发命令/推进plant。
   * @note diagnostics始终无candidate；无外部result注入，旧solver/coverage门保持。
   */
  /** @brief 求解并绑定经完整覆盖验证的候选。
   * @param input 同请求状态、预测及覆盖验证输入。
   * @param deadline 上游整链单调时钟截止时刻，所有求解共用；超期清除历史与私有候选。
   * @return 绑定或拒绝状态，拒绝时保留可用的求解诊断。
   */
  ContactTerminalEvaluation evaluate(
    const ContactTerminalCandidateInput & input, TerminalSolveDeadline deadline = std::nullopt);
  /**
   * @brief 按当前state/previous/误差球/物理界/time及完整身份获取只读witness；不执行控制。
   * @return 不匹配返回nullptr并清witness/history；指针仅有效到下次evaluate/view失败/reset。
   * @note 物理now必须仍等于请求时刻，任何推进都要新请求；不证明在线延迟或唯一控制权。
   */
  const ContactTerminalWitness * view(const ContactTerminalContext & context);
  /** @brief 显式reset缓存、history和witness，相同epoch也递增generation；非法epoch抛异常。 */
  void reset(std::uint64_t epoch);
  /** @brief 当前软件generation，不证明进程/publisher唯一性。 */
  std::uint64_t generation() const {return guard_.generation();}
  /** @brief 当次原raw/attempt诊断；永远没有candidate，前端拒绝时为空。 */
  const std::optional<TerminalSolveResult> & diagnostics() const {return diagnostics_;}
private:
  void clear();
  ContactPredictionPurpose purpose_;
  std::string expected_derived_proof_sha256_;
  ContactPredictionGuard guard_;
  TerminalNmpcSolver solver_;
  std::optional<ContactTerminalWitness> witness_;
  std::optional<ContactPredictionPacket> source_;
  std::uint64_t highest_request_sequence_{0};
  std::optional<TerminalSolveResult> diagnostics_;
  bool terminal_thrust_release_{false};
};
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_TERMINAL_CANDIDATE_HPP_
