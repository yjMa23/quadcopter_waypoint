// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#ifndef ARUCO_PRECISION_LANDING_CPP__TERMINAL_NMPC_SOLVER_HPP_
#define ARUCO_PRECISION_LANDING_CPP__TERMINAL_NMPC_SOLVER_HPP_

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "aruco_precision_landing_cpp/terminal_synthetic_deck_trajectory.hpp"
#include "aruco_precision_landing_cpp/contact_observed_clock_grid.hpp"

namespace aruco_precision_landing_cpp
{

/** @brief 同一个 landing OCP 的离线 sanity 配置开关；不是复制的 solver。 */
enum class TerminalNmpcVariant
{
  kFull,
  kCenterRelative,
  kZeroOrderHoldPrediction,
  kNoTerminalAttitude
};

/** @brief solver core 的语义状态；非 VALIDATED_CANDIDATE 时不得消费控制。 */
enum class TerminalSolveStatus
{
  kInvalidInput,
  kNotConverged,
  kSolverFailure,
  kInfeasibleWithCertificate,
  kTimeout,
  kRejectedCandidate,
  kValidatedCandidate
};

/** @brief 14D augmented state 的 C++ 语义结构：x10 + a4。 */
struct TerminalAugmentedState
{
  TerminalNominalState state{};
  TerminalNominalControl previous_control{};
};

/** @brief 只有完整 candidate validation 通过后才能暴露的轨迹。 */
struct TerminalNmpcCandidate
{
  std::array<TerminalAugmentedState, TerminalNominalModel::kNominalHorizonSteps + 1> z{};
  std::array<TerminalNominalControl, TerminalNominalModel::kNominalHorizonSteps> u{};
  double total_cost{0.0};
  int active_steps{TerminalNominalModel::kNominalHorizonSteps};  // Only z[0..N], u[0..N-1] are valid.
};

/** @brief Terminal NMPC 的完整 ROS-free solve request。 */
struct TerminalSolveRequest
{
  TerminalNominalState x0{};
  TerminalNominalControl previous_control{};
  TerminalNominalParameters parameters{};
  SyntheticDeckTrajectory trajectory{};
  TerminalNmpcVariant variant{TerminalNmpcVariant::kFull};
  std::uint64_t expected_epoch{0};
  std::uint64_t request_sequence{0};
  double request_time_s{0.0};
  std::optional<double> fixed_terminal_time_s;  // Null preserves the original rolling N20 problem.
  int initial_node_index{0};  // 0保持原请求与全21节点合同。
  // 仅显式observed bounded消费原完整21节点后缀；凭证仍由candidate guard独立核验。
  std::optional<ContactObservedClockGrid> observed_clock_grid;
};

/** @brief 离线单次重放策略；只改变初始化/生命周期，不改变 OCP 或 backend options。 */
enum class TerminalDiagnosticInitialization
{
  kExistingWarm,
  kResetCold,
  kFreshShiftedPrimal
};

/** @brief 实际写入 backend 的初值与可公开读取的 dual；不是可执行 candidate。 */
struct TerminalBackendInitialization
{
  int active_steps{TerminalNominalModel::kNominalHorizonSteps};
  std::array<std::array<double, 14>, 21> z{};
  std::array<std::array<double, 4>, 20> u{};
  std::array<std::vector<double>, 20> pi;
  std::array<std::vector<double>, 21> lam;
  std::array<std::array<double, 54>, 21> submitted_runtime_parameters{};
};

/** @brief 已缓存的线性化证据；所有块按 [u,z]，矩阵为 column-major，非新求解。 */
struct TerminalBackendLinearization
{
  int active_steps{TerminalNominalModel::kNominalHorizonSteps};
  std::array<std::vector<double>, 21> stationarity;
  std::array<std::vector<double>, 21> hessian_with_lm;
  std::array<std::vector<double>, 20> dynamics_a;
  std::array<std::vector<double>, 20> dynamics_b;
};

/** @brief 当次QP的曲率判定证据；callback编号不等于QP solve次数。 */
struct TerminalQpCurvatureEvent
{
  int active_steps{TerminalNominalModel::kNominalHorizonSteps};
  bool valid{false};
  bool projected{false};
  double minimum_eigenvalue{0.0};
  double reduced_inf_norm{0.0};
  double rho{0.0};
  double post_minimum_eigenvalue{0.0};
  std::string failure_reason;
  std::vector<std::vector<double>> hessian_before;
  std::vector<std::vector<double>> hessian_after;
  std::vector<std::vector<double>> dynamics_a;
  std::vector<std::vector<double>> dynamics_b;
  std::vector<double> reduced_before;
  std::vector<double> reduced_after;
};

/**
 * @brief ROS-free曲率正则化适配器，检查固定初始状态下的真实QP可行方向。
 * @details CMake显式启用时，每次SQP用实际N的H/A/B构造4N维TᵀHT；正曲率零写回，
 *   非正/数值不确定调用native PROJECT。异常只记录failed，不跨C callback抛出。
 * @note 仅pinned N1..20/z14/u4、PROJECT backing；析构恢复native config，必须先于capsule析构。
 */
class TerminalQpCurvatureGuard
{
public:
  /** @brief 借用同一capsule配置/solver并安装guard，析构时恢复原callback。
   * @param config pinned acados ocp_nlp_config指针，开启时不能为空。
   * @param solver 同capsule的ocp_nlp_solver指针；不接管capsule所有权。
   * @throws std::runtime_error 开启时指针或native PROJECT backing非法。
   * @note 默认OFF时不更换callback、不改QP或native memory。
   */
  TerminalQpCurvatureGuard(void * config, void * solver);
  ~TerminalQpCurvatureGuard();
  TerminalQpCurvatureGuard(const TerminalQpCurvatureGuard &) = delete;
  TerminalQpCurvatureGuard & operator=(const TerminalQpCurvatureGuard &) = delete;
  /** @brief 清除本次attempt证据；inject_failure仅显式离线故障注入，不改QP数据。 */
  void begin_attempt(bool inject_failure = false);
  /** @return 是否由构建显式启用适配器。 */
  bool enabled() const;
  /** @return native PROJECT backing与当前adapter回调是否真实绑定。 */
  bool bindings_verified() const;
  /** @return 本次callback是否失败；调用者必须拒绝candidate并清history。 */
  bool failed() const;
  /** @return 当前attempt原始矩阵/谱/判定，禁止用作初始化或控制。 */
  const std::vector<TerminalQpCurvatureEvent> & events() const;
private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

/** @brief 原path39/terminal42的非负OCP下界；默认零，不能放宽原约束。 */
struct TerminalConstraintLowerBounds
{
  std::array<std::array<double, 39>, 20> path{};
  std::array<double, 42> terminal{};
};

/**
 * @brief 一次真实 backend 调用的独立诊断；在任何 retry/reset 前复制。
 *
 * statistics 列固定为 iteration,stat,eq,ineq,comp,qp_status,qp_iter,alpha。
 * 第 i 行的 QP/alpha 对应产生 iterate i 的上一步；第0行没有前一步。
 * MAXITER 且 eval_residual_at_max_iter=false 时最后一行残差仍属于 iterate99，
 * final_iterate 属于 iterate100。不可把两者混称为末态残差。
 * final_iterate 仅为诊断副本，绝不成为 public candidate/history/新求解初值。
 */
struct TerminalBackendAttempt
{
  std::optional<TerminalConstraintLowerBounds> constraint_lower_bounds;
  int active_steps{TerminalNominalModel::kNominalHorizonSteps};
  std::optional<double> fixed_terminal_time_s;
  bool curvature_guard_enabled{false};
  bool curvature_guard_failed{false};
  std::vector<TerminalQpCurvatureEvent> curvature_events;
  int raw_status{-1};
  int sqp_iterations{-1};
  std::array<double, 4> residuals{};  // 原始 backend 缓存，禁止独立重算覆盖。
  bool eval_residual_at_max_iter{false};
  int configured_max_iterations{-1};
  int qp_conditional_prediction_correction{-1};  // 实际pinned HPIPM值；-1未读取，不能由manifest推断。
  int cached_residual_iterate_index{-1};  // -1 表示不能可靠判定。
  int final_output_iterate_index{-1};
  std::string residual_iterate_provenance;
  int qp_iterations_total{-1};
  double cumulative_request_elapsed_s{0.0};
  int qp_status{-1};
  int qp_iterations{-1};
  double elapsed_s{0.0};
  double evaluated_cost{0.0};
  std::string initialization;
  std::string reset_reason;
  TerminalBackendInitialization initial;
  TerminalBackendInitialization final_iterate;  // 仅保存实际末态，不供初始化使用。
  TerminalBackendLinearization cached_linearization;
  std::vector<std::array<double, 8>> statistics;
  std::array<double, 14> final_z_min{};
  std::array<double, 14> final_z_max{};
  bool final_iterate_finite{false};
};

/** @brief 延迟采用整链可选截止时刻，使用单调 wall clock。 */
using TerminalSolveDeadline = std::optional<std::chrono::steady_clock::time_point>;

/** @brief 从截止时刻起拒绝新调用和结果采用；空值沿用原开发时限。 */
inline bool terminal_solve_deadline_reached(
  TerminalSolveDeadline deadline, std::chrono::steady_clock::time_point now)
{
  return deadline && now >= *deadline;
}

/** @brief solve diagnostics；失败状态 candidate 必须为空。 */
struct TerminalSolveResult
{
  int active_steps{TerminalNominalModel::kNominalHorizonSteps};
  std::optional<double> fixed_terminal_time_s;
  TerminalSolveStatus semantic_status{TerminalSolveStatus::kSolverFailure};
  bool solver_called{false};
  std::optional<int> raw_backend_status;
  std::optional<int> warm_attempt_raw_backend_status;
  double elapsed_s{0.0};  // Entire request wall time, including initialization and validation.
  double backend_elapsed_s{0.0};  // Sum of all recorded backend attempts, never last-attempt-only.
  int sqp_iterations{-1};
  double kkt_residual_max{0.0};
  double max_dynamics_defect{0.0};
  double minimum_path_margin{0.0};
  double minimum_terminal_margin{0.0};
  double quaternion_norm_error{0.0};
  double minimum_raw_gap_m{0.0};
  int negative_raw_gap_count{0};
  bool warm_start_accepted{false};
  std::string warm_start_reason;
  std::string failure_reason;
  std::optional<TerminalNmpcCandidate> candidate;
  std::vector<TerminalBackendAttempt> attempts;
};

/**
 * @brief acados v0.4.0 后端的 deterministic ROS-free contact-point Terminal NMPC。
 *
 * 源文件只在离线 standalone target 中与 generated acados landing solver 链接；
 * 不包含 ROS/PX4 publisher、fallback 或 production handover。
 */
class TerminalNmpcSolver
{
public:
  TerminalNmpcSolver();
  ~TerminalNmpcSolver();

  TerminalNmpcSolver(const TerminalNmpcSolver &) = delete;
  TerminalNmpcSolver & operator=(const TerminalNmpcSolver &) = delete;

  /** @brief 从绝对终端时刻导出N1..20；null保持N20，非法时间或网格返回0。
   * @param request 保留完整21节点输入；非零起点仅支持单周期1且要求fixedT，本函数不修改输入/backend。
   * @return 有效区间数；0时validate_request提供原因，禁止创建N0问题。
   * @note fixed模式仍必须通过完整轨迹验证和终端节点绝对时间一致性检查。
   */
  static int active_horizon_steps(const TerminalSolveRequest & request);

  /** @brief 完整 request validation；失败时 solve 不得调用 backend。 */
  static bool validate_request(
    const TerminalSolveRequest & request, std::string * reason = nullptr);

  /**
   * @brief 复算原generated OCP的42维终端margin；不改变独立物理外门。
   * @param state COM NED/单位FRD到NED状态，control为最后实际held推力N/角速度rad/s。
   * @param deck 已按variant选择的有效OCP节点，ZOH调用者需传原起点节点。
   * @param parameters 原synthetic物理/几何参数；variant为Full/Center/ZOH/NoAtt。
   * @param margins 成功写全部生成式；Center仅36为COM，NoAtt仅37/38为常数1。
   * @return 非法输入/variant/空输出返回false且不修改输出，无异常/history/控制副作用。
   */
  static bool variant_terminal_margins(
    const TerminalNominalState & state, const TerminalNominalControl & control,
    const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
    TerminalNmpcVariant variant, Eigen::Matrix<double, 42, 1> * margins,
    std::string * reason = nullptr);

  /** @brief 调用真实 landing OCP，并在返回 candidate 前执行独立 C++ validation。
   * @param deadline 上游整链绝对截止时刻；超期清历史并拒绝候选，正在运行的 acados 调用不可抢占。
   * @param fixed_step_nominal 显式离线全步SQP；无已接纳primal的冷QP失败有界一次同请求制动冷重积分。
   * 默认false保持MERIT/原初值；失败iterate不作初值，原history身份及全部验收门保持。
   * @return 原raw/KKT/动态/39/42任一失败无candidate并清history；无控制或plant副作用。
   */
  TerminalSolveResult solve(
    const TerminalSolveRequest & request, bool fixed_step_nominal = false,
    TerminalSolveDeadline deadline = std::nullopt);

  /** @brief 以非负下界按原history合同求解同一OCP，独立验证预留下界；无控制或plant副作用。
   * @param deadline 与初次求解共享的整链绝对截止时刻；空值保留原开发时限。
   * @param lower 原无量纲path39/terminal42的收紧量，全部有限且位于[0,1e12]。
   * @param fixed_step_refinement 同请求实际验证primal收紧时显式alpha=1；默认false沿原MERIT，其他调用恢复MERIT。
   * @param fixed_step_nominal 显式offline全步及无已接纳primal的冷QP失败一次制动重积分；默认false不变。
   * @return 非法边界/原求解或验证失败无candidate，并清history；成功只保留真实已验证history。
   * @note 原solve恢复零边界；不改模型/代价/容差，不接受外部primal或诊断末态。
   */
  TerminalSolveResult solve_with_lower_bounds(
    const TerminalSolveRequest & request, const TerminalConstraintLowerBounds & lower,
    bool fixed_step_refinement = false, bool fixed_step_nominal = false,
    TerminalSolveDeadline deadline = std::nullopt);

  /**
   * @brief 固定初始化策略的单次诊断调用；绝不自动 cold retry。
   * @param initialization warm/shifted 只允许使用本实例前一个已验证解。
   * @return 与 solve 相同的严格失败/candidate 语义和独立 attempt 证据。
   * @note fresh-shifted 重建 capsule 但仅保留已验证 history；不接受外部任意初值。
   */
  TerminalSolveResult diagnose_once(
    const TerminalSolveRequest & request, TerminalDiagnosticInitialization initialization,
    const std::function<void(const TerminalBackendInitialization &)> & before_backend = {});

  /** @brief 显式注入callback错误并运行原请求，验证raw0仍拒绝候选/清history。
   * @param request 按正常validation与history合同处理的原请求。
   * @return 真实raw与guard事件；callback故障强制失败/空candidate并清history。
   * @throws std::runtime_error guard未由offline构建启用。
   * @note 仅离线guard资格化；不改原QP，不将注入称为真实数值故障。
   */
  TerminalSolveResult diagnose_curvature_failure(const TerminalSolveRequest & request);

  /**
   * @brief 独立离线候选证据校验，复用 solve 的同一校验实现；不调用 backend/不写 history。
   * @note 单元测试可用真实已验证解的损坏副本检验拒绝路径；不代表新的真实求解成功。
   */
  static TerminalSolveResult validate_candidate_evidence(
    const TerminalSolveRequest & request, const TerminalNmpcCandidate & candidate,
    int raw_status, double kkt_max, double elapsed_s);

  /** @brief 清除已验证 warm-start history 并 reset backend。 */
  void reset();

  /** @brief 将非成功 acados raw status 映射为稳定语义；不得据此推断 infeasible。 */
  static TerminalSolveStatus classify_backend_failure(int raw_backend_status);

  /** @brief 判断 solve 累计 wall time 是否越过 1.0 s offline development deadline。 */
  static bool exceeds_offline_development_deadline(double elapsed_s);

  /** @brief 语义状态稳定字符串。 */
  static const char * status_string(TerminalSolveStatus status);

private:
  TerminalSolveResult solve_impl(
    const TerminalSolveRequest & request,
    std::optional<TerminalDiagnosticInitialization> diagnostic_initialization,
    const std::function<void(const TerminalBackendInitialization &)> & before_backend = {},
    bool inject_curvature_failure = false,
    const TerminalConstraintLowerBounds * lower = nullptr,
    bool fixed_step_refinement = false,
    bool fixed_step_nominal = false,
    TerminalSolveDeadline deadline = std::nullopt);
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace aruco_precision_landing_cpp

#endif  // ARUCO_PRECISION_LANDING_CPP__TERMINAL_NMPC_SOLVER_HPP_
