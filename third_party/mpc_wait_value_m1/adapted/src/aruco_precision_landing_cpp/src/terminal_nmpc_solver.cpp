// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0

#include "aruco_precision_landing_cpp/terminal_nmpc_solver.hpp"

#include "acados_solver_terminal_landing.h"

#include <acados/utils/types.h>
#include <acados/ocp_nlp/ocp_nlp_sqp.h>
#include <acados/ocp_qp/ocp_qp_hpipm.h>
#include <acados_c/ocp_nlp_interface.h>
#include <blasfeo_d_aux.h>
#include <hpipm_d_ocp_qp.h>
#include <acados/ocp_nlp/ocp_nlp_reg_project.h>
#include <Eigen/Eigenvalues>
#include <cstddef>
#include <type_traits>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace aruco_precision_landing_cpp
{
namespace
{
constexpr int kRuntimeParameterDim = 54;
constexpr double kDevelopmentDeadlineS = 1.0;
constexpr double kKktTolerance = 1.0e-7;
constexpr double kDynamicsDefectTolerance = 1.0e-8;
constexpr double kMarginTolerance = 1.0e-8;
constexpr double kQuaternionTolerance = 1.0e-8;
constexpr double kRequestTimeToleranceS = 1.0e-10;
constexpr double kThrustMax = TerminalNominalModel::kThrustMaxN;
constexpr double kControlLower[4] = {0., -6., -6., -4.};
constexpr double kControlUpper[4] = {kThrustMax, 6., 6., 4.};

void set_reason(std::string * reason, const std::string & value)
{
  if (reason != nullptr) {
    *reason = value;
  }
}

TerminalNominalState unpack_state(const double * values)
{
  TerminalNominalState state;
  state.position_com_ned_m = {values[0], values[1], values[2]};
  state.velocity_com_ned_mps = {values[3], values[4], values[5]};
  state.orientation_body_frd_to_ned =
    Eigen::Quaterniond{values[6], values[7], values[8], values[9]};
  state.body_rate_frd_radps = {values[10], values[11], values[12]};
  return state;
}

TerminalNominalControl unpack_control(const double * values)
{
  TerminalNominalControl control;
  control.collective_thrust_n = values[0];
  control.body_rate_sp_frd_radps = {values[1], values[2], values[3]};
  return control;
}

Eigen::Matrix<double, 17, 1> pack_augmented(const TerminalAugmentedState & value)
{
  Eigen::Matrix<double, 17, 1> packed;
  packed.segment<13>(0) = TerminalNominalModel::pack_state(value.state);
  packed.segment<4>(13) = TerminalNominalModel::pack_control(value.previous_control);
  return packed;
}

TerminalAugmentedState unpack_augmented(const double * values)
{
  TerminalAugmentedState result;
  result.state = unpack_state(values);
  result.previous_control = unpack_control(values + 13);
  return result;
}

bool control_within_hard_bounds(const TerminalNominalControl & control)
{
  const auto packed = TerminalNominalModel::pack_control(control);
  for (int index = 0; index < 4; ++index) {
    if (packed(index) < kControlLower[index] || packed(index) > kControlUpper[index]) {
      return false;
    }
  }
  return true;
}

bool parameters_equal(
  const TerminalNominalParameters & lhs, const TerminalNominalParameters & rhs)
{
  return lhs.evidence == rhs.evidence &&
         (TerminalNominalModel::pack_parameters(lhs).array() ==
         TerminalNominalModel::pack_parameters(rhs).array()).all() &&
         (lhs.inertia_com_body_kgm2.array() == rhs.inertia_com_body_kgm2.array()).all();
}

SyntheticDeckTrajectory effective_trajectory(const TerminalSolveRequest & request)
{
  SyntheticDeckTrajectory result = request.trajectory;
  const auto count = static_cast<std::size_t>(TerminalNmpcSolver::active_horizon_steps(request) + 1);
  // 不重生成/移动原预测：显式延迟只选原节点后缀，默认起点0保持冻结前缀。
  result.nodes.erase(result.nodes.begin(), result.nodes.begin() + request.initial_node_index);
  result.node_times_s.erase(result.node_times_s.begin(), result.node_times_s.begin() + request.initial_node_index);
  result.nodes.resize(count);
  result.node_times_s.resize(count);
  if (request.variant == TerminalNmpcVariant::kZeroOrderHoldPrediction && !result.nodes.empty()) {
    const TerminalDeckNode held = result.nodes.front();
    for (auto & node : result.nodes) {
      node = held;
    }
  }
  return result;
}

std::array<double, kRuntimeParameterDim> runtime_parameters(
  const TerminalDeckNode & deck,
  const TerminalNominalParameters & physical,
  TerminalNmpcVariant variant)
{
  std::array<double, kRuntimeParameterDim> values{};
  const auto d = TerminalNominalModel::pack_deck_node(deck);
  const auto p = TerminalNominalModel::pack_parameters(physical);
  for (int index = 0; index < 19; ++index) {
    values[static_cast<std::size_t>(index)] = d(index);
  }
  for (int index = 0; index < 33; ++index) {
    values[static_cast<std::size_t>(19 + index)] = p(index);
  }
  values[52] = variant == TerminalNmpcVariant::kCenterRelative ? 1.0 : 0.0;
  values[53] = variant == TerminalNmpcVariant::kNoTerminalAttitude ? 1.0 : 0.0;
  return values;
}

bool horizontal_reachability_infeasible(
  const TerminalSolveRequest & request,
  const SyntheticDeckTrajectory & trajectory,
  std::string * certificate)
{
  if (trajectory.nodes.empty()) {
    return false;
  }

  const TerminalDeckNode & terminal = trajectory.nodes.back();
  const Eigen::Matrix3d r_n_d = terminal.orientation_deck_up_to_ned.toRotationMatrix();
  const Eigen::Vector3d terminal_target_n =
    terminal.position_ned_m + r_n_d * request.parameters.r_dc_deck_m;
  const Eigen::Vector2d displacement =
    terminal_target_n.head<2>() - request.x0.position_com_ned_m.head<2>();

  const double horizon = TerminalNmpcSolver::active_horizon_steps(request) *
    TerminalNominalModel::kNominalDtS;
  const double maximum_horizontal_acceleration = kThrustMax / request.parameters.mass_kg;
  const double displacement_bound =
    request.x0.velocity_com_ned_mps.head<2>().norm() * horizon +
    0.5 * maximum_horizontal_acceleration * horizon * horizon;
  const double contact_arm_bound =
    (request.parameters.r_bc_body_m - request.parameters.r_bg_body_m).norm();
  const double terminal_horizontal_tolerance = 0.15;

  if (displacement.norm() >
    displacement_bound + contact_arm_bound + terminal_horizontal_tolerance + 1.0e-9)
  {
    set_reason(
      certificate,
      "horizontal reachability certificate: terminal deck target exceeds the maximum "
      "COM displacement bound from |a_xy|<=T_max/m plus contact-arm and terminal tolerance");
    return true;
  }
  return false;
}

double center_horizontal_terminal_margin(
  const TerminalNominalState & state,
  const TerminalDeckNode & deck)
{
  const Eigen::Matrix3d r_d_n =
    deck.orientation_deck_up_to_ned.toRotationMatrix().transpose();
  const Eigen::Vector3d center_error =
    r_d_n * (state.position_com_ned_m - deck.position_ned_m);
  return 1.0 - center_error.head<2>().squaredNorm() / (0.15 * 0.15);
}

bool variant_terminal_margin_min(
  const Eigen::Matrix<double, 42, 1> & margins,
  const TerminalNominalState & terminal_state,
  const TerminalDeckNode & terminal_deck,
  TerminalNmpcVariant variant,
  double * minimum)
{
  if (minimum == nullptr || !margins.allFinite()) {
    return false;
  }
  *minimum = std::numeric_limits<double>::infinity();
  for (int index = 0; index < 42; ++index) {
    if (variant == TerminalNmpcVariant::kNoTerminalAttitude &&
      (index == 37 || index == 38))
    {
      continue;
    }
    double value = margins(index);
    if (variant == TerminalNmpcVariant::kCenterRelative && index == 36) {
      value = center_horizontal_terminal_margin(terminal_state, terminal_deck);
    }
    *minimum = std::min(*minimum, value);
  }
  return std::isfinite(*minimum);
}

}  // namespace

#ifndef TERMINAL_CURVATURE_GUARD
#define TERMINAL_CURVATURE_GUARD 0
#endif

class TerminalQpCurvatureGuard::Impl
{
public:
  struct Wrapper
  {
    ocp_nlp_reg_config config;
    Impl * context;
  };
  static_assert(std::is_standard_layout<Wrapper>::value, "guard config must be pointer-interconvertible");
  static_assert(offsetof(Wrapper, config) == 0, "guard config must be the first member");

  Impl(void * config, void * solver)
  : enabled_(TERMINAL_CURVATURE_GUARD != 0), config_(static_cast<ocp_nlp_config *>(config))
  {
    if (!enabled_) {return;}
    if (!config_ || !solver) {throw std::runtime_error("curvature guard requires a real capsule");}
    native_ = config_->regularize;
    ocp_nlp_reg_project_config_initialize_default(&project_);
    if (!native_ || native_->regularize != project_.regularize ||
      native_->regularize_lhs != project_.regularize_lhs ||
      native_->regularize_rhs != project_.regularize_rhs ||
      native_->correct_dual_sol != project_.correct_dual_sol)
    {
      throw std::runtime_error("curvature guard requires native PROJECT backing");
    }
    auto * nlp_solver = static_cast<ocp_nlp_solver *>(solver);
    qp_ = static_cast<ocp_nlp_sqp_memory *>(nlp_solver->mem)->nlp_mem->qp_in;
    if (!qp_) {throw std::runtime_error("curvature guard QP memory unavailable");}
    wrapper_.config = *native_;
    wrapper_.context = this;
    wrapper_.config.regularize = &callback;
    wrapper_.config.regularize_lhs = &callback;
    config_->regularize = &wrapper_.config;
  }

  ~Impl()
  {
    if (enabled_) {config_->regularize = native_;}
  }

  static void callback(void * config, ocp_nlp_reg_dims * dims, void * opts, void * memory) noexcept
  {
    auto & self = *static_cast<Wrapper *>(config)->context;
    TerminalQpCurvatureEvent event;
    event.active_steps = self.qp_->dim->N;
    try {
      if (self.failed_) {throw std::runtime_error("earlier curvature callback failed");}
      if (self.inject_failure_) {
        self.inject_failure_ = false;
        throw std::runtime_error("FAULT_INJECTION: callback error, QP unchanged");
      }
      self.validate_layout(dims, opts, memory);
      auto reduced = self.reduced_hessian(event, true);
      const auto before = self.spectrum(reduced);
      event.minimum_eigenvalue = before.first;
      event.reduced_inf_norm = reduced.cwiseAbs().rowwise().sum().maxCoeff();
      event.rho = before.second;
      event.reduced_before.assign(reduced.data(), reduced.data() + reduced.size());
      event.projected = before.first <= before.second;
      if (event.projected) {
        // 只在非正/数值不确定曲率时修改QP；正分支不能对原upper三角做对称化写回。
        self.project_.regularize(self.native_, dims, opts, memory);
        reduced = self.reduced_hessian(event, false);
        const auto after = self.spectrum(reduced);
        event.post_minimum_eigenvalue = after.first;
        event.reduced_after.assign(reduced.data(), reduced.data() + reduced.size());
        if (after.first <= after.second) {throw std::runtime_error("PROJECT did not restore positive reduced curvature");}
      } else {
        event.post_minimum_eigenvalue = before.first;
        event.hessian_after = event.hessian_before;
        event.reduced_after = event.reduced_before;
      }
      event.valid = true;
      self.events_.push_back(std::move(event));
    } catch (const std::exception & error) {
      self.failed_ = true;
      try {event.failure_reason = error.what(); self.events_.push_back(std::move(event));} catch (...) {}
    } catch (...) {
      self.failed_ = true;
      try {event.failure_reason = "unknown curvature callback failure"; self.events_.push_back(std::move(event));} catch (...) {}
    }
  }

  void validate_layout(ocp_nlp_reg_dims * dims, void * opts, void * memory) const
  {
    const auto * d = qp_->dim;
    const auto * project_memory = static_cast<ocp_nlp_reg_project_memory *>(memory);
    if (d->N < 1 || d->N > 20 || dims->N != d->N || d->nbxe[0] != 17 ||
      static_cast<ocp_nlp_reg_project_opts *>(opts)->epsilon != 1e-4)
    {
      throw std::runtime_error("unqualified curvature guard grid/equality/epsilon");
    }
    for (int k = 0; k <= d->N; ++k) {
      if (d->nx[k] != 17 || d->nu[k] != (k < d->N ? 4 : 0) || d->ns[k] != 0 ||
        d->nbue[k] != 0 || d->nge[k] != 0 || (k > 0 && d->nbxe[k] != 0) ||
        dims->nx[k] != d->nx[k] || dims->nu[k] != d->nu[k] ||
        project_memory->RSQrq[k] != &qp_->RSQrq[k])
      {
        throw std::runtime_error("curvature guard stage/memory layout mismatch");
      }
    }
    std::array<bool, 17> fixed{};
    for (int j = 0; j < 17; ++j) {
      const int row = qp_->idxe[0][j];
      if (row < 0 || row >= d->nbx[0] + d->nbu[0]) {
        throw std::runtime_error("curvature guard initial equality index out of range");
      }
      const int state = qp_->idxb[0][row] - d->nu[0];
      if (state < 0 || state >= 17 || fixed[static_cast<std::size_t>(state)]) {
        throw std::runtime_error("curvature guard must fix all 17 initial states exactly once");
      }
      fixed[static_cast<std::size_t>(state)] = true;
    }
  }

  Eigen::MatrixXd reduced_hessian(TerminalQpCurvatureEvent & event, bool before) const
  {
    const int n = qp_->dim->N;
    const int m = 4 * n;
    Eigen::MatrixXd reduced = Eigen::MatrixXd::Zero(m, m);
    Eigen::MatrixXd z = Eigen::MatrixXd::Zero(17, m);
    auto & blocks = before ? event.hessian_before : event.hessian_after;
    for (int k = 0; k <= n; ++k) {
      const int size = k < n ? 21 : 17;
      Eigen::MatrixXd h(size, size);
      blasfeo_unpack_dmat(size, size, &qp_->RSQrq[k], 0, 0, h.data(), size);
      h = Eigen::MatrixXd(h.selfadjointView<Eigen::Lower>());
      blocks.emplace_back(h.data(), h.data() + h.size());
      if (!h.allFinite()) {throw std::runtime_error("nonfinite curvature Hessian");}
      // Z(k)仅依赖此前控制；未来控制列恒为零，完整4N维谱与rho仍保持原门。
      const int active = k < n ? 4 * (k + 1) : m;
      Eigen::MatrixXd t = Eigen::MatrixXd::Zero(size, active);
      t.bottomRows(17) = z.leftCols(active);
      if (k < n) {t.block(0, 4 * k, 4, 4).setIdentity();}
      reduced.topLeftCorner(active, active).noalias() += t.transpose() * h * t;
      if (k < n) {
        Eigen::Matrix<double, 17, 17> a;
        Eigen::Matrix<double, 17, 4> b;
        d_ocp_qp_get_A(k, qp_, a.data());
        d_ocp_qp_get_B(k, qp_, b.data());
        if (before) {
          event.dynamics_a.emplace_back(a.data(), a.data() + a.size());
          event.dynamics_b.emplace_back(b.data(), b.data() + b.size());
        }
        if (!a.allFinite() || !b.allFinite()) {throw std::runtime_error("nonfinite curvature dynamics");}
        z = a * z;
        z.block(0, 4 * k, 17, 4) += b;
        if (!z.allFinite()) {throw std::runtime_error("curvature tangent overflow");}
      }
    }
    // 只对自有计算buffer对称化，消除浮点乘法的反对称舍入项。
    reduced = 0.5 * (reduced + reduced.transpose()).eval();
    if (!reduced.allFinite()) {throw std::runtime_error("nonfinite reduced curvature");}
    return reduced;
  }

  std::pair<double, double> spectrum(const Eigen::MatrixXd & reduced) const
  {
    const double norm = reduced.cwiseAbs().rowwise().sum().maxCoeff();
    if (!std::isfinite(norm)) {throw std::runtime_error("reduced curvature norm overflow");}
    const double rho = 64.0 * std::numeric_limits<double>::epsilon() *
      static_cast<double>(reduced.rows()) * std::max(1.0, norm);
    if (!std::isfinite(rho) || rho <= 0.0) {throw std::runtime_error("invalid curvature uncertainty budget");}
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(reduced, Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite()) {
      throw std::runtime_error("curvature eigensolver failed");
    }
    return {eigen.eigenvalues()[0], rho};
  }

  bool enabled_{false};
  bool failed_{false};
  bool inject_failure_{false};
  ocp_nlp_config * config_{nullptr};
  ocp_nlp_reg_config * native_{nullptr};
  ocp_nlp_reg_config project_{};
  Wrapper wrapper_{};
  ocp_qp_in * qp_{nullptr};
  std::vector<TerminalQpCurvatureEvent> events_;
};

TerminalQpCurvatureGuard::TerminalQpCurvatureGuard(void * config, void * solver)
: impl_(std::make_unique<Impl>(config, solver)) {}
TerminalQpCurvatureGuard::~TerminalQpCurvatureGuard() = default;
void TerminalQpCurvatureGuard::begin_attempt(bool inject_failure)
{
  impl_->events_.clear();
  impl_->failed_ = false;
  impl_->inject_failure_ = inject_failure;
}
bool TerminalQpCurvatureGuard::enabled() const {return impl_->enabled_;}
bool TerminalQpCurvatureGuard::failed() const {return impl_->failed_;}
const std::vector<TerminalQpCurvatureEvent> & TerminalQpCurvatureGuard::events() const {return impl_->events_;}
bool TerminalQpCurvatureGuard::bindings_verified() const
{
  return !impl_->enabled_ || (impl_->config_->regularize == &impl_->wrapper_.config &&
    impl_->wrapper_.config.regularize == &Impl::callback &&
    impl_->wrapper_.config.regularize_lhs == &Impl::callback &&
    impl_->wrapper_.config.regularize_rhs == impl_->project_.regularize_rhs &&
    impl_->wrapper_.config.correct_dual_sol == impl_->project_.correct_dual_sol);
}

class TerminalNmpcSolver::Impl
{
public:
  Impl()
  {
    capsule_ = terminal_landing_acados_create_capsule();
    if (capsule_ == nullptr) {
      throw std::runtime_error("terminal_landing_acados_create_capsule returned null");
    }
    const int status = terminal_landing_acados_create(capsule_);
    if (status != 0) {
      terminal_landing_acados_free_capsule(capsule_);
      capsule_ = nullptr;
      throw std::runtime_error("terminal_landing_acados_create failed");
    }
    try {
      curvature_guard_ = std::make_unique<TerminalQpCurvatureGuard>(
        terminal_landing_acados_get_nlp_config(capsule_), terminal_landing_acados_get_nlp_solver(capsule_));
    } catch (...) {
      terminal_landing_acados_free(capsule_);
      terminal_landing_acados_free_capsule(capsule_);
      throw;
    }
  }

  ~Impl()
  {
    curvature_guard_.reset();
    if (capsule_ != nullptr) {
      terminal_landing_acados_free(capsule_);
      terminal_landing_acados_free_capsule(capsule_);
    }
  }

  struct WarmHistory
  {
    TerminalSolveRequest request;
    TerminalNmpcCandidate candidate{};
    TerminalNominalParameters parameters{};
    TerminalNmpcVariant variant{TerminalNmpcVariant::kFull};
    std::uint64_t epoch{0};
    std::uint64_t request_sequence{0};
    double request_time_s{0.0};
    double epoch_origin_s{0.0};
    std::optional<double> fixed_terminal_time_s;
    std::string provenance;
    std::string prediction_contract;
  };

  void clear_history()
  {
    history_.reset();
  }

  void reset_backend()
  {
    curvature_guard_->begin_attempt();
    if (terminal_landing_acados_reset(capsule_, 1) != 0) {
      throw std::runtime_error("terminal_landing_acados_reset failed");
    }
  }

  void recreate_backend(int active_steps)
  {
    // 新时域/诊断先建立并绑定独立capsule；不复制旧dual、PROJECT内存或内部pointer。
    auto * fresh = terminal_landing_acados_create_capsule();
    if (fresh == nullptr) {
      throw std::runtime_error("fresh diagnostic capsule allocation failed");
    }
    std::array<double, TerminalNominalModel::kNominalHorizonSteps> time_steps;
    time_steps.fill(TerminalNominalModel::kNominalDtS);
    const int status = terminal_landing_acados_create_with_discretization(
      fresh, active_steps, time_steps.data());
    if (status != 0) {
      // 已检查1..20且传入非空Ts，pinned create仅在完整构建后的precompute返回失败。
      terminal_landing_acados_free(fresh);
      terminal_landing_acados_free_capsule(fresh);
      throw std::runtime_error("fresh diagnostic capsule creation failed");
    }
    std::unique_ptr<TerminalQpCurvatureGuard> fresh_guard;
    try {
      fresh_guard = std::make_unique<TerminalQpCurvatureGuard>(
        terminal_landing_acados_get_nlp_config(fresh), terminal_landing_acados_get_nlp_solver(fresh));
    } catch (...) {
      terminal_landing_acados_free(fresh);
      terminal_landing_acados_free_capsule(fresh);
      throw;
    }
    curvature_guard_.reset();
    terminal_landing_acados_free(capsule_);
    terminal_landing_acados_free_capsule(capsule_);
    capsule_ = fresh;
    curvature_guard_ = std::move(fresh_guard);
    active_steps_ = active_steps;
  }

  TerminalBackendInitialization capture_initialization() const
  {
    TerminalBackendInitialization initial;
    initial.active_steps = active_steps_;
    auto * config = terminal_landing_acados_get_nlp_config(capsule_);
    auto * dims = terminal_landing_acados_get_nlp_dims(capsule_);
    auto * output = terminal_landing_acados_get_nlp_out(capsule_);
    for (int stage = 0; stage <= active_steps_; ++stage) {
      const auto k = static_cast<std::size_t>(stage);
      ocp_nlp_out_get(config, dims, output, stage, "x", initial.z[k].data());
      const int nlam = ocp_nlp_dims_get_from_attr(config, dims, output, stage, "lam");
      initial.lam[k].resize(static_cast<std::size_t>(nlam));
      ocp_nlp_out_get(config, dims, output, stage, "lam", initial.lam[k].data());
      if (stage < active_steps_) {
        ocp_nlp_out_get(config, dims, output, stage, "u", initial.u[k].data());
        const int npi = ocp_nlp_dims_get_from_attr(config, dims, output, stage, "pi");
        initial.pi[k].resize(static_cast<std::size_t>(npi));
        ocp_nlp_out_get(config, dims, output, stage, "pi", initial.pi[k].data());
      }
    }
    initial.submitted_runtime_parameters = submitted_runtime_parameters_;
    return initial;
  }

  bool warm_eligible(const TerminalSolveRequest & request, std::string * reason) const
  {
    if (!history_) {
      set_reason(reason, "cold reset: no previous validated candidate");
      return false;
    }
    if (history_->variant != request.variant) {
      set_reason(reason, "cold reset: variant/config changed");
      return false;
    }
    if (history_->fixed_terminal_time_s != request.fixed_terminal_time_s) {
      set_reason(reason, "cold reset: horizon mode or fixed terminal time changed");
      return false;
    }
    if (history_->request.initial_node_index != request.initial_node_index) {
      set_reason(reason, "cold reset: prediction start node changed");
      return false;
    }
    const int active_steps = TerminalNmpcSolver::active_horizon_steps(request);
    if (history_->candidate.active_steps !=
      (request.fixed_terminal_time_s ? active_steps + 1 : active_steps))
    {
      set_reason(reason, "cold reset: validated history horizon is not adjacent");
      return false;
    }
    if (!parameters_equal(history_->parameters, request.parameters)) {
      set_reason(reason, "cold reset: model parameters changed");
      return false;
    }
    if (history_->epoch != request.expected_epoch) {
      set_reason(reason, "cold reset: epoch changed");
      return false;
    }
    if (history_->epoch_origin_s != request.trajectory.epoch_origin_s ||
      history_->provenance != request.trajectory.provenance ||
      history_->prediction_contract != request.trajectory.prediction_contract)
    {
      set_reason(reason, "cold reset: time origin or prediction provenance/contract changed");
      return false;
    }
    if ((TerminalNominalModel::pack_control(request.previous_control) -
      TerminalNominalModel::pack_control(history_->candidate.u.front())).cwiseAbs().maxCoeff() >
      kDynamicsDefectTolerance)
    {
      set_reason(reason, "cold reset: previous applied control does not match validated history");
      return false;
    }
    if (request.request_sequence != history_->request_sequence + 1) {
      set_reason(reason, "cold reset: request sequence is not adjacent");
      return false;
    }
    if (std::abs(
        request.request_time_s - history_->request_time_s -
        TerminalNominalModel::kNominalDtS) > kRequestTimeToleranceS)
    {
      set_reason(reason, "cold reset: request time is not adjacent");
      return false;
    }
    set_reason(reason, "warm start: shifted previous validated candidate and re-rolled dynamics");
    return true;
  }

  /** @brief 从实际请求重积分初值；制动冷策略只生成非认证搜索控制，不消费失败iterate。 */
  bool initialize_guess(
    const TerminalSolveRequest & request,
    bool warm,
    std::string * reason,
    bool same_request_primal = false,
    bool braking_cold = false)
  {
    std::array<TerminalNominalControl, TerminalNominalModel::kNominalHorizonSteps> controls{};
    if ((warm || same_request_primal) && history_) {
      for (int index = 0; index < active_steps_; ++index) {
        const int source = same_request_primal ? index : request.fixed_terminal_time_s ? index + 1 :
          std::min(index + 1, TerminalNominalModel::kNominalHorizonSteps - 1);
        controls[static_cast<std::size_t>(index)] =
          history_->candidate.u[static_cast<std::size_t>(source)];
      }
    } else {
      controls.fill(request.previous_control);
    }

    Eigen::Vector3d acceleration_a = Eigen::Vector3d::Zero();
    Eigen::Vector3d acceleration_b = Eigen::Vector3d::Zero();
    const double duration = active_steps_ * TerminalNominalModel::kNominalDtS;
    if (braking_cold) {
      if (warm || same_request_primal || active_steps_ < 2) {
        set_reason(reason, "braking cold requires an independent N>=2 cold request"); return false;
      }
      const int target_index = request.initial_node_index +
        (request.variant == TerminalNmpcVariant::kZeroOrderHoldPrediction ? 0 : active_steps_);
      const auto & deck = request.trajectory.nodes[target_index];
      const auto rd = deck.orientation_deck_up_to_ned.toRotationMatrix();
      const auto rb = (deck.orientation_deck_up_to_ned * Eigen::Quaterniond(0., 1., 0., 0.)).toRotationMatrix();
      const Eigen::Vector3d offset = rd * (deck.desired_contact_position_deck_m + Eigen::Vector3d(0., 0., .005)) -
        rb * (request.parameters.r_bc_body_m - request.parameters.r_bg_body_m);
      const Eigen::Vector3d dv = deck.velocity_ned_mps + rd * deck.desired_contact_velocity_deck_mps +
        (rd * deck.angular_velocity_deck_radps).cross(offset) - request.x0.velocity_com_ned_mps;
      const Eigen::Vector3d dp = deck.position_ned_m + offset - request.x0.position_com_ned_m -
        duration * request.x0.velocity_com_ned_mps;
      const double s1 = duration * duration / 2.;
      const double s2 = duration * duration * duration / 3. - duration *
        TerminalNominalModel::kNominalDtS * TerminalNominalModel::kNominalDtS / 12.;
      const double determinant = duration * s2 - s1 * s1;
      if (!std::isfinite(determinant) || determinant <= 0.) {
        set_reason(reason, "braking cold endpoint system invalid"); return false;
      }
      acceleration_a = (s2 * dv - s1 * dp) / determinant;
      acceleration_b = (duration * dp - s1 * dv) / determinant;
      if (!acceleration_a.allFinite() || !acceleration_b.allFinite()) {
        set_reason(reason, "braking cold endpoint acceleration nonfinite"); return false;
      }
    }

    TerminalAugmentedState augmented;
    augmented.state = request.x0;
    augmented.previous_control = request.previous_control;

    auto * config = terminal_landing_acados_get_nlp_config(capsule_);
    auto * dims = terminal_landing_acados_get_nlp_dims(capsule_);
    auto * output = terminal_landing_acados_get_nlp_out(capsule_);

    for (int stage = 0; stage < active_steps_; ++stage) {
      if (braking_cold) {
        // 离散端点制动加速度只投影到当前推力轴；全状态仍用原RK4，不伪造终端状态。
        const Eigen::Vector3d acceleration = acceleration_a + acceleration_b *
          (duration - (stage + .5) * TerminalNominalModel::kNominalDtS);
        auto control = TerminalNominalModel::pack_control(request.previous_control);
        control[0] = request.parameters.mass_kg * (request.parameters.gravity_mps2 * Eigen::Vector3d::UnitZ() -
          acceleration).dot(augmented.state.orientation_body_frd_to_ned * Eigen::Vector3d::UnitZ());
        const auto previous = TerminalNominalModel::pack_control(augmented.previous_control);
        const Eigen::Vector4d lower(0., -6., -6., -4.), upper(kThrustMax, 6., 6., 4.), delta(.1 * upper);
        if (!control.allFinite()) {set_reason(reason, "braking cold control nonfinite"); return false;}
        for (int j = 0; j < 4; ++j) {
          const double a = std::max(lower[j], previous[j] - delta[j]);
          const double b = std::min(upper[j], previous[j] + delta[j]);
          if (a > b) {set_reason(reason, "braking cold control intersection empty"); return false;}
          control[j] = std::clamp(control[j], a, b);
        }
        controls[stage] = {control[0], control.tail<3>()};
      }
      const auto packed_z = pack_augmented(augmented);
      const auto packed_u =
        TerminalNominalModel::pack_control(controls[static_cast<std::size_t>(stage)]);
      ocp_nlp_out_set(config, dims, output, stage, "x", const_cast<double *>(packed_z.data()));
      ocp_nlp_out_set(config, dims, output, stage, "u", const_cast<double *>(packed_u.data()));

      TerminalNominalState next;
      if (!TerminalNominalModel::rk4_step(
          augmented.state, controls[static_cast<std::size_t>(stage)],
          request.parameters, TerminalNominalModel::kNominalDtS, &next, reason))
      {
        return false;
      }
      augmented.state = next;
      augmented.previous_control = controls[static_cast<std::size_t>(stage)];
    }

    const auto terminal_z = pack_augmented(augmented);
    ocp_nlp_out_set(
      config, dims, output, active_steps_,
      "x", const_cast<double *>(terminal_z.data()));
    return true;
  }

  bool same_request_history(const TerminalSolveRequest & request) const
  {
    if (!history_) {return false;}
    const auto & old = history_->request;
    const auto & a = old.trajectory; const auto & b = request.trajectory;
    if (old.expected_epoch != request.expected_epoch || old.request_sequence != request.request_sequence ||
      old.request_time_s != request.request_time_s || old.fixed_terminal_time_s != request.fixed_terminal_time_s ||
      old.initial_node_index != request.initial_node_index || old.variant != request.variant || !parameters_equal(old.parameters, request.parameters) ||
      pack_augmented({old.x0, old.previous_control}) != pack_augmented({request.x0, request.previous_control}) ||
      a.epoch != b.epoch || a.epoch_origin_s != b.epoch_origin_s || a.source_time_s != b.source_time_s ||
      a.evaluation_time_s != b.evaluation_time_s || a.provenance != b.provenance ||
      a.prediction_contract != b.prediction_contract || a.known_synthetic != b.known_synthetic ||
      a.node_times_s != b.node_times_s || a.nodes.size() != b.nodes.size()) {return false;}
    for (std::size_t k = 0; k < a.nodes.size(); ++k) {
      if (TerminalNominalModel::pack_deck_node(a.nodes[k]) != TerminalNominalModel::pack_deck_node(b.nodes[k])) {return false;}
    }
    return true;
  }

  bool configure_problem(
    const TerminalSolveRequest & request,
    const SyntheticDeckTrajectory & trajectory,
    std::string * reason,
    const TerminalConstraintLowerBounds * lower = nullptr)
  {
    auto * config = terminal_landing_acados_get_nlp_config(capsule_);
    auto * dims = terminal_landing_acados_get_nlp_dims(capsule_);
    auto * input = terminal_landing_acados_get_nlp_in(capsule_);
    auto * options = static_cast<ocp_nlp_sqp_opts *>(terminal_landing_acados_get_nlp_opts(capsule_));
    auto * qp_options = static_cast<ocp_qp_xcond_solver_opts *>(options->nlp_opts->qp_solver_opts);
    // 原正定冻结QP在条件centering切换中循环；保留普通Mehrotra，容差/上限不变。
    // v0.4.0通用qp_cond_*会误入condensing，故直接使用已固定的HPIPM接口。
    int conditional_correction = 0;
    auto * qp_config = config->qp_solver->qp_solver;
    qp_config->opts_set(qp_config, qp_options->qp_solver_opts, "cond_pred_corr", &conditional_correction);

    TerminalAugmentedState initial;
    initial.state = request.x0;
    initial.previous_control = request.previous_control;
    const auto z0 = pack_augmented(initial);
    ocp_nlp_constraints_model_set(
      config, dims, input, 0, "lbx", const_cast<double *>(z0.data()));
    ocp_nlp_constraints_model_set(
      config, dims, input, 0, "ubx", const_cast<double *>(z0.data()));

    submitted_runtime_parameters_ = {};
    for (int stage = 0; stage <= active_steps_; ++stage) {
      // 每次完整写入，普通solve恢复原零下界，不能继承前一次收紧。
      std::array<double, 42> bounds{};
      if (lower) {
        if (stage == active_steps_) {bounds = lower->terminal;}
        else {std::copy(lower->path[stage].begin(), lower->path[stage].end(), bounds.begin());}
      }
      ocp_nlp_constraints_model_set(config, dims, input, stage, "lh", bounds.data());
      const auto values = runtime_parameters(
        trajectory.nodes[static_cast<std::size_t>(stage)],
        request.parameters, request.variant);
      const int status = terminal_landing_acados_update_params(
        capsule_, stage, const_cast<double *>(values.data()), kRuntimeParameterDim);
      if (status != 0) {
        set_reason(reason, "acados runtime parameter update failed");
        return false;
      }
      submitted_runtime_parameters_[static_cast<std::size_t>(stage)] = values;
    }
    return true;
  }

  TerminalNmpcCandidate extract_candidate()
  {
    TerminalNmpcCandidate candidate;
    candidate.active_steps = active_steps_;
    auto * config = terminal_landing_acados_get_nlp_config(capsule_);
    auto * dims = terminal_landing_acados_get_nlp_dims(capsule_);
    auto * output = terminal_landing_acados_get_nlp_out(capsule_);
    auto * solver = terminal_landing_acados_get_nlp_solver(capsule_);

    for (int stage = 0; stage <= active_steps_; ++stage) {
      double z[17]{};
      ocp_nlp_out_get(config, dims, output, stage, "x", z);
      candidate.z[static_cast<std::size_t>(stage)] = unpack_augmented(z);
      if (stage < active_steps_) {
        double u[4]{};
        ocp_nlp_out_get(config, dims, output, stage, "u", u);
        candidate.u[static_cast<std::size_t>(stage)] = unpack_control(u);
      }
    }
    ocp_nlp_get(config, solver, "cost_value", &candidate.total_cost);
    return candidate;
  }

  static bool validate_candidate(
    const TerminalSolveRequest & request,
    const SyntheticDeckTrajectory & trajectory,
    const TerminalNmpcCandidate & candidate,
    TerminalSolveResult * result,
    std::string * reason)
  {
    const int active_steps = TerminalNmpcSolver::active_horizon_steps(request);
    if (active_steps == 0 || candidate.active_steps != active_steps ||
      trajectory.nodes.size() != static_cast<std::size_t>(active_steps + 1))
    {
      set_reason(reason, "candidate effective horizon differs from validated request");
      return false;
    }
    if (result == nullptr || !std::isfinite(candidate.total_cost) ||
      !std::isfinite(result->kkt_residual_max) || result->kkt_residual_max < 0.0)
    {
      set_reason(reason, "candidate cost/KKT/result is non-finite or invalid");
      return false;
    }

    const auto candidate_initial = pack_augmented(candidate.z.front());
    const auto expected_initial = pack_augmented({request.x0, request.previous_control});
    if (!candidate_initial.allFinite() ||
      (candidate_initial - expected_initial).cwiseAbs().maxCoeff() > kDynamicsDefectTolerance)
    {
      set_reason(reason, "candidate initial x0/control memory differs from request");
      return false;
    }

    result->max_dynamics_defect = 0.0;
    result->minimum_path_margin = std::numeric_limits<double>::infinity();
    result->minimum_terminal_margin = std::numeric_limits<double>::infinity();
    result->quaternion_norm_error = 0.0;
    result->minimum_raw_gap_m = std::numeric_limits<double>::infinity();
    result->negative_raw_gap_count = 0;

    for (int stage = 0; stage <= active_steps; ++stage) {
      const auto & z = candidate.z[static_cast<std::size_t>(stage)];
      if (!TerminalNominalModel::validate_state(z.state, reason) ||
        !TerminalNominalModel::validate_control(z.previous_control, reason) ||
        !control_within_hard_bounds(z.previous_control))
      {
        set_reason(reason, "candidate augmented state/control memory is invalid");
        return false;
      }
      result->quaternion_norm_error = std::max(
        result->quaternion_norm_error,
        std::abs(z.state.orientation_body_frd_to_ned.norm() - 1.0));
    }

    for (int stage = 0; stage < active_steps; ++stage) {
      const auto & z = candidate.z[static_cast<std::size_t>(stage)];
      const auto & u = candidate.u[static_cast<std::size_t>(stage)];
      if (!TerminalNominalModel::validate_control(u, reason) || !control_within_hard_bounds(u)) {
        set_reason(reason, "candidate control violates finite/hard bounds");
        return false;
      }

      TerminalNominalState expected;
      if (!TerminalNominalModel::rk4_step(
          z.state, u, request.parameters, TerminalNominalModel::kNominalDtS,
          &expected, reason))
      {
        return false;
      }
      const auto actual_next =
        TerminalNominalModel::pack_state(candidate.z[static_cast<std::size_t>(stage + 1)].state);
      const auto expected_next = TerminalNominalModel::pack_state(expected);
      const double state_defect = (actual_next - expected_next).cwiseAbs().maxCoeff();
      const double memory_defect =
        (TerminalNominalModel::pack_control(
          candidate.z[static_cast<std::size_t>(stage + 1)].previous_control) -
        TerminalNominalModel::pack_control(u)).cwiseAbs().maxCoeff();
      result->max_dynamics_defect = std::max(
        result->max_dynamics_defect, std::max(state_defect, memory_defect));

      Eigen::Matrix<double, 39, 1> margins;
      if (!TerminalNominalModel::path_margins(
          z.state, z.previous_control, u,
          trajectory.nodes[static_cast<std::size_t>(stage)],
          request.parameters, &margins, reason))
      {
        return false;
      }
      if (!margins.allFinite()) {
        set_reason(reason, "candidate path margins are non-finite");
        return false;
      }
      result->minimum_path_margin = std::min(
        result->minimum_path_margin, margins.minCoeff());

      const auto contact = TerminalNominalModel::contact_output(
        z.state, u, trajectory.nodes[static_cast<std::size_t>(stage)],
        request.parameters, 1.0);
      if (!contact.valid) {
        set_reason(reason, "candidate contact output invalid: " + contact.failure_reason);
        return false;
      }
      for (const auto & support : contact.output.support_points) {
        result->minimum_raw_gap_m =
          std::min(result->minimum_raw_gap_m, support.signed_gap_m);
        if (support.signed_gap_m < 0.0) {
          ++result->negative_raw_gap_count;
        }
      }
    }

    const auto & terminal_z =
      candidate.z[static_cast<std::size_t>(active_steps)];
    Eigen::Matrix<double, 42, 1> terminal_margins;
    if (!TerminalNominalModel::terminal_margins(
        terminal_z.state, terminal_z.previous_control, trajectory.nodes.back(),
        request.parameters, &terminal_margins, reason))
    {
      return false;
    }
    if (!variant_terminal_margin_min(
        terminal_margins, terminal_z.state, trajectory.nodes.back(),
        request.variant, &result->minimum_terminal_margin))
    {
      set_reason(reason, "variant terminal margin validation failed");
      return false;
    }

    const auto terminal_contact = TerminalNominalModel::contact_output(
      terminal_z.state, terminal_z.previous_control, trajectory.nodes.back(),
      request.parameters, 1.0);
    if (!terminal_contact.valid) {
      set_reason(reason, "terminal contact output invalid: " + terminal_contact.failure_reason);
      return false;
    }
    for (const auto & support : terminal_contact.output.support_points) {
      result->minimum_raw_gap_m =
        std::min(result->minimum_raw_gap_m, support.signed_gap_m);
      if (support.signed_gap_m < 0.0) {
        ++result->negative_raw_gap_count;
      }
    }

    if (!std::isfinite(result->max_dynamics_defect) ||
      !std::isfinite(result->minimum_path_margin) ||
      !std::isfinite(result->minimum_terminal_margin) ||
      !std::isfinite(result->quaternion_norm_error) ||
      !std::isfinite(result->minimum_raw_gap_m))
    {
      set_reason(reason, "candidate validation metrics are non-finite");
      return false;
    }
    if (result->kkt_residual_max > kKktTolerance) {
      set_reason(reason, "candidate KKT residual exceeds 1e-7");
      return false;
    }
    if (result->max_dynamics_defect > kDynamicsDefectTolerance) {
      set_reason(reason, "candidate discrete dynamics defect exceeds 1e-8");
      return false;
    }
    if (result->minimum_path_margin < -kMarginTolerance) {
      set_reason(reason, "candidate path margin violates scaled hard constraint");
      return false;
    }
    if (result->minimum_terminal_margin < -kMarginTolerance) {
      set_reason(reason, "candidate terminal margin violates scaled hard constraint");
      return false;
    }
    if (result->quaternion_norm_error > kQuaternionTolerance) {
      set_reason(reason, "candidate quaternion norm error exceeds 1e-8");
      return false;
    }
    if (result->negative_raw_gap_count != 0) {
      set_reason(reason, "candidate contains raw negative support gap");
      return false;
    }
    return true;
  }

  terminal_landing_solver_capsule * capsule_{nullptr};
  int active_steps_{TerminalNominalModel::kNominalHorizonSteps};
  std::unique_ptr<TerminalQpCurvatureGuard> curvature_guard_;
  std::optional<WarmHistory> history_;
  std::array<std::array<double, 54>, 21> submitted_runtime_parameters_{};
};

TerminalNmpcSolver::TerminalNmpcSolver()
: impl_(std::make_unique<Impl>())
{
}

TerminalNmpcSolver::~TerminalNmpcSolver() = default;

TerminalSolveStatus TerminalNmpcSolver::classify_backend_failure(int raw_backend_status)
{
  if (raw_backend_status == ACADOS_MAXITER || raw_backend_status == ACADOS_MINSTEP) {
    return TerminalSolveStatus::kNotConverged;
  }
  return TerminalSolveStatus::kSolverFailure;
}

bool TerminalNmpcSolver::exceeds_offline_development_deadline(double elapsed_s)
{
  return !std::isfinite(elapsed_s) || elapsed_s < 0.0 || elapsed_s > kDevelopmentDeadlineS;
}

const char * TerminalNmpcSolver::status_string(TerminalSolveStatus status)
{
  switch (status) {
    case TerminalSolveStatus::kInvalidInput:
      return "INVALID_INPUT";
    case TerminalSolveStatus::kNotConverged:
      return "NOT_CONVERGED";
    case TerminalSolveStatus::kSolverFailure:
      return "SOLVER_FAILURE";
    case TerminalSolveStatus::kInfeasibleWithCertificate:
      return "INFEASIBLE_WITH_CERTIFICATE";
    case TerminalSolveStatus::kTimeout:
      return "TIMEOUT";
    case TerminalSolveStatus::kRejectedCandidate:
      return "REJECTED_CANDIDATE";
    case TerminalSolveStatus::kValidatedCandidate:
      return "VALIDATED_CANDIDATE";
  }
  return "UNKNOWN";
}

int TerminalNmpcSolver::active_horizon_steps(const TerminalSolveRequest & request)
{
  const bool observed = request.observed_clock_grid && !request.trajectory.known_synthetic &&
    request.trajectory.prediction_contract == TerminalSyntheticDeckTrajectory::kObservedBoundedPredictionContract &&
    contact_observed_grid_start(*request.observed_clock_grid, request.trajectory.source_time_s,
      request.request_time_s, request.initial_node_index);
  if ((request.observed_clock_grid && !observed) || request.initial_node_index < 0 ||
    (request.initial_node_index > 1 && !observed) ||
    (request.initial_node_index != 0 && !request.fixed_terminal_time_s)) {return 0;}
  if (!std::isfinite(request.request_time_s) || request.request_time_s <= 0.0) {return 0;}
  if (!request.fixed_terminal_time_s) {return TerminalNominalModel::kNominalHorizonSteps;}
  const double terminal_time = *request.fixed_terminal_time_s;
  const double remaining = terminal_time - request.request_time_s;
  if (!std::isfinite(terminal_time) || !std::isfinite(remaining) || remaining <= 0.0) {return 0;}
  const double rounded = std::round(remaining / TerminalNominalModel::kNominalDtS);
  if (!std::isfinite(rounded) || rounded < 1.0 ||
    rounded + request.initial_node_index > TerminalNominalModel::kNominalHorizonSteps ||
    std::abs(remaining - rounded * TerminalNominalModel::kNominalDtS) > kRequestTimeToleranceS)
  {
    return 0;
  }
  return static_cast<int>(rounded);
}

bool TerminalNmpcSolver::validate_request(
  const TerminalSolveRequest & request, std::string * reason)
{
  if (request.variant != TerminalNmpcVariant::kFull &&
    request.variant != TerminalNmpcVariant::kCenterRelative &&
    request.variant != TerminalNmpcVariant::kZeroOrderHoldPrediction &&
    request.variant != TerminalNmpcVariant::kNoTerminalAttitude)
  {
    set_reason(reason, "unknown OCP variant");
    return false;
  }
  if (request.request_sequence == 0) {
    set_reason(reason, "request_sequence must be positive");
    return false;
  }
  if (!std::isfinite(request.request_time_s) || request.request_time_s <= 0.0) {
    set_reason(reason, "request_time_s must be positive and finite");
    return false;
  }
  const int active_steps = active_horizon_steps(request);
  if (active_steps == 0) {
    set_reason(reason, "fixed terminal time must be finite and 1..20 frozen 0.05 s intervals ahead");
    return false;
  }
  if (!TerminalNominalModel::validate_state(request.x0, reason) ||
    !TerminalNominalModel::validate_control(request.previous_control, reason) ||
    !control_within_hard_bounds(request.previous_control) ||
    !TerminalNominalModel::validate_parameters(request.parameters, reason))
  {
    if (!control_within_hard_bounds(request.previous_control)) {
      set_reason(reason, "previous_control violates frozen hard bounds");
    }
    return false;
  }
  if (!TerminalSyntheticDeckTrajectory::validate(
      request.trajectory, request.expected_epoch, reason))
  {
    return false;
  }
  const auto first = static_cast<std::size_t>(request.initial_node_index);
  // 原synthetic source age门恰为0.05s；选择未来节点不能只检查原Tc的年龄。
  if (!request.observed_clock_grid && first != 0 && request.request_time_s - request.trajectory.source_time_s >
    TerminalNominalModel::kNominalDtS + kRequestTimeToleranceS)
  {
    set_reason(reason, "selected start exceeds frozen 0.05 s source age");
    return false;
  }
  const double expected_start = first == 0 ? request.trajectory.evaluation_time_s :
    request.trajectory.epoch_origin_s + request.trajectory.node_times_s[first];
  if (!request.observed_clock_grid && std::abs(request.request_time_s - expected_start) >
    kRequestTimeToleranceS)
  {
    set_reason(reason, "request time and selected trajectory start mismatch");
    return false;
  }
  if (request.observed_clock_grid) {
    for (std::size_t k = 0; k < request.trajectory.node_times_s.size(); ++k) {
      if (request.trajectory.node_times_s[k] != static_cast<double>(k) / 20.0) {
        set_reason(reason, "observed suffix differs from original full coarse grid"); return false;
      }
    }
    const double terminal = request.fixed_terminal_time_s.value_or(
      request.trajectory.epoch_origin_s + request.trajectory.node_times_s.back());
    if (!contact_observed_time_covered(
        request.trajectory.source_time_s,
        request.trajectory.node_times_s[first + static_cast<std::size_t>(active_steps)],
        terminal))
    {set_reason(reason, "observed fixed terminal time exceeds original source clock coverage"); return false;}
  }
  if (!request.observed_clock_grid && request.fixed_terminal_time_s && std::abs(
      request.trajectory.epoch_origin_s +
      request.trajectory.node_times_s[first + static_cast<std::size_t>(active_steps)] -
      *request.fixed_terminal_time_s) > kRequestTimeToleranceS)
  {
    set_reason(reason, "fixed terminal time and effective trajectory terminal node mismatch");
    return false;
  }

  Eigen::Matrix<double, 39, 1> initial_margins;
  if (!TerminalNominalModel::path_margins(
      request.x0, request.previous_control, request.previous_control,
      request.trajectory.nodes[first], request.parameters, &initial_margins, reason))
  {
    return false;
  }
  // Initial x0 is fixed by equality. Any already-violated frozen hard path constraint
  // cannot be repaired by the optimizer and is rejected before backend entry.
  if (initial_margins.minCoeff() < 0.0) {
    set_reason(reason, "initial fixed state/control violates frozen hard path geometry/bounds");
    return false;
  }
  return true;
}

TerminalSolveResult TerminalNmpcSolver::validate_candidate_evidence(
  const TerminalSolveRequest & request, const TerminalNmpcCandidate & candidate,
  int raw_status, double kkt_max, double elapsed_s)
{
  TerminalSolveResult result;
  result.active_steps = active_horizon_steps(request);
  result.fixed_terminal_time_s = request.fixed_terminal_time_s;
  result.raw_backend_status = raw_status;
  result.kkt_residual_max = kkt_max;
  result.elapsed_s = elapsed_s;
  if (!validate_request(request, &result.failure_reason)) {
    result.semantic_status = TerminalSolveStatus::kInvalidInput;
  } else if (exceeds_offline_development_deadline(elapsed_s)) {
    result.semantic_status = TerminalSolveStatus::kTimeout;
    result.failure_reason = "offline development deadline invalid or exceeded";
  } else if (raw_status != ACADOS_SUCCESS) {
    result.semantic_status = classify_backend_failure(raw_status);
    result.failure_reason = "raw backend status is not ACADOS_SUCCESS";
  } else if (!Impl::validate_candidate(
      request, effective_trajectory(request), candidate, &result, &result.failure_reason))
  {
    result.semantic_status = TerminalSolveStatus::kRejectedCandidate;
  } else {
    result.semantic_status = TerminalSolveStatus::kValidatedCandidate;
    result.candidate = candidate;
  }
  return result;
}

TerminalSolveResult TerminalNmpcSolver::solve(
  const TerminalSolveRequest & request, bool fixed_step_nominal, TerminalSolveDeadline deadline)
{
  return solve_impl(request, std::nullopt, {}, false, nullptr, false, fixed_step_nominal, deadline);
}

TerminalSolveResult TerminalNmpcSolver::diagnose_once(
  const TerminalSolveRequest & request, TerminalDiagnosticInitialization initialization,
  const std::function<void(const TerminalBackendInitialization &)> & before_backend)
{
  return solve_impl(request, initialization, before_backend);
}

TerminalSolveResult TerminalNmpcSolver::diagnose_curvature_failure(const TerminalSolveRequest & request)
{
  if (!impl_->curvature_guard_->enabled()) {throw std::runtime_error("curvature guard is disabled");}
  return solve_impl(request, std::nullopt, {}, true);
}

bool TerminalNmpcSolver::variant_terminal_margins(
  const TerminalNominalState & state, const TerminalNominalControl & control,
  const TerminalDeckNode & deck, const TerminalNominalParameters & parameters,
  TerminalNmpcVariant variant, Eigen::Matrix<double, 42, 1> * margins, std::string * reason)
{
  if (margins == nullptr || (variant != TerminalNmpcVariant::kFull &&
    variant != TerminalNmpcVariant::kCenterRelative &&
    variant != TerminalNmpcVariant::kZeroOrderHoldPrediction &&
    variant != TerminalNmpcVariant::kNoTerminalAttitude))
  {
    set_reason(reason, "unknown variant or null terminal margin output"); return false;
  }
  Eigen::Matrix<double, 42, 1> result;
  if (!TerminalNominalModel::terminal_margins(state, control, deck, parameters, &result, reason)) {
    return false;
  }
  if (variant == TerminalNmpcVariant::kCenterRelative) {
    result(36) = center_horizontal_terminal_margin(state, deck);
  } else if (variant == TerminalNmpcVariant::kNoTerminalAttitude) {
    result(37) = result(38) = 1.0;
  }
  if (!result.allFinite()) {set_reason(reason, "nonfinite variant terminal margin"); return false;}
  *margins = result; return true;
}

TerminalSolveResult TerminalNmpcSolver::solve_with_lower_bounds(
  const TerminalSolveRequest & request, const TerminalConstraintLowerBounds & lower,
  bool fixed_step_refinement, bool fixed_step_nominal, TerminalSolveDeadline deadline)
{
  const auto valid = [](const auto & row) {
      return std::all_of(row.begin(), row.end(), [](double x) {
        return std::isfinite(x) && x >= 0.0 && x <= 1e12;
      });
    };
  if (!valid(lower.terminal) || !std::all_of(lower.path.begin(), lower.path.end(), valid)) {
    impl_->clear_history();
    TerminalSolveResult result;
    result.semantic_status = TerminalSolveStatus::kInvalidInput;
    result.failure_reason = "constraint lower bounds must be finite and in [0,1e12]";
    return result;
  }
  return solve_impl(
    request, std::nullopt, {}, false, &lower, fixed_step_refinement, fixed_step_nominal, deadline);
}

TerminalSolveResult TerminalNmpcSolver::solve_impl(
  const TerminalSolveRequest & request,
  std::optional<TerminalDiagnosticInitialization> diagnostic_initialization,
  const std::function<void(const TerminalBackendInitialization &)> & before_backend,
  bool inject_curvature_failure,
  const TerminalConstraintLowerBounds * lower,
  bool fixed_step_refinement,
  bool fixed_step_nominal, TerminalSolveDeadline deadline)
{
  const auto request_start = std::chrono::steady_clock::now();
  TerminalSolveResult result;
  const int active_steps = active_horizon_steps(request);
  result.active_steps = active_steps;
  result.fixed_terminal_time_s = request.fixed_terminal_time_s;
  auto update_elapsed = [&]() {
      result.elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - request_start).count();
    };
  const auto reject_if_expired = [&](std::chrono::steady_clock::time_point now) {
      if (!terminal_solve_deadline_reached(deadline, now)) {return false;}
      impl_->clear_history();
      result.candidate.reset();
      result.semantic_status = TerminalSolveStatus::kTimeout;
      result.failure_reason = "delayed adoption wall deadline reached";
      update_elapsed();
      return true;
    };
  if (reject_if_expired(request_start)) {return result;}

  std::string reason;
  if (!validate_request(request, &reason)) {
    result.semantic_status = TerminalSolveStatus::kInvalidInput;
    result.failure_reason = reason;
    impl_->clear_history();
    return result;
  }

  const SyntheticDeckTrajectory trajectory = effective_trajectory(request);
  if (horizontal_reachability_infeasible(request, trajectory, &reason)) {
    result.semantic_status = TerminalSolveStatus::kInfeasibleWithCertificate;
    result.failure_reason = reason;
    impl_->clear_history();
    return result;
  }

  result.warm_start_accepted = impl_->warm_eligible(request, &result.warm_start_reason);
  const bool same_request_primal = lower && impl_->same_request_history(request);
  if (same_request_primal) {result.warm_start_reason = "same-request validated primal re-roll with cold dual";}
  if (diagnostic_initialization == TerminalDiagnosticInitialization::kResetCold) {
    result.warm_start_accepted = false;
    result.warm_start_reason = "diagnostic: identical cold primal after capsule reset";
  } else if (diagnostic_initialization && !result.warm_start_accepted) {
    result.semantic_status = TerminalSolveStatus::kInvalidInput;
    result.failure_reason = "diagnostic warm requires eligible previously validated history";
    impl_->clear_history();
    return result;
  }
  const bool resized_backend = impl_->active_steps_ != active_steps;
  try {
    if (resized_backend ||
      diagnostic_initialization == TerminalDiagnosticInitialization::kFreshShiftedPrimal)
    {
      impl_->recreate_backend(active_steps);
    }
    if (diagnostic_initialization == TerminalDiagnosticInitialization::kFreshShiftedPrimal) {
      result.warm_start_reason =
        "diagnostic: previous validated shifted primal with fresh capsule/clean dual";
    } else if (!result.warm_start_accepted && !resized_backend) {
      impl_->reset_backend();
    }
  } catch (const std::exception & error) {
    result.semantic_status = TerminalSolveStatus::kSolverFailure;
    result.failure_reason = error.what();
    impl_->clear_history();
    return result;
  }
  // 全步nominal仍须原raw/KKT/候选门；收紧仅同请求验证primal许可，每次恢复默认MERIT避免泄漏。
  ocp_nlp_solver_opts_set(terminal_landing_acados_get_nlp_config(impl_->capsule_),
    terminal_landing_acados_get_nlp_opts(impl_->capsule_), "globalization",
    const_cast<char *>(fixed_step_nominal || (fixed_step_refinement && same_request_primal) ? "fixed_step" : "merit_backtracking"));
  if (!impl_->initialize_guess(
      request, result.warm_start_accepted, &reason, same_request_primal) ||
    !impl_->configure_problem(request, trajectory, &reason, lower))
  {
    result.semantic_status = TerminalSolveStatus::kSolverFailure;
    result.failure_reason = reason;
    impl_->clear_history();
    return result;
  }

  auto run_backend = [&](const std::string & initialization,
      const std::string & reset_reason) -> std::optional<int> {
      TerminalBackendAttempt attempt;
      if (lower) {attempt.constraint_lower_bounds = *lower;}
      attempt.active_steps = active_steps;
      attempt.fixed_terminal_time_s = request.fixed_terminal_time_s;
      attempt.cached_linearization.active_steps = active_steps;
      attempt.initialization = initialization;
      attempt.reset_reason = reset_reason;
      attempt.initial = impl_->capture_initialization();
      if (before_backend) {
        before_backend(attempt.initial);
      }
      impl_->curvature_guard_->begin_attempt(inject_curvature_failure);
      const auto start = std::chrono::steady_clock::now();
      // 初始化和诊断采样也消耗同一预算，紧贴实际 backend 入口检查。
      if (reject_if_expired(start)) {return std::nullopt;}
      const int status = terminal_landing_acados_solve(impl_->capsule_);
      const auto stop = std::chrono::steady_clock::now();
      attempt.elapsed_s = std::chrono::duration<double>(stop - start).count();
      attempt.raw_status = status;
      // 先保存真实返回值，后续诊断异常仍能拒绝候选并保留raw证据。
      result.backend_elapsed_s += attempt.elapsed_s;
      result.solver_called = true;
      result.raw_backend_status = status;
      attempt.curvature_guard_enabled = impl_->curvature_guard_->enabled();
      attempt.curvature_guard_failed = impl_->curvature_guard_->failed();
      attempt.curvature_events = impl_->curvature_guard_->events();

      auto * config = terminal_landing_acados_get_nlp_config(impl_->capsule_);
      auto * solver = terminal_landing_acados_get_nlp_solver(impl_->capsule_);
      auto * dims = terminal_landing_acados_get_nlp_dims(impl_->capsule_);
      auto * output = terminal_landing_acados_get_nlp_out(impl_->capsule_);
      auto * input = terminal_landing_acados_get_nlp_in(impl_->capsule_);
      ocp_nlp_get(config, solver, "sqp_iter", &attempt.sqp_iterations);
      // 读取实际 pinned-v0.4.0 typed options；不调用不存在的通用 opts getter，也不写选项。
      const auto * options = static_cast<const ocp_nlp_sqp_opts *>(
        terminal_landing_acados_get_nlp_opts(impl_->capsule_));
      attempt.eval_residual_at_max_iter = options->eval_residual_at_max_iter;
      attempt.configured_max_iterations = options->max_iter;
      const auto * qp_options = static_cast<const ocp_qp_xcond_solver_opts *>(options->nlp_opts->qp_solver_opts);
      attempt.qp_conditional_prediction_correction = static_cast<const ocp_qp_hpipm_opts *>(
        qp_options->qp_solver_opts)->hpipm_opts->cond_pred_corr;
      if (status == ACADOS_SUCCESS) {
        attempt.final_output_iterate_index = attempt.sqp_iterations;
        attempt.cached_residual_iterate_index = attempt.sqp_iterations;
        attempt.residual_iterate_provenance = "SUCCESS: cache and output are the same iterate";
      } else if (status == ACADOS_MAXITER && attempt.sqp_iterations == options->max_iter) {
        attempt.final_output_iterate_index = attempt.sqp_iterations;
        attempt.cached_residual_iterate_index = attempt.sqp_iterations -
          (options->eval_residual_at_max_iter ? 0 : 1);
        attempt.residual_iterate_provenance = options->eval_residual_at_max_iter ?
          "MAXITER: residual evaluated after last update" :
          "MAXITER: last update skipped relinearization; cache belongs to previous iterate";
      } else {
        attempt.residual_iterate_provenance =
          "UNAVAILABLE: early-failure update timing is not inferred from SQP counter";
      }
      const char * residual_names[] = {"res_stat", "res_eq", "res_ineq", "res_comp"};
      for (std::size_t i = 0; i < 4; ++i) {
        ocp_nlp_get(config, solver, residual_names[i], &attempt.residuals[i]);
      }
      result.sqp_iterations = attempt.sqp_iterations;
      const bool finite_residuals = std::all_of(
        attempt.residuals.begin(), attempt.residuals.end(),
        [](double value) {return std::isfinite(value) && value >= 0.0;});
      result.kkt_residual_max = finite_residuals ?
        *std::max_element(attempt.residuals.begin(), attempt.residuals.end()) :
        std::numeric_limits<double>::quiet_NaN();
      ocp_nlp_get(config, solver, "qp_status", &attempt.qp_status);
      ocp_nlp_get(config, solver, "qp_iter", &attempt.qp_iterations);
      int stat_m = 0;
      int stat_n = 0;
      ocp_nlp_get(config, solver, "stat_m", &stat_m);
      ocp_nlp_get(config, solver, "stat_n", &stat_n);
      // v0.4.0 exports column-major [iteration + stat_n fields], not latest API layout.
      const int rows = std::min(stat_m, attempt.sqp_iterations + 1);
      if (stat_n != 7 || rows < 1 || rows > 101) {
        throw std::runtime_error("unexpected fixed acados SQP statistics layout");
      }
      std::vector<double> statistics(static_cast<std::size_t>(rows * (stat_n + 1)));
      ocp_nlp_get(config, solver, "statistics", statistics.data());
      attempt.statistics.resize(static_cast<std::size_t>(rows));
      for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < 8; ++column) {
          attempt.statistics[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] =
            statistics[static_cast<std::size_t>(row + column * rows)];
        }
      }
      attempt.qp_iterations_total = 0;
      for (std::size_t row = 1; row < attempt.statistics.size(); ++row) {
        attempt.qp_iterations_total += static_cast<int>(attempt.statistics[row][6]);
      }
      // 先复制实际 primal/dual 和原始缓存矩阵，后续 cost evaluation 不改变这些证据。
      attempt.final_iterate = impl_->capture_initialization();
      ocp_nlp_memory * memory = nullptr;
      ocp_nlp_get(config, solver, "nlp_mem", &memory);
      for (int stage = 0; stage <= active_steps; ++stage) {
        const auto k = static_cast<std::size_t>(stage);
        const int size = dims->nu[stage] + dims->nx[stage];
        auto & gradient = attempt.cached_linearization.stationarity[k];
        gradient.resize(static_cast<std::size_t>(size));
        blasfeo_unpack_dvec(size, &memory->nlp_res->res_stat[stage], 0, gradient.data(), 1);
        auto & hessian = attempt.cached_linearization.hessian_with_lm[k];
        hessian.resize(static_cast<std::size_t>(size * size));
        blasfeo_unpack_dmat(size, size, &memory->qp_in->RSQrq[stage], 0, 0,
          hessian.data(), size);
        // RSQrq 仅下三角有定义；显式镜像，不读取未定义上三角作为 Hessian。
        for (int column = 0; column < size; ++column) {
          for (int row = 0; row < column; ++row) {
            hessian[static_cast<std::size_t>(row + column * size)] =
              hessian[static_cast<std::size_t>(column + row * size)];
          }
        }
        if (stage < active_steps) {
          auto & a = attempt.cached_linearization.dynamics_a[k];
          auto & b = attempt.cached_linearization.dynamics_b[k];
          a.resize(17U * 17U); b.resize(17U * 4U);
          ocp_nlp_get_at_stage(config, dims, solver, stage, "A", a.data());
          ocp_nlp_get_at_stage(config, dims, solver, stage, "B", b.data());
        }
      }
      // Explicit evaluation is required before cost_value is a reliable final cost.
      // v0.4.0 eval_residuals() alone would only recombine stale gradients: never call it here.
      ocp_nlp_eval_cost(solver, input, output);
      ocp_nlp_get(config, solver, "cost_value", &attempt.evaluated_cost);
      attempt.final_z_min.fill(std::numeric_limits<double>::infinity());
      attempt.final_z_max.fill(-std::numeric_limits<double>::infinity());
      attempt.final_iterate_finite = std::isfinite(attempt.evaluated_cost);
      for (int stage = 0; stage <= active_steps; ++stage) {
        std::array<double, 17> z{};
        ocp_nlp_out_get(config, dims, output, stage, "x", z.data());
        for (std::size_t i = 0; i < z.size(); ++i) {
          attempt.final_iterate_finite = attempt.final_iterate_finite && std::isfinite(z[i]);
          attempt.final_z_min[i] = std::min(attempt.final_z_min[i], z[i]);
          attempt.final_z_max[i] = std::max(attempt.final_z_max[i], z[i]);
        }
        if (stage < active_steps) {
          std::array<double, 4> u{};
          ocp_nlp_out_get(config, dims, output, stage, "u", u.data());
          for (double value : u) {
            attempt.final_iterate_finite = attempt.final_iterate_finite && std::isfinite(value);
          }
        }
      }
      for (const auto & multipliers : attempt.final_iterate.pi) {
        for (double value : multipliers) {
          attempt.final_iterate_finite = attempt.final_iterate_finite && std::isfinite(value);
        }
      }
      for (const auto & multipliers : attempt.final_iterate.lam) {
        for (double value : multipliers) {
          attempt.final_iterate_finite = attempt.final_iterate_finite && std::isfinite(value);
        }
      }
      attempt.cumulative_request_elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - request_start).count();
      // Retain each attempt before any reset; failed iterates themselves are never candidates.
      result.attempts.push_back(std::move(attempt));
      update_elapsed();
      return status;
    };

  const auto checked_run_backend = [&](const std::string & initialization,
      const std::string & reset_reason) -> std::optional<int> {
      const auto reject_exception = [&](const char * detail) {
          impl_->clear_history();
          result.candidate.reset();
          result.semantic_status = TerminalSolveStatus::kSolverFailure;
          update_elapsed();
          // trace分配异常时先清history；错误文本也无法分配时仍返回语义失败。
          try {
            result.failure_reason = "backend or diagnostics exception";
            if (detail != nullptr) {
              result.failure_reason += ": ";
              result.failure_reason += detail;
            }
          } catch (...) {
            result.failure_reason.clear();
          }
        };
      try {
        const auto status = run_backend(initialization, reset_reason);
        // 保留实际 raw 和 attempt 记录，同时禁止超期结果进入重试或候选校验。
        if (status && deadline && reject_if_expired(std::chrono::steady_clock::now())) {
          return std::nullopt;
        }
        return status;
      } catch (const std::exception & error) {
        reject_exception(error.what());
      } catch (...) {
        reject_exception(nullptr);
      }
      return std::nullopt;
    };

  const std::string initial_mode = (fixed_step_nominal ? "FIXED_STEP_NOMINAL_" : std::string{}) + (!result.warm_start_accepted ? "RESET_COLD" :
    (diagnostic_initialization == TerminalDiagnosticInitialization::kFreshShiftedPrimal ?
    "FRESH_SHIFTED_PRIMAL" : (resized_backend ? "RESIZED_SHIFTED_PRIMAL" : "EXISTING_WARM")));
  const auto reject_curvature_failure = [&]() {
      if (!result.attempts.back().curvature_guard_failed) {return false;}
      impl_->clear_history();
      result.candidate.reset();
      result.semantic_status = TerminalSolveStatus::kSolverFailure;
      update_elapsed();
      try {
        result.failure_reason = "curvature guard callback failed; backend raw status retained, no candidate";
      } catch (...) {
        result.failure_reason.clear();
      }
      return true;
    };
  const auto initial_status = checked_run_backend(same_request_primal ?
    (fixed_step_refinement ? "FIXED_STEP_SAME_REQUEST_VALIDATED_PRIMAL_COLD_DUAL" : "SAME_REQUEST_VALIDATED_PRIMAL_COLD_DUAL") : initial_mode, result.warm_start_reason);
  if (!initial_status) {return result;}
  int raw_status = *initial_status;
  if (reject_curvature_failure()) {return result;}
  if (!diagnostic_initialization && result.warm_start_accepted &&
    raw_status != ACADOS_SUCCESS && !exceeds_offline_development_deadline(result.elapsed_s))
  {
    result.warm_attempt_raw_backend_status = raw_status;
    result.warm_start_accepted = false;
    result.warm_start_reason +=
      "; warm backend non-success -> cleared backend history and cold re-solved same request";
    try {
      impl_->reset_backend();
    } catch (const std::exception & error) {
      result.semantic_status = TerminalSolveStatus::kSolverFailure;
      result.failure_reason = error.what();
      impl_->clear_history();
      return result;
    }
    if (!impl_->initialize_guess(request, false, &reason) ||
      !impl_->configure_problem(request, trajectory, &reason, lower))
    {
      result.semantic_status = TerminalSolveStatus::kSolverFailure;
      result.failure_reason = reason;
      impl_->clear_history();
      return result;
    }
    const auto cold_status =
      checked_run_backend(fixed_step_nominal ? "FIXED_STEP_NOMINAL_RESET_COLD" : "RESET_COLD", "warm non-success: cleared primal/dual/QP memory");
    if (!cold_status) {return result;}
    raw_status = *cold_status;
    if (reject_curvature_failure()) {return result;}
  }

  if (!diagnostic_initialization && fixed_step_nominal && !same_request_primal &&
    !result.warm_start_accepted && raw_status == ACADOS_QP_FAILURE && active_steps >= 2 &&
    !exceeds_offline_development_deadline(result.elapsed_s))
  {
    // 首QP失败尚无可验证primal；有界一次清全部记忆并由同请求生成制动冷初值。
    impl_->clear_history();
    try {impl_->reset_backend();}
    catch (const std::exception & error) {
      result.semantic_status = TerminalSolveStatus::kSolverFailure; result.failure_reason = error.what(); update_elapsed(); return result;
    }
    if (!impl_->initialize_guess(request, false, &reason, false, true) ||
      !impl_->configure_problem(request, trajectory, &reason, lower))
    {
      result.semantic_status = TerminalSolveStatus::kSolverFailure; result.failure_reason = reason; update_elapsed(); return result;
    }
    const auto braking_status = checked_run_backend("FIXED_STEP_NOMINAL_RESET_BRAKING_COLD",
      "cold QP failure: cleared primal/dual/QP; same-request bounded braking rollout, no failed iterate");
    if (!braking_status) {return result;}
    raw_status = *braking_status;
    if (reject_curvature_failure()) {return result;}
  }

  if (exceeds_offline_development_deadline(result.elapsed_s)) {
    result.semantic_status = TerminalSolveStatus::kTimeout;
    result.failure_reason = "solve attempts exceeded 1.0 s offline development deadline";
    impl_->clear_history();
    return result;
  }

  if (raw_status != ACADOS_SUCCESS) {
    result.semantic_status = classify_backend_failure(raw_status);
    result.failure_reason =
      "acados returned non-success status; no infeasibility claim is inferred from raw status";
    impl_->clear_history();
    return result;
  }

  TerminalNmpcCandidate candidate = impl_->extract_candidate();
  if (!impl_->validate_candidate(request, trajectory, candidate, &result, &reason)) {
    result.semantic_status = TerminalSolveStatus::kRejectedCandidate;
    result.failure_reason = reason;
    impl_->clear_history();
    return result;
  }

  if (lower) {
    bool accepted = true;
    for (int k = 0; k < active_steps; ++k) {
      Eigen::Matrix<double, 39, 1> h;
      accepted = accepted && TerminalNominalModel::path_margins(candidate.z[k].state,
        candidate.z[k].previous_control, candidate.u[k], trajectory.nodes[k], request.parameters, &h);
      for (int j = 0; j < 39 && accepted; ++j) {accepted = h[j] >= lower->path[k][j] - kMarginTolerance;}
    }
    Eigen::Matrix<double, 42, 1> h;
    accepted = accepted && variant_terminal_margins(candidate.z[active_steps].state,
      candidate.z[active_steps].previous_control, trajectory.nodes.back(), request.parameters, request.variant, &h);
    for (int j = 0; j < 42 && accepted; ++j) {accepted = h[j] >= lower->terminal[j] - kMarginTolerance;}
    if (!accepted) {
      result.semantic_status = TerminalSolveStatus::kRejectedCandidate;
      result.failure_reason = "candidate violates reserved constraint lower bounds";
      impl_->clear_history();
      return result;
    }
  }

  update_elapsed();
  if (exceeds_offline_development_deadline(result.elapsed_s)) {
    result.semantic_status = TerminalSolveStatus::kTimeout;
    result.failure_reason = "request including candidate validation exceeded offline deadline";
    impl_->clear_history();
    return result;
  }
  result.semantic_status = TerminalSolveStatus::kValidatedCandidate;
  result.candidate = candidate;
  result.failure_reason.clear();

  Impl::WarmHistory history;
  history.request = request;
  history.candidate = candidate;
  history.parameters = request.parameters;
  history.variant = request.variant;
  history.epoch = request.expected_epoch;
  history.request_sequence = request.request_sequence;
  history.request_time_s = request.request_time_s;
  history.epoch_origin_s = request.trajectory.epoch_origin_s;
  history.fixed_terminal_time_s = request.fixed_terminal_time_s;
  history.provenance = request.trajectory.provenance;
  history.prediction_contract = request.trajectory.prediction_contract;
  impl_->history_ = std::move(history);
  if (deadline) {reject_if_expired(std::chrono::steady_clock::now());}
  return result;
}

void TerminalNmpcSolver::reset()
{
  impl_->clear_history();
  impl_->reset_backend();
}

}  // namespace aruco_precision_landing_cpp
