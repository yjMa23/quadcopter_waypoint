// Deterministic software qualification of the generated landing OCP.
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>
#include "aruco_precision_landing_cpp/terminal_nmpc_solver.hpp"

namespace mpc = aruco_precision_landing_cpp;

/** @brief Solve one static near-contact OCP and return success only for a validated finite candidate. */
int main(int argc, char ** argv)
{
  mpc::TerminalSolveRequest request;
  request.parameters = mpc::TerminalNominalModel::synthetic_development_parameters();
  request.expected_epoch = 1;
  request.request_sequence = 1;
  request.request_time_s = 1000.;
  request.trajectory = mpc::TerminalSyntheticDeckTrajectory::generate(
    {}, 0., request.expected_epoch, request.request_time_s, "static toolchain probe");
  // Place the level proxy 5 mm above the deck in NED, retaining the model COM offset.
  request.x0.position_com_ned_m = request.parameters.r_bg_body_m - request.parameters.r_bc_body_m;
  request.x0.position_com_ned_m.z() -= 0.005;
  request.previous_control.collective_thrust_n = request.parameters.mass_kg * request.parameters.gravity_mps2;
#ifdef MPC_089_PROFILE
  if (argc > 1) {
    if (argc != 2 || std::string(argv[1]) != "--measured-rate") {return 2;}
    request.x0.body_rate_frd_radps = {.04, -.03, .02};
  }
#endif
  mpc::TerminalNmpcSolver solver;
  const auto r = solver.solve(request);
  nlohmann::json evidence{{"solver_called", r.solver_called}, {"raw_status", r.raw_backend_status.value_or(-1)},
    {"semantic_status", solver.status_string(r.semantic_status)}, {"failure_reason", r.failure_reason},
    {"sqp_iterations", r.sqp_iterations}, {"kkt_max", r.kkt_residual_max},
    {"max_dynamics_defect", r.max_dynamics_defect}, {"minimum_path_margin", r.minimum_path_margin},
    {"minimum_terminal_margin", r.minimum_terminal_margin}, {"u0", nullptr}, {"mass_kg", request.parameters.mass_kg},
    {"planning_provenance", request.trajectory.provenance}, {"physics_steps", 0}};
#ifdef MPC_089_PROFILE
  evidence["observed_rate_frd_radps"] = {request.x0.body_rate_frd_radps.x(),
    request.x0.body_rate_frd_radps.y(), request.x0.body_rate_frd_radps.z()};
#endif
  bool valid = false;
  if (r.candidate) {
    const auto u = mpc::TerminalNominalModel::pack_control(r.candidate->u.front());
    evidence["u0"] = {u[0], u[1], u[2], u[3]};
    evidence["objective"] = r.candidate->total_cost;
    valid = u.allFinite() && std::isfinite(r.candidate->total_cost) &&
      r.solver_called && r.raw_backend_status == 0 &&
      r.semantic_status == mpc::TerminalSolveStatus::kValidatedCandidate;
  }
  std::cout << evidence.dump(2) << '\n';
  return valid ? 0 : 1;
}
