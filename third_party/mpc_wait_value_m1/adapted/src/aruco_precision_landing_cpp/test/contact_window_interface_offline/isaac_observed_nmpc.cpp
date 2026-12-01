// SPDX-License-Identifier: Apache-2.0
// Numerical coupling of the matched solver to an externally clocked simulation.
#include "aruco_precision_landing_cpp/terminal_nmpc_solver.hpp"
#include <iostream>
#include <cstdio>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace mpc = aruco_precision_landing_cpp;
using Json = nlohmann::json;

/** @brief Read a finite JSON SI vector with exactly N coordinates. */
template<int N> Eigen::Matrix<double, N, 1> vector(const Json &values)
{
  if (!values.is_array() || values.size() != N) throw std::invalid_argument("vector dimensions");
  Eigen::Matrix<double, N, 1> result;
  for (int i = 0; i < N; ++i) result(i) = values.at(i).get<double>();
  if (!result.allFinite()) throw std::invalid_argument("nonfinite measurement");
  return result;
}

/** @brief Decode float32 wxyz from Isaac, normalizing roundoff in valid unit observations. */
Eigen::Matrix3d rotation(const Json &values)
{
  const auto q = vector<4>(values);
  if (std::abs(q.norm() - 1.) > 1e-5) throw std::invalid_argument("nonunit quaternion");
  return Eigen::Quaterniond(q(0), q(1), q(2), q(3)).normalized().toRotationMatrix();
}

/** @brief Rotate a causal pose forward by dt seconds using only its observed world rate. */
Eigen::Matrix3d predict(const Eigen::Matrix3d &r, const Eigen::Vector3d &w, double dt)
{
  if (w.norm() == 0.) return r;
  return Eigen::AngleAxisd(w.norm() * dt, w.normalized()).toRotationMatrix() * r;
}

/** @brief Build a nominal OCP from one delayed packet and prior adopted input. No plant is integrated. */
mpc::TerminalSolveRequest observation_request(const Json &j)
{
  const auto &o = j.at("observation");
  const int tick = o.at("tick").get<int>();
  const double age = o.at("sensor_age_s").get<double>();
  if (tick < 0 || tick >= 1000 || !std::isfinite(age) || age < -1.e-9 || age > .03 + 1.e-8) {
    throw std::invalid_argument("outside 089 sensor clock or mission budget");
  }
  const Eigen::Matrix3d s = (Eigen::Matrix3d() << 0,1,0, 1,0,0, 0,0,-1).finished();
  const Eigen::Matrix3d d = Eigen::Vector3d(1.,-1.,-1.).asDiagonal();
  const auto &b = o.at("body");
  const auto &deck = o.at("deck");
  const auto rb = rotation(b.at("q"));
  const auto rd = rotation(deck.at("q"));
  const auto wb = vector<3>(b.at("w")), wd = vector<3>(deck.at("w"));
  const auto vb = vector<3>(b.at("v")), vd = vector<3>(deck.at("v"));
  mpc::TerminalSolveRequest req;
  req.parameters = mpc::TerminalNominalModel::synthetic_development_parameters();
  req.parameters.r_dc_deck_m = vector<3>(o.at("target_offset_deck_m"));
  if (!req.parameters.r_dc_deck_m.isApprox(Eigen::Vector3d(.04,-.03,0.), 1.e-7)) {
    throw std::invalid_argument("unexpected 089 deck material target");
  }
  // Root-link and COM coincide in the checked 089 profile. The body changes FLU->FRD,
  // while the deck retains its native up axis and only its world coordinates change.
  req.x0.position_com_ned_m = s * (vector<3>(b.at("p")) + age * vb);
  req.x0.velocity_com_ned_mps = s * vb;
  req.x0.orientation_body_frd_to_ned = Eigen::Quaterniond(s * predict(rb, wb, age) * d).normalized();
  req.x0.body_rate_frd_radps = d * rb.transpose() * wb;
  const auto prior = vector<4>(j.at("previous_control"));
  req.previous_control = {prior(0), prior.tail<3>()};
  // The solver requires positive epoch origins. The offset never changes the
  // episode-relative deadline, forecast age or external physics tick.
  auto &tr = req.trajectory;
  tr.epoch_origin_s = 1.;
  req.expected_epoch = tr.epoch = 1;
  req.request_sequence = tick + 1;
  req.request_time_s = tr.evaluation_time_s = 1. + tick / 100.;
  tr.source_time_s = tr.evaluation_time_s - age;
  tr.prediction_contract = "ISAAC089_CAUSAL_TWIST_NUMERICAL_ONLY";
  tr.provenance = "089 arrived deck-top twist, constant extrapolation";
  for (int i = 0; i <= mpc::TerminalNominalModel::kNominalHorizonSteps; ++i) {
    double t = i * mpc::TerminalNominalModel::kNominalDtS;
    mpc::TerminalDeckNode node;
    node.position_ned_m = s * (vector<3>(deck.at("p")) + (age+t) * vd);
    node.velocity_ned_mps = s * vd;
    node.orientation_deck_up_to_ned = Eigen::Quaterniond(s * predict(rd, wd, age+t)).normalized();
    node.angular_velocity_deck_radps = rd.transpose() * wd;
    tr.nodes.push_back(node);
    tr.node_times_s.push_back(tick / 100. + t);
  }
  return req;
}

/** @brief Process strictly external observed ticks and emit a numerical candidate only after a real solve. */
int main()
{
  // acados writes diagnostics with C printf. Keep stdout exclusively for protocol records.
  std::FILE *wire = fdopen(dup(STDOUT_FILENO), "w");
  if (!wire || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 3;
  const auto reply = [wire](const Json &j) {
    std::fprintf(wire, "%s\n", j.dump().c_str());
    std::fflush(wire);
  };
  mpc::TerminalNmpcSolver solver;
  int last_tick = -1;
  Json last_request, last_response;
  for (std::string line; std::getline(std::cin, line); ) {
    try {
      const Json j = Json::parse(line);
      if (j == last_request) {
        reply(last_response);
        continue;
      }
      if (j.at("op") != "observe") throw std::invalid_argument("unqualified decision action");
      const int tick = j.at("observation").at("tick").get<int>();
      if (last_tick < 0 ? tick != 0 && tick != 1 : tick != last_tick + 5) throw std::invalid_argument("external clock out of order");
      const auto request = observation_request(j);
      const auto result = solver.solve(request);
      Json out{{"protocol","ISAAC089_NUMERICAL_V1"}, {"tick",tick},
        {"commit_legal",nullptr}, {"wait_legal",nullptr},
        {"solver_called",result.solver_called}, {"status",solver.status_string(result.semantic_status)},
        {"reason",result.failure_reason}, {"raw_status",result.raw_backend_status.value_or(-1)},
        {"kkt_max",result.kkt_residual_max}, {"control",nullptr}};
      if (result.candidate && result.semantic_status == mpc::TerminalSolveStatus::kValidatedCandidate &&
          result.raw_backend_status == 0 && result.solver_called) {
        const auto u = mpc::TerminalNominalModel::pack_control(result.candidate->u.front());
        if (!u.allFinite()) throw std::runtime_error("nonfinite solver command");
        out["control"] = {u(0),u(1),u(2),u(3)};
      }
      last_tick = tick;
      last_request = j;
      last_response = out;
      reply(out);
    } catch (const std::exception &e) {
      reply(Json{{"error", e.what()}});
      return 2;
    }
  }
}
