// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <dlfcn.h>
#include <unistd.h>
#include <openssl/sha.h>
#include <nlohmann/json.hpp>

#include "acados_solver_terminal_landing.h"
#include "aruco_precision_landing_cpp/contact_window_task.hpp"
#include "contact_postcapture_evaluator.hpp"
#include "runtime_control_ownership_test_fixture.hpp"
#include "terminal_nmpc_snapshot.hpp"
#include "window_safety.hpp"

namespace aruco_precision_landing_cpp
{
namespace
{
using Json = nlohmann::json;
using Model = TerminalNominalModel;
using Plant = TerminalContinuousPlant;
using Contact = ContactPostcaptureEvaluator;
using TaskState = ContactWindowState;
constexpr double tick_s = Model::kNominalDtS;
constexpr double step_s = .005;
constexpr double maximum_wait_s = .5;
constexpr int maximum_wait_ticks = 10;
constexpr double supported_epoch_origin_s = 1000.;
static_assert(maximum_wait_ticks * tick_s == maximum_wait_s);
constexpr double tolerance = ContactCandidateRollout::kNumericalAllowance;

void require(bool ok, const char * reason)
{
  if (!ok) {throw std::invalid_argument(reason);}
}

std::string sha256(const std::string & value)
{
  unsigned char bytes[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(value.data()), value.size(), bytes);
  std::ostringstream out;
  for (const auto byte : bytes) {
    out << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
  }
  return out.str();
}

template<typename T> Json vector_json(const Eigen::MatrixBase<T> & value)
{
  Json out = Json::array();
  for (Eigen::Index i = 0; i < value.size(); ++i) {out.push_back(value(i));}
  return out;
}

template<int N> Eigen::Matrix<double, N, 1> vector_input(const Json & data)
{
  require(data.is_array() && data.size() == N, "wrong vector dimension");
  Eigen::Matrix<double, N, 1> value;
  for (int i = 0; i < N; ++i) {value(i) = data.at(i).get<double>();}
  require(value.allFinite(), "nonfinite vector");
  return value;
}

double number(const Json & j, const char * field)
{
  const double value = j.at(field).get<double>();
  require(std::isfinite(value), "nonfinite number");
  return value;
}

Eigen::Quaterniond quaternion(const Json & data)
{
  const auto q = vector_input<4>(data);
  require(std::abs(q.norm()-1.) <= 1e-8, "invalid Hamilton quaternion");
  return Eigen::Quaterniond(q(0), q(1), q(2), q(3));
}

Json state_json(const PostcaptureState & state)
{
  const auto & x = state.physical;
  const auto & q = x.orientation_body_frd_to_ned;
  return {{"p_com_ned_m", vector_json(x.position_com_ned_m)},
    {"v_com_ned_mps", vector_json(x.velocity_com_ned_mps)},
    {"quaternion_wxyz", {q.w(), q.x(), q.y(), q.z()}},
    {"omega_body_frd_radps", vector_json(state.omega_body_radps)}};
}

bool qualified(const Json & forecast, double now, double tc)
{
  return forecast.at("source") == "KNOWN_MOTION_SYNTHETIC" &&
    forecast.at("uncertainty") == "UNCALIBRATED_KNOWN_ANALYTIC" &&
    number(forecast, "issued_at") == now && number(forecast, "available_at") == now &&
    number(forecast, "valid_from") == now &&
    number(forecast, "valid_to") >= now + 1. && tc <= now + 1. &&
    forecast.at("sequence") == 1;
}

std::string session_nonce()
{
  std::random_device random;
  std::ostringstream out;
  for (int i=0; i<4; ++i) {out << random() << ':';}
  return out.str();
}

double minimum(const std::array<double, 39> & values)
{
  return *std::min_element(values.begin(), values.end());
}

class Episode
{
public:
  Episode(const Json & j, const std::string & library_hash)
  : scenario_fingerprint_(sha256(j.dump())), fingerprint_(sha256(scenario_fingerprint_ + library_hash))
  {
    require(j.at("schema_version") == 1 && j.at("aircraft_frame") == "COM_NED_BODY_FRD" &&
      j.at("configuration_id") == "synthetic_development_v1", "unsupported schema/frame/configuration");
    id_ = j.at("episode_id").get<std::string>();
    require(!id_.empty() && id_.size() <= 128, "invalid episode identity");
    c_.epoch = j.at("epoch").get<std::uint64_t>();
    c_.epoch_origin_s = number(j, "epoch_origin_s");
    deadline_ = number(j, "mission_deadline_abs_s");
    tc_ = number(j, "precontact_terminal_time_abs_s");
    require(c_.epoch > 0 && c_.epoch_origin_s > .02 && c_.epoch_origin_s < 1e7 &&
      number(j, "decision_time_abs_s") == now() &&
      tc_ > now() && tc_ <= now()+1. && deadline_ >= tc_ && deadline_ <= now()+2. &&
      now()+std::round((tc_-now())/tick_s)*tick_s == tc_ &&
      now()+std::round((deadline_-now())/tick_s)*tick_s == deadline_, "invalid episode grid/deadline");
    const auto & scene = j.at("scene");
    require(scene.at("id") == "analytic_heave_roll" && scene.at("seed") == 0 &&
      scene.at("contact") == Json({4000.,35.,.5,.005,.04}) &&
      scene.at("plant_step_s") == step_s && scene.at("planning_step_s") == tick_s &&
      scene.at("quiet_targets_s") == Json({.1,1.}), "unsupported synthetic scene configuration");
    c_.name = "KNOWN_MOTION_SYNTHETIC_" + scene.at("id").get<std::string>();
    c_.model = Model::synthetic_development_parameters();
    c_.model.r_dc_deck_m = vector_input<3>(j.at("target_offset_deck_m"));
    require(Model::validate_parameters(c_.model) && c_.model.r_dc_deck_m.z() == 0.,
      "invalid material target offset");
    c_.variant = TerminalNmpcVariant::kFull;
    c_.deck.motion = TerminalSyntheticDeckMotion::kCombined;
    const auto heave = vector_input<3>(scene.at("heave"));
    const auto roll = vector_input<3>(scene.at("roll"));
    require(std::abs(heave(0)) <= .01 && std::abs(roll(0)) <= .026179938779914945 &&
      heave(1) >= 0 && heave(1) <= .5 && roll(1) >= 0 && roll(1) <= .45,
      "outside declared analytic motion domain");
    c_.deck.heave_amplitude_m = heave(0);
    c_.deck.heave_angular_frequency_radps = heave(1);
    c_.deck.heave_phase_rad = heave(2);
    c_.deck.roll_amplitude_rad = roll(0);
    c_.deck.roll_angular_frequency_radps = roll(1);
    c_.deck.roll_phase_rad = roll(2);
    const auto & aircraft = j.at("aircraft");
    state_.physical.position_com_ned_m = vector_input<3>(aircraft.at("p_com_ned_m"));
    state_.physical.velocity_com_ned_mps = vector_input<3>(aircraft.at("v_com_ned_mps"));
    state_.physical.orientation_body_frd_to_ned = quaternion(aircraft.at("quaternion_wxyz"));
    state_.omega_body_radps = vector_input<3>(aircraft.at("omega_body_frd_radps"));
    require(Model::validate_state(state_.physical), "invalid COM state");
    const auto & control = j.at("previous_control");
    const auto u = vector_input<4>(control.at("value"));
    adoption_time_ = number(control, "adoption_time_abs_s");
    adoption_id_ = control.at("identity").get<std::string>();
    require(control.at("epoch") == c_.epoch && control.at("source") == "SYNTHETIC_APPROACH" &&
      !adoption_id_.empty() && adoption_time_ >= now()-.05 && adoption_time_ < now() &&
      u(0) >= 0 && u(0) <= 30 && u.tail<3>().cwiseAbs().maxCoeff() <= 1.5,
      "invalid actual previous command identity or box");
    previous_ = {u(0), u.tail<3>()};
    require((state_.omega_body_radps-previous_.body_rate_sp_frd_radps).norm() <= tolerance,
      "initial rate inconsistent with ideal-rate plant");
    const auto & ref = j.at("reference");
    const double ref_time = number(ref, "sample_time_abs_s");
    require(ref.at("source") == "SYNTHETIC_INDEPENDENT_REFERENCE" &&
      ref.at("epoch") == c_.epoch && ref_time <= adoption_time_ &&
      adoption_time_-ref_time <= .02, "invalid independent reference");
    reference_q_ = quaternion(ref.at("quaternion_wxyz"));
    adoption_reference_ = reference_q_;
    require(owner_.start_approach(clock(adoption_time_-.002)), "synthetic owner start rejected");
    refresh(adoption_time_-.001, true);
    freeze(adoption_time_, ref_time);
    task_ = std::make_unique<ContactWindowTask>(c_.epoch,
      ContactWindowPolicy{2,maximum_wait_s,.8,deadline_,30,
        "explicit_synthetic_ideal_thrust_scale_not_PX4_calibration"});
  }

  Json query()
  {
    if (terminal_) {return *terminal_;}
    if (query_) {return *query_;}
    const auto time = now();
    const auto in = input();
    double elapsed = 0.;
    bool feasible = false;
    Json margins = nullptr;
    Json raw_backend_status = nullptr;
    std::string solver_failure;
    std::string reason = "no future precontact grid point";
    if (time < tc_ && time < deadline_) {
      ContactTerminalCandidate preview(c_.epoch);
      auto request = in.forecast;
      request.initial.expected_generation = preview.generation();
      request.request.fixed_terminal_time_s = tc_;
      request.terminal_interval_begin_s = tc_;
      request.points.erase(std::remove_if(request.points.begin(), request.points.end(),
        [&](const auto & p) {return p.time_s > tc_;}), request.points.end());
      const auto result = preview.evaluate(request);
      elapsed = result.elapsed_s;
      reason = result.reason;
      if (const auto & diagnostics = preview.diagnostics()) {
        solver_failure = diagnostics->failure_reason;
        if (diagnostics->raw_backend_status) {raw_backend_status = *diagnostics->raw_backend_status;}
      }
      const auto * witness = result.status == ContactTerminalStatus::kBound ?
        preview.view({request.initial,tc_,request.thrust_error_n,request.rate_error_radps,
          request.request.request_sequence}) : nullptr;
      if (witness) {
        feasible = true;
        const auto & solution = *witness->solve.candidate;
        TerminalContinuousEvaluation metric;
        if (Plant::evaluate(solution.z[solution.active_steps].state,
          solution.u[solution.active_steps-1], solution.u[solution.active_steps-1],
          c_.model, c_.deck, tc_-c_.epoch_origin_s, &metric))
        {
          margins = {{"gap_m",metric.gap_m},{"vn_mps",metric.normal_speed_mps},
            {"vt_mps",metric.tangential_speed_mps},
            {"path_lower",vector_json(witness->rollout.coverage.path_lower)},
            {"terminal_lower",vector_json(witness->rollout.coverage.terminal_lower)}};
        }
      }
    }
    hold_ = (time < tc_ && now_at(cycle_+1) <= deadline_ && cycle_ < maximum_wait_ticks) ? advance(previous_) : std::nullopt;
    const bool commit = (task_->state() == TaskState::COMMIT || (pending_ && feasible && cycle_ < maximum_wait_ticks && hold_));
    const bool wait = task_->state() == TaskState::WAIT && hold_.has_value();
    if (!wait && !(commit && feasible)) {
      const std::string stop = time >= tc_ ? "fixed precontact candidate expired" :
        "no safe supported action";
      task_->abort(stop,owner_,clock(time));
      auto & out = finish("ABORT",stop,Json::array());
      out["candidate_reason"] = reason;
      out["candidate_raw_backend_status"] = raw_backend_status;
      out["candidate_solver_failure"] = solver_failure;
      return out;
    }
    const auto & deck = in.forecast.request.trajectory.nodes.front();
    const auto & r = c_.model.r_dc_deck_m;
    query_ = Json{{"status","QUERY"},{"schema_version",1},{"episode_id",id_},
      {"configuration_fingerprint",fingerprint_},{"decision_time_abs_s",time},
      {"forecast_sequence",cycle_+1},{"forecast_source","KNOWN_MOTION_SYNTHETIC"},
      {"forecast_issued_at",time},{"forecast_available_at",time},
      {"forecast_valid_to",time+1.},{"uncertainty","UNCALIBRATED_KNOWN_ANALYTIC"},
      {"query_id",sha256(fingerprint_ + ":" + nonce_ + ":" + std::to_string(cycle_))},
      {"mission_deadline_abs_s",deadline_},{"candidate_id",id_ + ":fixed_tc"},
      {"terminal_time_domain",{tc_,tc_}},{"precontact_terminal_time_abs_s",tc_},
      {"nominal_touchdown_time_abs_s",nullptr},{"touchdown_window_abs_s",nullptr},
      {"window_status","PHYSICAL_TOUCHDOWN_WINDOW_NOT_YET_AVAILABLE"},
      {"candidate_feasible",feasible},{"commit_ready",commit},{"commit_feasible",commit && feasible},
      {"wait_feasible",wait},{"candidate_reason",reason},{"candidate_solver_wall_s",elapsed},
      {"candidate_raw_backend_status",raw_backend_status},{"candidate_solver_failure",solver_failure},
      {"commit_reason",commit ? (feasible ? "requires actual task/owner adoption" : reason) :
        "needs distinct-tick confirmation"},
      {"wait_reason",wait ? "qualified independent held-command preview" : "phase/deadline or independent margin"},
      {"supported_stages",{"PRECONTACT","SYNTHETIC_DYNAMIC_CAPTURE"}},
      {"predicted_terminal_metrics",margins},{"material",{
        {"normal_ned",vector_json(deck.orientation_deck_up_to_ned * Eigen::Vector3d::UnitZ())},
        {"p_ned_m",vector_json(deck.position_ned_m + deck.orientation_deck_up_to_ned * r)},
        {"v_ned_mps",vector_json(deck.velocity_ned_mps +
          deck.orientation_deck_up_to_ned * deck.angular_velocity_deck_radps.cross(r))}}}};
    return *query_;
  }

  Json query(const Json & j)
  {
    if (!matches_identity(j)) {return {{"status","STALE_QUERY"}};}
    return query();
  }

  Json execute(const Json & j)
  {
    if (!matches_identity(j)) {return {{"status","STALE_QUERY"}};}
    if (terminal_) {return *terminal_;}
    if (!query_ || j.at("query_id") != query_->at("query_id")) {
      return {{"status","STALE_QUERY"}};
    }
    const auto decision = j.at("decision").get<std::string>();
    if (decision != "WAIT" && decision != "COMMIT") {return {{"status","UNSUPPORTED_ACTION"}};}
    const auto q = *query_;
    if (decision == "COMMIT" && !q.at("commit_feasible").get<bool>()) {
      return {{"status","COMMIT_NOT_QUALIFIED"}};
    }
    if (decision == "WAIT" && !q.at("wait_feasible").get<bool>()) {
      return {{"status","WAIT_NOT_QUALIFIED"}};
    }
    query_.reset();
    Json trace = Json::array();
    if (decision == "WAIT") {
      const bool feasible = q.at("candidate_feasible").get<bool>();
      if (pending_ && feasible) {
        // 决策明确为WAIT时，保留一次私有确认，不在本tick运行可能锁窗的状态转换。
        refresh_owner(true);
        if (owner_.state() != RuntimeControlOwnershipState::TERMINAL_READY) {
          return finish("RECOVER","synthetic approach owner unavailable",trace);
        }
        trace.push_back({{"kind","WAIT_PRESERVED_CONFIRMATION"},{"time_s",now()},
          {"applied",vector_json(Model::pack_control(previous_))},
          {"identity",adoption_id_},{"owner_terminal_eligible",owner_.terminal_output_eligible()}});
      } else {
        const auto evaluation = task_tick(feasible, true);
        trace.push_back(task_record(evaluation));
        if (evaluation.state != TaskState::WAIT) {
          return finish(evaluation.state == TaskState::ABORT ? "ABORT" : "RECOVER",evaluation.reason,trace);
        }
        pending_ = evaluation.terminal_time_s == tc_;
      }
      state_.physical = *hold_;
      integrate_reference();
      ++cycle_;
      if (now() >= deadline_ || cycle_ >= maximum_wait_ticks) {
        // 最后一段 WAIT 已实际执行；用新 tick 让原 Task 结算，无新采用或求解。
        const auto exit = task_tick(false);
        trace.push_back(task_record(exit));
        return finish(exit.state == TaskState::ABORT ? "ABORT" : "RECOVER",exit.reason,trace);
      }
      const auto next = query();
      if (terminal_) {
        terminal_->at("trace") = trace;
        return *terminal_;
      }
      return {{"status","WAIT_ADVANCED"},{"decision_time_abs_s",now()},
        {"mission_deadline_abs_s",deadline_},{"actual_state",state_json(state_)},
        {"previous_control",vector_json(Model::pack_control(previous_))},
        {"previous_adopted_s",adoption_time_},{"previous_identity",adoption_id_},
        {"next_query",next},{"trace",trace}};
    }
    while (now() < tc_ && now() < deadline_) {
      const bool approach_tick = owner_.state() == RuntimeControlOwnershipState::TERMINAL_READY;
      const auto evaluation = task_tick(true, approach_tick);
      auto rec = task_record(evaluation);
      if (evaluation.state != TaskState::COMMIT) {
        trace.push_back(rec);
        return finish(evaluation.state == TaskState::ABORT ? "ABORT" : "RECOVER", evaluation.reason, trace);
      }
      if (evaluation.command && evaluation.evidence) {
        const auto & u = *evaluation.command;
        const auto expected = Model::pack_control(evaluation.evidence->solve.candidate->u[0]).eval();
        require(Model::pack_control(u) == expected, "witness mismatch");
        const auto result = advance(u);
        if (!result) {
          trace.push_back(rec);
          task_->abort("independent precontact interval unresolved",owner_,clock(now()));
          return finish("RECOVER","independent precontact interval unresolved",trace);
        }
        adopt(u,"TERMINAL_U0");
        state_.physical = *result;
        rec["applied"] = vector_json(Model::pack_control(u));
        rec["witness_u0"] = vector_json(expected);
      } else if (owner_.state() == RuntimeControlOwnershipState::HANDOVER_REQUESTED) {
        require(owner_.record_request_result({owner_.request_generation(),ControlModeRequestResult::ACCEPTED},
          clock(now()+.001)), "synthetic request receipt rejected");
        const auto result = advance(previous_);
        if (!result) {
          trace.push_back(rec);
          task_->abort("synthetic approach hold unresolved",owner_,clock(now()+.001));
          return finish("RECOVER","synthetic approach hold unresolved",trace);
        }
        state_.physical = *result;
        rec["applied_held_previous"] = vector_json(Model::pack_control(previous_));
      } else {
        trace.push_back(rec);
        return finish("HANDOFF_UNSUPPORTED",evaluation.reason,trace);
      }
      integrate_reference();
      ++cycle_;
      rec["actual_after"] = state_json(state_);
      trace.push_back(rec);
    }
    const auto exit = task_tick(false);
    trace.push_back(task_record(exit));
    if (exit.state == TaskState::ABORT) {return finish("ABORT",exit.reason,trace);}
    TerminalContinuousEvaluation actual;
    if (now() != tc_ || exit.state != TaskState::RECOVER ||
      exit.reason != "fixed contact time exhausted without touchdown qualification" ||
      owner_.terminal_output_eligible() || adoption_time_ != now_at(cycle_-1) ||
      adoption_id_.find("TERMINAL_U0:") != 0 ||
      !Plant::evaluate(state_.physical,previous_,previous_,c_.model,c_.deck,local(),&actual) ||
      minimum(actual.path_margins) < -tolerance ||
      *std::min_element(actual.terminal_margins.begin(),actual.terminal_margins.end()) < -tolerance)
    {
      return finish("HANDOFF_UNSUPPORTED",exit.reason,trace);
    }
    return capture(trace);
  }

private:
  double now_at(int step) const {return c_.epoch_origin_s + step*tick_s;}
  bool matches_identity(const Json & j) const
  {
    // 活动 tick 与封存终态各自使用同一时刻校验和响应。
    const auto episode = j.find("episode_id");
    const auto time = j.find("decision_time_abs_s");
    const auto sequence = j.find("forecast_sequence");
    const auto fingerprint = j.find("configuration_fingerprint");
    const auto end = j.end();
    require(episode == end || episode->is_string(), "episode_id must be a string");
    require(time == end || time->is_number(), "decision_time_abs_s must be a number");
    require(sequence == end || sequence->is_number_integer(), "forecast_sequence must be an integer");
    require(fingerprint == end || fingerprint->is_string(), "configuration_fingerprint must be a string");
    const double effective_time = terminal_ ? terminal_->at("decision_time_abs_s").get<double>() : now();
    const auto effective_sequence = terminal_ ? terminal_->at("forecast_sequence").get<int>() : cycle_+1;
    const double request_time = time == end ? effective_time : number(j, "decision_time_abs_s");
    return (episode == end || *episode == id_) && request_time == effective_time &&
           (sequence == end || *sequence == effective_sequence) &&
           (fingerprint == end || *fingerprint == fingerprint_);
  }

  double now() const {return now_at(cycle_);}
  double local() const {return cycle_*tick_s;}
  RuntimeClock clock(double t) {return {t,c_.epoch,++event_,false};}

  void refresh(double t, bool position)
  {
    using namespace ownership_test;
    auto k = clock(t);
    owner_.observe_vehicle_state({signal(k)},k);
    k = clock(t); owner_.observe_heartbeat(signal(k),k);
    k = clock(t); owner_.observe_recovery_source(signal(k),k);
    k = clock(t); owner_.observe_feedback(ownership_test::feedback(position,k),k);
    if (owner_.state() != RuntimeControlOwnershipState::ABORT) {
      k = clock(t); owner_.set_terminal_ready(readiness(k),k);
    }
  }

  AttitudeSnapshot reference(double t) const
  {
    auto ref = ownership_test::reference(t,c_.epoch);
    ref.quaternion_wxyz = {reference_q_.w(),reference_q_.x(),reference_q_.y(),reference_q_.z()};
    return ref;
  }

  void freeze(double event, double reference_time)
  {
    auto cmd = ownership_test::command(adoption_time_,0,c_.epoch);
    cmd.source_time_s = adoption_time_;
    cmd.normalized_thrust = previous_.collective_thrust_n/30.;
    for (int i=0; i<3; ++i) {cmd.body_rate_frd_rad_s[i] = previous_.body_rate_sp_frd_radps(i);}
    require(owner_.freeze_previous_command(cmd,reference(reference_time),clock(event)),
      "synthetic previous anchor rejected");
  }

  ContactWindowInput input() const
  {
    ContactWindowInput out;
    auto & f = out.forecast;
    f.request = terminal_nmpc_replay::make_request(c_,state_.physical,previous_,cycle_);
    const auto & tr = f.request.trajectory;
    auto & p = f.packet;
    p.clock = ContactPredictionClock::kSynthetic;
    p.position_frame = ContactPredictionFrame::kLocalNed;
    p.epoch = c_.epoch;
    p.sequence = cycle_+1;
    p.prediction_valid = true;
    p.origin_time_s = p.observation_time_s = p.publish_time_s = p.receive_time_s = now();
    p.maximum_observation_age_s = p.maximum_transport_age_s = .25;
    p.artifact_id = tr.provenance;
    p.artifact_sha256 = scenario_fingerprint_;
    p.deck_motion = {5.,2.,3.,1.};
    for (auto & ch : p.channels) {ch = {ContactPredictionScope::kKnownSyntheticDeterministic,1};}
    for (int k=0; k<=200; ++k) {
      const int hold = k == 200 ? 19 : k/10;
      const int sub = k == 200 ? 10 : k%10;
      const double left = c_.epoch_origin_s + tr.node_times_s[hold];
      const double right = c_.epoch_origin_s + tr.node_times_s[hold+1];
      const double t = sub == 10 ? right : left+(right-left)*sub/10;
      const auto d = k%10 == 0 ? tr.nodes[k/10] : deck_at(t-c_.epoch_origin_s);
      ContactPredictionPoint point;
      auto & m = point.mean;
      m.relative_time_s = t-now();
      m.position_ned_m = d.position_ned_m;
      m.velocity_ned_mps = d.velocity_ned_mps;
      m.orientation_deck_to_ned = d.orientation_deck_up_to_ned;
      m.angular_velocity_ned_radps = d.orientation_deck_up_to_ned * d.angular_velocity_deck_radps;
      point.error = {.0001,.0001,.0001,.0001};
      point.required_channels = 15;
      p.points.push_back(point);
      f.points.push_back({t,static_cast<std::size_t>(k)});
    }
    auto & a = f.initial;
    a.clock = p.clock;
    a.epoch = p.epoch;
    a.expected_generation = task_->generation();
    a.source_sequence = p.sequence;
    a.now_s = a.execution_anchor_time_s = a.interval_begin_s = a.interval_end_s = now();
    a.execution.state = state_.physical;
    a.execution.previous_control = a.execution.control = previous_;
    a.execution.parameters = c_.model;
    a.execution.uav_motion = {5,20,3,4};
    a.execution.uav = {.0001,.0001,.0001,.0001};
    f.thrust_error_n = .001;
    f.rate_error_radps = .0001;
    out.reference = reference(now());
    return out;
  }

  TerminalDeckNode deck_at(double t) const
  {
    return TerminalSyntheticDeckTrajectory::generate(c_.deck,t,c_.epoch,c_.epoch_origin_s,c_.name).nodes.front();
  }

  void refresh_owner(bool adopt_approach)
  {
    using Owner = RuntimeControlOwnershipState;
    const bool position = owner_.state() != Owner::HANDOVER_REQUESTED &&
      owner_.state() != Owner::HANDOVER_CONFIRMED && owner_.state() != Owner::TERMINAL_CONTROL;
    refresh(now(),position);
    if (position && owner_.state() == Owner::TERMINAL_READY) {
      // 独立 approach 在已预查可执行的时刻实际重发同值命令，作为随后 handover 的采用锚。
      if (adopt_approach) {adopt(previous_,"SYNTHETIC_APPROACH");}
      const auto q = reference_q_;
      reference_q_ = adoption_reference_;
      freeze(now(),adoption_time_);
      reference_q_ = q;
    }
  }

  ContactWindowEvaluation task_tick(bool offer, bool adopt_approach = false)
  {
    refresh_owner(adopt_approach);
    auto in = input();
    if (offer && now() < tc_) {in.terminal_times_s = {tc_};}
    return task_->evaluate(in,owner_,clock(now()));
  }

  std::optional<TerminalNominalState> advance(const TerminalNominalControl & u) const
  {
    auto x = state_.physical;
    for (int i=0; i<10; ++i) {
      const double t = local()+i*step_s;
      TerminalNominalState next;
      TerminalContinuousEvaluation sample;
      std::array<double,20> bounds;
      if (!Plant::evaluate(x,u,previous_,c_.model,c_.deck,t,&sample) ||
        minimum(sample.path_margins) < -tolerance || !Plant::step(x,u,c_.model,step_s,&next) ||
        !Plant::interval_lower_bounds(x,next,u,c_.model,c_.deck,t,step_s,&bounds) ||
        !window_safety::interval_safe(bounds)) {return std::nullopt;}
      x = next;
    }
    TerminalContinuousEvaluation endpoint;
    if (!Plant::evaluate(x,u,u,c_.model,c_.deck,local()+tick_s,&endpoint) ||
      minimum(endpoint.path_margins) < -tolerance) {return std::nullopt;}
    return x;
  }

  void integrate_reference()
  {
    const auto & w = previous_.body_rate_sp_frd_radps;
    if (w.norm() > 0.) {reference_q_ *= Eigen::Quaterniond(Eigen::AngleAxisd(tick_s*w.norm(),w.normalized()));}
    reference_q_.normalize();
  }

  void adopt(const TerminalNominalControl & u, const char * source)
  {
    previous_ = u;
    adoption_time_ = now();
    adoption_reference_ = reference_q_;
    adoption_id_ = std::string(source) + ":" + std::to_string(cycle_);
    if (!state_.contacted) {state_.omega_body_radps = u.body_rate_sp_frd_radps;}
  }

  Json task_record(const ContactWindowEvaluation & e) const
  {
    Json attempts = Json::array();
    for (const auto & a : e.attempts) {
      Json row{{"status",static_cast<int>(a.evaluation.status)},{"reason",a.evaluation.reason},
        {"request_sequence",a.request_sequence},{"tc",a.terminal_time_s}};
      if (a.diagnostics) {
        const auto & d = *a.diagnostics;
        row["solver_called"] = d.solver_called;
        row["solver_wall_s"] = d.elapsed_s;
        row["n"] = d.active_steps;
        row["raw_backend_status"] = d.raw_backend_status ? Json(*d.raw_backend_status) : Json(nullptr);
        row["solver_failure"] = d.failure_reason;
      }
      attempts.push_back(row);
    }
    TerminalContinuousEvaluation sample;
    Json actual = nullptr;
    if (Plant::evaluate(state_.physical,previous_,previous_,c_.model,c_.deck,local(),&sample)) {
      actual = {{"gap_m",sample.gap_m},{"vn_mps",sample.normal_speed_mps},
        {"vt_mps",sample.tangential_speed_mps}};
    }
    return {{"kind","TASK"},{"time_s",now()},{"task_state",static_cast<int>(e.state)},
      {"reason",e.reason},{"previous_control",vector_json(Model::pack_control(previous_))},
      {"previous_identity",adoption_id_},{"previous_adopted_s",adoption_time_},
      {"owner_terminal_eligible",owner_.terminal_output_eligible()},{"actual_metrics",actual},
      {"task_wall_s",e.elapsed_s},{"attempts",attempts}};
  }

  Json & finish(const char * status, const std::string & reason, const Json & trace,
    std::optional<double> actual_time = std::nullopt)
  {
    query_.reset();
    hold_.reset();
    terminal_ = Json{{"status",status},{"reason",reason},{"schema_version",1},{"episode_id",id_},
      {"configuration_fingerprint",fingerprint_},{"forecast_sequence",cycle_+1},
      {"decision_time_abs_s",actual_time.value_or(now())},
      {"mission_deadline_abs_s",deadline_},{"actual_state",state_json(state_)},
      {"contacted",state_.contacted},{"previous_control",vector_json(Model::pack_control(previous_))},
      {"previous_adopted_s",adoption_time_},{"previous_identity",adoption_id_},
      {"first_contact",nullptr},{"dwell_100ms","NOT_OBSERVED"},{"dwell_1s","NOT_OBSERVED"},
      {"trace",trace}};
    return *terminal_;
  }

  std::optional<TerminalNominalControl> feedback(const TerminalDeckNode & d) const
  {
    const auto & x = state_.physical;
    const auto & q = x.orientation_body_frd_to_ned;
    const auto & qd = d.orientation_deck_up_to_ned;
    const Eigen::Vector3d n = qd * Eigen::Vector3d::UnitZ();
    const double alignment = n.dot(q * -Eigen::Vector3d::UnitZ());
    if (!Model::validate_state(x) || !Model::validate_deck_node(d) ||
      !state_.omega_body_radps.allFinite() || !window_safety::feedback_alignment_safe(alignment)) {
      return std::nullopt;
    }
    double vn = 0.;
    for (const auto & foot : c_.model.support_points_body_m) {
      const Eigen::Vector3d a = foot-c_.model.r_bg_body_m;
      const Eigen::Vector3d rho = qd.conjugate()*(x.position_com_ned_m+q*a-d.position_ned_m);
      if (std::abs(rho.x()) > c_.model.deck_half_length_x_m ||
        std::abs(rho.y()) > c_.model.deck_half_width_y_m) {return std::nullopt;}
      const Eigen::Vector3d projected(rho.x(),rho.y(),0.);
      const Eigen::Vector3d vm = d.velocity_ned_mps + qd*d.angular_velocity_deck_radps.cross(projected);
      vn += n.dot(x.velocity_com_ned_mps+q*state_.omega_body_radps.cross(a)-vm)/4.;
    }
    const auto & m = c_.deck;
    const double w = m.heave_angular_frequency_radps;
    const double az = -m.heave_amplitude_m*w*w*std::sin(w*local()+m.heave_phase_rad);
    const double thrust = (c_.model.mass_kg*n.z()*(az-c_.model.gravity_mps2)-.1-contact_.damping_ns_pm*vn)/alignment;
    const Eigen::AngleAxisd error(q.conjugate()*qd*TerminalSyntheticDeckTrajectory::level_deck_orientation());
    const Eigen::Vector3d rate = q.conjugate()*(qd*d.angular_velocity_deck_radps) +
      error.angle()*error.axis()/contact_.rate_time_constant_s;
    if (!std::isfinite(thrust) || !rate.allFinite()) {return std::nullopt;}
    return window_safety::project(previous_,{thrust,rate});
  }

  Json capture(Json & trace)
  {
    Json first = nullptr, support = nullptr;
    bool rebound = false;
    double last = tc_, longest = 0., max_slip = 0., max_force = 0.;
    Eigen::Vector4d impulse = Eigen::Vector4d::Zero();
    std::optional<double> quiet_since;
    const auto summary = [&](const char * status, const std::string & reason) {
        auto & out = finish(status,reason,trace,last);
        out["first_contact"] = first;
        out["four_foot_support_time_abs_s"] = support;
        out["rebound_sampled"] = first.is_null() ? Json(nullptr) : Json(rebound);
        out["max_loaded_foot_slip_speed_mps"] = first.is_null() ? Json(nullptr) : Json(max_slip);
        out["max_sampled_total_normal_force_model_n"] = first.is_null() ? Json(nullptr) : Json(max_force);
        out["normal_impulse_model_ns_per_foot"] = first.is_null() ? Json(nullptr) : vector_json(impulse);
        out["longest_sampled_quiet_s"] = longest;
        out["dwell_100ms"] = longest+tolerance >= .1 ? "OBSERVED" :
          (!first.is_null() && last-first.at("time_s").get<double>() >= .1 ? "NOT_MET" : "NOT_OBSERVED");
        out["dwell_1s"] = longest+tolerance >= 1. ? "OBSERVED" :
          (!first.is_null() && last-first.at("time_s").get<double>() >= 1. ? "NOT_MET" : "NOT_OBSERVED");
        return out;
      };
    while (now() < deadline_) {
      const auto u = feedback(deck_at(local()));
      if (!u) {return summary("RECOVER","dynamic capture feedback invalid");}
      const auto old = previous_;
      const auto predecessor = adoption_id_;
      adopt(*u,"SYNTHETIC_CAPTURE");
      trace.push_back({{"kind","CAPTURE_ADOPTION"},{"time_s",now()},
        {"previous_identity",predecessor},{"identity",adoption_id_},
        {"previous",vector_json(Model::pack_control(old))},
        {"applied",vector_json(Model::pack_control(*u))}});
      for (int i=0; i<10; ++i) {
        const double t = local()+i*step_s;
        PostcaptureStep step;
        if (!Contact::step(state_,*u,old,c_.model,contact_,c_.deck,t,step_s,&step)) {
          // 失败步未采用；trial及候选事件只作为诊断，终态仍是最后已接受状态。
          const bool has_trial = step.failure == "PRECONTACT_INTEGRAL_FAILURE" ||
            (Contact::pack(step.next).array() != Contact::pack(state_).array()).any();
          const Json event = step.first_contact ? Json{{"time_s",c_.epoch_origin_s+step.event_time_s},
            {"foot_index",step.event_foot},{"state",state_json(step.event_state)}} : Json(nullptr);
          trace.push_back({{"kind","CAPTURE_INTEGRATION_FAILURE"},{"time_s",last},
            {"attempted_end_s",i == 9 ? now_at(cycle_+1) : now()+(i+1)*step_s},
            {"failure",step.failure},{"trial",has_trial ? state_json(step.next) : Json(nullptr)},
            {"event",event},{"post_dt",step.post_dt.empty() ? Json(nullptr) : Json(step.post_dt)},
            {"internal_rejected",step.internal_rejected},
            {"max_local_ratio",step.post_dt.empty() ? Json(nullptr) : Json(step.max_local_ratio)}});
          return summary("RECOVER",step.failure);
        }
        state_ = step.next;
        last = i == 9 ? now_at(cycle_+1) : now()+(i+1)*step_s;
        impulse += step.integrals.head<4>();
        if (step.first_contact) {
          first = {{"time_s",c_.epoch_origin_s+step.event_time_s},{"foot_index",step.event_foot},
            {"vn_mps",nullptr},{"vt_mps",nullptr},{"left_state",state_json(step.event_state)}};
          PostcaptureEvaluation left;
          if (!Contact::evaluate(step.event_state,*u,old,c_.model,contact_,c_.deck,step.event_time_s,&left)) {
            return summary("RECOVER","event left-state evaluation failed");
          }
          first["vn_mps"] = left.relative_velocity.at(step.event_foot).z();
          first["vt_mps"] = left.relative_velocity.at(step.event_foot).head<2>().norm();
        }
        PostcaptureEvaluation sample;
        if (!Contact::evaluate(state_,*u,old,c_.model,contact_,c_.deck,t+step_s,&sample)) {
          return summary("RECOVER","capture actual endpoint invalid");
        }
        const int loaded = (sample.normal_force_n.array()>0.).count();
        if (loaded == 4 && support.is_null()) {support = last;}
        const auto & g = sample.original.gap_m;
        rebound |= state_.contacted && loaded == 0 && *std::min_element(g.begin(),g.end()) > 1e-7 &&
          *std::max_element(sample.original.normal_speed_mps.begin(),sample.original.normal_speed_mps.end()) > 0.;
        max_force = std::max(max_force,sample.normal_force_n.sum());
        for (int f=0; f<4; ++f) {
          if (sample.normal_force_n(f) > 0.) {
            max_slip = std::max(max_slip,sample.relative_velocity[f].head<2>().norm());
          }
        }
        Json dwell = Json::array();
        for (const auto & p : step.dwell_points) {
          dwell.push_back({p.time_s+c_.epoch_origin_s,p.quiet ? Json(*p.quiet) : Json(nullptr)});
          if (!p.quiet.value_or(false)) {quiet_since.reset();}
          else {
            if (!quiet_since) {quiet_since = p.time_s;}
            longest = std::max(longest,p.time_s-*quiet_since);
          }
        }
        trace.push_back({{"kind","CAPTURE_SAMPLE"},{"time_s",last},{"gap_m",g},
          {"vn_mps",sample.original.normal_speed_mps},{"vt_mps",sample.original.tangential_speed_mps},
          {"loaded_feet",loaded},{"fn_model_n",vector_json(sample.normal_force_n)},
          {"quiet_points",dwell},{"longest_sampled_quiet_s",longest}});
        if (longest+tolerance >= .1) {return summary("SAMPLED_DWELL","100 ms sampled quiet");}
      }
      ++cycle_;
    }
    return summary("TIMEOUT","original mission deadline");
  }

  TerminalOfflineScenarioConfig c_;
  const PostcaptureParameters contact_;
  PostcaptureState state_;
  TerminalNominalControl previous_;
  Eigen::Quaterniond reference_q_, adoption_reference_;
  RuntimeControlOwnershipStateMachine owner_{ownership_test::synthetic_limits()};
  std::unique_ptr<ContactWindowTask> task_;
  std::uint64_t event_{0};
  int cycle_{0};
  double deadline_{0.}, tc_{0.}, adoption_time_{0.};
  std::string id_, adoption_id_;
  std::string scenario_fingerprint_, fingerprint_;
  const std::string nonce_{session_nonce()};
  bool pending_{false};
  std::optional<Json> query_, terminal_;
  std::optional<TerminalNominalState> hold_;
};
}  // namespace
}  // namespace aruco_precision_landing_cpp

int main(int argc, char ** argv)
{
  using namespace aruco_precision_landing_cpp;
  try {
    require(argc == 3,"usage: contact_window_cli EXPECTED_LIBRARY EXPECTED_SHA256");
    Dl_info info{};
    require(dladdr(reinterpret_cast<const void *>(&terminal_landing_acados_solve),&info),
      "solver symbol load unresolved");
    const auto loaded = std::filesystem::canonical(info.dli_fname);
    require(loaded == std::filesystem::canonical(argv[1]),"incorrect loaded solver library");
    std::ifstream file(loaded,std::ios::binary);
    std::ostringstream content;
    content << file.rdbuf();
    const auto digest = sha256(content.str());
    require(file && digest == argv[2],"loaded library SHA mismatch");
    // 保存协议的输出描述符；acados 的 printf 和 C++ stdout 都走 stderr。
    const int protocol_fd = dup(STDOUT_FILENO);
    require(protocol_fd >= 0,"cannot duplicate protocol stdout");
    std::unique_ptr<FILE,decltype(&fclose)> protocol(fdopen(protocol_fd,"w"),&fclose);
    if (!protocol) {close(protocol_fd);}
    require(protocol && dup2(STDERR_FILENO,STDOUT_FILENO) >= 0,"cannot redirect backend stdout");
    std::unique_ptr<Episode> episode;
    std::string line;
    int count = 0;
    while (count++ < 128 && std::getline(std::cin,line)) {
      Json out;
      try {
        require(line.size() <= 32768,"JSONL record too large");
        const auto j = Json::parse(line);
        if (j.at("action") == "init" && !episode) {
          if (!qualified(j.at("forecast"),number(j,"decision_time_abs_s"),
            number(j,"precontact_terminal_time_abs_s"))) {out = {{"status","NOT_QUALIFIED"}};}
          else if (number(j,"epoch_origin_s") != supported_epoch_origin_s) {
            // 固定绝对时基与原 Task 的 0.5 s 门及 canonical forecast 一致。
            out = {{"status","UNSUPPORTED_TIMEBASE"},{"reason","epoch_origin_s must equal 1000 s"}};
          } else {
            episode = std::make_unique<Episode>(j,digest);
            out = {{"status","INITIALIZED"},{"schema_version",1},{"loaded_library",loaded.string()},
              {"loaded_library_sha256",digest}};
          }
        } else if (j.at("action") == "query" && episode) {out = episode->query(j);}
        else if (j.at("action") == "execute" && episode) {out = episode->execute(j);}
        else {out = {{"status","INVALID_ACTION_OR_STATE"}};}
      } catch (const std::exception & error) {
        out = {{"status","INVALID_INPUT"},{"reason",error.what()}};
      }
      const auto response = out.dump();
      std::cout.flush();
      fflush(stdout);
      require(fprintf(protocol.get(),"%s\n",response.c_str()) >= 0 &&
        fflush(protocol.get()) == 0,"cannot write protocol response");
    }
  } catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
