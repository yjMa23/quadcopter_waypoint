// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "terminal_nmpc_snapshot.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace aruco_precision_landing_cpp::terminal_nmpc_replay
{
namespace
{
constexpr const char * kSchema = "terminal-nmpc-exact-request-v1";
constexpr std::uint64_t kMaximumBytes = 16U * 1024U * 1024U;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

class Writer
{
public:
  void word(std::uint64_t value)
  {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
      bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void real(double value)
  {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    word(bits);
  }
  void text(const std::string & value)
  {
    word(value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
  }
  void vector3(const Eigen::Vector3d & value)
  {
    for (int i = 0; i < 3; ++i) {real(value(i));}
  }
  void quaternion(const Eigen::Quaterniond & value)
  {
    real(value.w()); real(value.x()); real(value.y()); real(value.z());
  }
  std::vector<std::uint8_t> bytes;
};

class Reader
{
public:
  explicit Reader(const std::vector<std::uint8_t> & bytes) : bytes_(bytes) {}
  std::uint64_t word()
  {
    if (bytes_.size() - position_ < 8) {throw std::runtime_error("truncated snapshot");}
    std::uint64_t result = 0;
    for (unsigned int shift = 0; shift < 64; shift += 8) {
      result |= static_cast<std::uint64_t>(bytes_[position_++]) << shift;
    }
    return result;
  }
  std::size_t count(std::uint64_t maximum)
  {
    const auto result = word();
    if (result > maximum) {throw std::runtime_error("snapshot length exceeds schema bound");}
    return static_cast<std::size_t>(result);
  }
  double real()
  {
    const auto bits = word();
    double result = 0.0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
  }
  std::string text()
  {
    const auto size = count(65536);
    if (bytes_.size() - position_ < size) {throw std::runtime_error("truncated string");}
    const std::string result(bytes_.begin() + position_, bytes_.begin() + position_ + size);
    position_ += size;
    return result;
  }
  Eigen::Vector3d vector3()
  {
    Eigen::Vector3d value;
    for (int i = 0; i < 3; ++i) {value(i) = real();}
    return value;
  }
  Eigen::Quaterniond quaternion()
  {
    // Read explicitly in order; function-argument evaluation order is not a wire format.
    const double w = real(); const double x = real();
    const double y = real(); const double z = real();
    return Eigen::Quaterniond{w, x, y, z};
  }
  void finish() const
  {
    if (position_ != bytes_.size()) {throw std::runtime_error("trailing snapshot data");}
  }
private:
  const std::vector<std::uint8_t> & bytes_;
  std::size_t position_{0};
};

void put_state(Writer & writer, const TerminalNominalState & state)
{
  writer.vector3(state.position_com_ned_m);
  writer.vector3(state.velocity_com_ned_mps);
  writer.quaternion(state.orientation_body_frd_to_ned);
}
TerminalNominalState get_state(Reader & reader)
{
  TerminalNominalState state;
  state.position_com_ned_m = reader.vector3();
  state.velocity_com_ned_mps = reader.vector3();
  state.orientation_body_frd_to_ned = reader.quaternion();
  return state;
}
void put_control(Writer & writer, const TerminalNominalControl & control)
{
  writer.real(control.collective_thrust_n);
  writer.vector3(control.body_rate_sp_frd_radps);
}
TerminalNominalControl get_control(Reader & reader)
{
  TerminalNominalControl control;
  control.collective_thrust_n = reader.real();
  control.body_rate_sp_frd_radps = reader.vector3();
  return control;
}
void put_parameters(Writer & writer, const TerminalNominalParameters & p)
{
  writer.text(p.evidence); writer.real(p.mass_kg); writer.real(p.gravity_mps2);
  // Preserve all nine actual inertia entries, not only the packed symmetric upper triangle.
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {writer.real(p.inertia_com_body_kgm2(row, column));}
  }
  writer.vector3(p.r_bg_body_m); writer.vector3(p.r_bc_body_m); writer.vector3(p.r_dc_deck_m);
  for (const auto & point : p.support_points_body_m) {writer.vector3(point);}
  writer.real(p.deck_half_length_x_m); writer.real(p.deck_half_width_y_m);
  writer.real(p.restitution); writer.real(p.smooth_positive_epsilon_mps);
}
TerminalNominalParameters get_parameters(Reader & reader)
{
  TerminalNominalParameters p;
  p.evidence = reader.text(); p.mass_kg = reader.real(); p.gravity_mps2 = reader.real();
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {p.inertia_com_body_kgm2(row, column) = reader.real();}
  }
  p.r_bg_body_m = reader.vector3(); p.r_bc_body_m = reader.vector3(); p.r_dc_deck_m = reader.vector3();
  for (auto & point : p.support_points_body_m) {point = reader.vector3();}
  p.deck_half_length_x_m = reader.real(); p.deck_half_width_y_m = reader.real();
  p.restitution = reader.real(); p.smooth_positive_epsilon_mps = reader.real();
  return p;
}
void put_node(Writer & writer, const TerminalDeckNode & d)
{
  writer.vector3(d.position_ned_m); writer.vector3(d.velocity_ned_mps);
  writer.quaternion(d.orientation_deck_up_to_ned);
  writer.vector3(d.angular_velocity_deck_radps);
  writer.vector3(d.desired_contact_position_deck_m);
  writer.vector3(d.desired_contact_velocity_deck_mps);
}
TerminalDeckNode get_node(Reader & reader)
{
  TerminalDeckNode d;
  d.position_ned_m = reader.vector3(); d.velocity_ned_mps = reader.vector3();
  d.orientation_deck_up_to_ned = reader.quaternion();
  d.angular_velocity_deck_radps = reader.vector3();
  d.desired_contact_position_deck_m = reader.vector3();
  d.desired_contact_velocity_deck_mps = reader.vector3();
  return d;
}
void put_request(Writer & writer, const TerminalSolveRequest & request)
{
  if (request.fixed_terminal_time_s || request.initial_node_index != 0) {
    throw std::runtime_error("frozen binary schema cannot encode a fixed-terminal-time or offset request");
  }
  put_state(writer, request.x0); put_control(writer, request.previous_control);
  put_parameters(writer, request.parameters);
  const auto & t = request.trajectory;
  writer.word(t.node_times_s.size());
  for (double value : t.node_times_s) {writer.real(value);}
  writer.word(t.nodes.size());
  for (const auto & node : t.nodes) {put_node(writer, node);}
  writer.word(t.epoch); writer.real(t.epoch_origin_s);
  writer.real(t.source_time_s); writer.real(t.evaluation_time_s);
  writer.text(t.provenance); writer.text(t.prediction_contract); writer.word(t.known_synthetic);
  writer.word(static_cast<std::uint64_t>(request.variant));
  writer.word(request.expected_epoch); writer.word(request.request_sequence);
  writer.real(request.request_time_s);
}
TerminalSolveRequest get_request(Reader & reader)
{
  TerminalSolveRequest request;
  request.x0 = get_state(reader); request.previous_control = get_control(reader);
  request.parameters = get_parameters(reader);
  auto & t = request.trajectory;
  t.node_times_s.resize(reader.count(21));
  for (auto & value : t.node_times_s) {value = reader.real();}
  t.nodes.resize(reader.count(21));
  for (auto & node : t.nodes) {node = get_node(reader);}
  t.epoch = reader.word(); t.epoch_origin_s = reader.real();
  t.source_time_s = reader.real(); t.evaluation_time_s = reader.real();
  t.provenance = reader.text(); t.prediction_contract = reader.text();
  t.known_synthetic = reader.count(1) != 0;
  request.variant = static_cast<TerminalNmpcVariant>(reader.count(3));
  request.expected_epoch = reader.word(); request.request_sequence = reader.word();
  request.request_time_s = reader.real();
  return request;
}
void put_candidate(Writer & writer, const TerminalNmpcCandidate & candidate)
{
  if (candidate.active_steps != TerminalNominalModel::kNominalHorizonSteps) {
    throw std::runtime_error("frozen binary schema cannot encode a non-N20 candidate");
  }
  for (const auto & z : candidate.z) {put_state(writer, z.state); put_control(writer, z.previous_control);}
  for (const auto & u : candidate.u) {put_control(writer, u);}
  writer.real(candidate.total_cost);
}
TerminalNmpcCandidate get_candidate(Reader & reader)
{
  TerminalNmpcCandidate candidate;
  for (auto & z : candidate.z) {z.state = get_state(reader); z.previous_control = get_control(reader);}
  for (auto & u : candidate.u) {u = get_control(reader);}
  candidate.total_cost = reader.real();
  return candidate;
}
void put_initial(Writer & writer, const TerminalBackendInitialization & initial)
{
  if (initial.active_steps != TerminalNominalModel::kNominalHorizonSteps) {
    throw std::runtime_error("frozen binary schema cannot encode a non-N20 initialization");
  }
  for (const auto & row : initial.z) {for (double value : row) {writer.real(value);}}
  for (const auto & row : initial.u) {for (double value : row) {writer.real(value);}}
  for (const auto & row : initial.pi) {
    writer.word(row.size()); for (double value : row) {writer.real(value);}
  }
  for (const auto & row : initial.lam) {
    writer.word(row.size()); for (double value : row) {writer.real(value);}
  }
  for (const auto & row : initial.submitted_runtime_parameters) {
    for (double value : row) {writer.real(value);}
  }
}
TerminalBackendInitialization get_initial(Reader & reader)
{
  TerminalBackendInitialization initial;
  for (auto & row : initial.z) {for (auto & value : row) {value = reader.real();}}
  for (auto & row : initial.u) {for (auto & value : row) {value = reader.real();}}
  for (auto & row : initial.pi) {
    row.resize(reader.count(14)); for (auto & value : row) {value = reader.real();}
  }
  for (auto & row : initial.lam) {
    row.resize(reader.count(256)); for (auto & value : row) {value = reader.real();}
  }
  for (auto & row : initial.submitted_runtime_parameters) {
    for (auto & value : row) {value = reader.real();}
  }
  return initial;
}
std::ofstream new_file(const std::filesystem::path & path, bool binary = false)
{
  if (std::filesystem::exists(path)) {throw std::runtime_error("refusing to overwrite evidence: " + path.string());}
  if (!path.parent_path().empty()) {std::filesystem::create_directories(path.parent_path());}
  std::ofstream stream(path, std::ios::out | (binary ? std::ios::binary : std::ios::openmode(0)));
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream << std::setprecision(std::numeric_limits<double>::max_digits10);
  return stream;
}
void number(std::ostream & stream, double value)
{
  if (std::isfinite(value)) {stream << value;} else {stream << "null";}
}
void text(std::ostream & stream, const std::string & value)
{
  stream << '"';
  for (const unsigned char c : value) {
    if (c == '"' || c == '\\') {stream << '\\' << c;}
    else if (c < 32) {
      const char * hex = "0123456789abcdef";
      stream << "\\u00" << hex[c >> 4] << hex[c & 15];
    } else {stream << c;}
  }
  stream << '"';
}
template<typename Values>
void numbers(std::ostream & stream, const Values & values)
{
  stream << '[';
  bool first = true;
  for (double value : values) {
    if (!first) {stream << ',';} first = false; number(stream, value);
  }
  stream << ']';
}
template<typename Rows>
void matrix(std::ostream & stream, const Rows & rows)
{
  stream << '[';
  bool first = true;
  for (const auto & row : rows) {
    if (!first) {stream << ',';} first = false; numbers(stream, row);
  }
  stream << ']';
}
template<typename Rows>
void matrix_prefix(std::ostream & stream, const Rows & rows, std::size_t count)
{
  if (count > rows.size()) {throw std::runtime_error("JSON active prefix exceeds capacity");}
  stream << '[';
  for (std::size_t i = 0; i < count; ++i) {
    if (i) {stream << ',';} numbers(stream, rows[i]);
  }
  stream << ']';
}
std::size_t active_count(int active_steps)
{
  if (active_steps < 1 || active_steps > TerminalNominalModel::kNominalHorizonSteps) {
    throw std::runtime_error("JSON active horizon is outside 1..20");
  }
  return static_cast<std::size_t>(active_steps);
}
void optional_time(std::ostream & stream, const std::optional<double> & value)
{
  if (value) {number(stream, *value);} else {stream << "null";}
}
void initial_json(std::ostream & stream, const TerminalBackendInitialization & initial)
{
  const auto n = active_count(initial.active_steps);
  // 原N20快照的整对象身份比较保留旧schema；新缩短块显式标明有效N。
  stream << '{';
  if (n != 20) {stream << "\"active_steps\":" << initial.active_steps << ',';}
  stream << "\"z\":"; matrix_prefix(stream, initial.z, n + 1);
  stream << ",\"u\":"; matrix_prefix(stream, initial.u, n);
  stream << ",\"pi\":"; matrix_prefix(stream, initial.pi, n);
  stream << ",\"lam\":"; matrix_prefix(stream, initial.lam, n + 1);
  stream << ",\"submitted_runtime_parameters\":";
  matrix_prefix(stream, initial.submitted_runtime_parameters, n + 1);
  stream << '}';
}
void request_json(std::ostream & stream, const TerminalSolveRequest & request)
{
  const int active_steps = TerminalNmpcSolver::active_horizon_steps(request);
  const auto count = active_count(active_steps) + 1;
  const auto offset = static_cast<std::size_t>(request.initial_node_index);
  if (request.initial_node_index < 0 || request.trajectory.nodes.size() < count + offset ||
    request.trajectory.node_times_s.size() < count + offset) {
    throw std::runtime_error("JSON request is missing its active trajectory prefix");
  }
  stream << '{';
  if (offset != 0) {stream << "\"initial_node_index\":" << offset << ',';}
  if (request.fixed_terminal_time_s) {
    stream << "\"active_steps\":" << active_steps << ",\"fixed_terminal_time_s\":";
    optional_time(stream, request.fixed_terminal_time_s); stream << ',';
  }
  stream << "\"x0\":"; numbers(stream, TerminalNominalModel::pack_state(request.x0));
  stream << ",\"previous_control\":"; numbers(stream, TerminalNominalModel::pack_control(request.previous_control));
  stream << ",\"physical33\":"; numbers(stream, TerminalNominalModel::pack_parameters(request.parameters));
  stream << ",\"evidence\":"; text(stream, request.parameters.evidence);
  stream << ",\"deck_nodes\":[";
  for (std::size_t i = 0; i < count; ++i) {
    if (i) {stream << ',';} numbers(stream, TerminalNominalModel::pack_deck_node(request.trajectory.nodes[i + offset]));
  }
  stream << "],\"node_times_s\":[";
  for (std::size_t i = 0; i < count; ++i) {
    if (i) {stream << ',';} number(stream, request.trajectory.node_times_s[i + offset]);
  }
  stream << ']';
  // 缩短模式另外保留原21节点；滚动N20本身已含完整输入，保持原JSON整对象身份。
  if (request.fixed_terminal_time_s) {
    stream << ",\"input_deck_nodes\":[";
    for (std::size_t i = 0; i < request.trajectory.nodes.size(); ++i) {
      if (i) {stream << ',';} numbers(stream, TerminalNominalModel::pack_deck_node(request.trajectory.nodes[i]));
    }
    stream << "],\"input_node_times_s\":"; numbers(stream, request.trajectory.node_times_s);
  }
  stream << ",\"epoch\":" << request.trajectory.epoch;
  stream << ",\"expected_epoch\":" << request.expected_epoch;
  stream << ",\"request_sequence\":" << request.request_sequence;
  if (request.observed_clock_grid) {
    const auto & grid = *request.observed_clock_grid;
    stream << ",\"observed_clock_grid\":{\"base_time_s\":"; number(stream, grid.base_time_s);
    stream << ",\"source_tick\":" << grid.source_tick << ",\"current_tick\":" << grid.current_tick << '}';
  }
  stream << ",\"epoch_origin_s\":"; number(stream, request.trajectory.epoch_origin_s);
  stream << ",\"source_time_s\":"; number(stream, request.trajectory.source_time_s);
  stream << ",\"evaluation_time_s\":"; number(stream, request.trajectory.evaluation_time_s);
  stream << ",\"request_time_s\":"; number(stream, request.request_time_s);
  stream << ",\"provenance\":"; text(stream, request.trajectory.provenance);
  stream << ",\"prediction_contract\":"; text(stream, request.trajectory.prediction_contract);
  stream << ",\"known_synthetic\":" << (request.trajectory.known_synthetic ? "true" : "false");
  stream << ",\"variant\":" << static_cast<int>(request.variant) << '}';
}
void candidate_json(std::ostream & stream, const TerminalNmpcCandidate & candidate)
{
  const auto n = active_count(candidate.active_steps);
  stream << '{';
  if (n != 20) {stream << "\"active_steps\":" << candidate.active_steps << ',';}
  stream << "\"z\":[";
  for (std::size_t i = 0; i <= n; ++i) {
    if (i) {stream << ',';}
    std::array<double, 14> z{};
    const auto x = TerminalNominalModel::pack_state(candidate.z[i].state);
    const auto a = TerminalNominalModel::pack_control(candidate.z[i].previous_control);
    for (int j = 0; j < 10; ++j) {z[j] = x(j);}
    for (int j = 0; j < 4; ++j) {z[j + 10] = a(j);}
    numbers(stream, z);
  }
  stream << "],\"u\":[";
  for (std::size_t i = 0; i < n; ++i) {
    if (i) {stream << ',';} numbers(stream, TerminalNominalModel::pack_control(candidate.u[i]));
  }
  stream << "],\"cost\":"; number(stream, candidate.total_cost); stream << '}';
}
}  // namespace

std::vector<std::uint8_t> encode(const Snapshot & snapshot)
{
  if (snapshot.prefix_requests.size() != snapshot.prefix_candidates.size()) {
    throw std::runtime_error("snapshot prefix request/candidate size mismatch");
  }
  Writer writer;
  writer.text(kSchema); writer.word(snapshot.prefix_requests.size());
  for (std::size_t i = 0; i < snapshot.prefix_requests.size(); ++i) {
    put_request(writer, snapshot.prefix_requests[i]); put_candidate(writer, snapshot.prefix_candidates[i]);
  }
  put_request(writer, snapshot.request); put_initial(writer, snapshot.initialization);
  return writer.bytes;
}
Snapshot decode(const std::vector<std::uint8_t> & bytes)
{
  if (bytes.size() > kMaximumBytes) {throw std::runtime_error("snapshot too large");}
  Reader reader(bytes);
  if (reader.text() != kSchema) {throw std::runtime_error("unsupported snapshot schema");}
  Snapshot snapshot;
  const auto count = reader.count(20);
  for (std::size_t i = 0; i < count; ++i) {
    snapshot.prefix_requests.push_back(get_request(reader));
    snapshot.prefix_candidates.push_back(get_candidate(reader));
  }
  snapshot.request = get_request(reader); snapshot.initialization = get_initial(reader);
  reader.finish();
  return snapshot;
}
std::vector<std::uint8_t> encode_initialization(const TerminalBackendInitialization & initial)
{
  Writer writer; put_initial(writer, initial); return writer.bytes;
}
std::vector<std::uint8_t> encode_candidate(const TerminalNmpcCandidate & candidate)
{
  Writer writer; put_candidate(writer, candidate); return writer.bytes;
}
std::vector<std::uint8_t> encode_request(const TerminalSolveRequest & request)
{
  Writer writer; put_request(writer, request); return writer.bytes;
}
TerminalSolveRequest frozen_fixed_pair_request()
{
  const auto config = TerminalNmpcClosedLoop::reference_scenario(TerminalOfflineScenarioId::kRollPitch);
  auto request = make_request(config, config.initial_state, config.initial_previous_control, 0);
  request.fixed_terminal_time_s = 1001.0;
  return request;
}

namespace
{
constexpr const char * kFixedPairSchema = "terminal-center-relative-fixed-request-v1";

std::vector<std::uint8_t> fixed_pair_bytes(TerminalSolveRequest request)
{
  const double terminal_time = request.fixed_terminal_time_s.value();
  request.fixed_terminal_time_s.reset();
  Writer writer;
  writer.text(kFixedPairSchema);
  put_request(writer, request);
  writer.real(terminal_time);
  return writer.bytes;
}
}  // namespace

std::vector<std::uint8_t> encode_fixed_pair_request(const TerminalSolveRequest & request)
{
  if (!request.fixed_terminal_time_s || request.observed_clock_grid ||
    request.trajectory.nodes.size() != 21 || request.trajectory.node_times_s.size() != 21 ||
    TerminalNmpcSolver::active_horizon_steps(request) != 20)
  {
    throw std::runtime_error("invalid fixed pair request shape or clock grid");
  }
  // Exact identity checks every physical and trajectory bit, including signed zero.
  auto bytes = fixed_pair_bytes(request);
  if (bytes != fixed_pair_bytes(frozen_fixed_pair_request())) {
    throw std::runtime_error("request differs from the frozen SYN_ROLLPITCH first request");
  }
  return bytes;
}

TerminalSolveRequest decode_fixed_pair_request(const std::vector<std::uint8_t> & bytes)
{
  Reader reader(bytes);
  if (reader.text() != kFixedPairSchema) {
    throw std::runtime_error("invalid fixed pair request schema");
  }
  auto request = get_request(reader);
  request.fixed_terminal_time_s = reader.real();
  reader.finish();
  if (encode_fixed_pair_request(request) != bytes) {
    throw std::runtime_error("fixed pair request did not round trip");
  }
  return request;
}

Snapshot read_snapshot(const std::filesystem::path & path)
{
  const auto size = std::filesystem::file_size(path);
  if (size > kMaximumBytes) {throw std::runtime_error("snapshot file too large");}
  std::ifstream stream(path, std::ios::binary);
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  stream.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return decode(bytes);
}
void write_snapshot(const std::filesystem::path & path, const Snapshot & snapshot)
{
  const auto bytes = encode(snapshot);
  auto stream = new_file(path, true);
  stream.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}
void write_snapshot_json(const std::filesystem::path & path, const Snapshot & snapshot)
{
  auto stream = new_file(path);
  stream << "{\"schema\":\"terminal-nmpc-exact-request-json-v1\",\"request\":";
  request_json(stream, snapshot.request);
  stream << ",\"prefix\":[";
  for (std::size_t i = 0; i < snapshot.prefix_requests.size(); ++i) {
    if (i) {stream << ',';}
    stream << "{\"request\":"; request_json(stream, snapshot.prefix_requests[i]);
    stream << ",\"validated_candidate\":"; candidate_json(stream, snapshot.prefix_candidates[i]); stream << '}';
  }
  stream << ']';
  if (snapshot.request.fixed_terminal_time_s || !snapshot.initialization_available) {
    stream << ",\"initialization_available\":" << (snapshot.initialization_available ? "true" : "false");
  }
  stream << ",\"initialization\":";
  if (snapshot.initialization_available) {initial_json(stream, snapshot.initialization);}
  else {stream << "null";}
  stream << "}\n";
}
static void write_backend_attempts(
  std::ostream & stream, const std::vector<TerminalBackendAttempt> & attempts, bool compact);

void write_result_json(
  const std::filesystem::path & path, const TerminalSolveResult & result,
  ResultDiagnostics diagnostics)
{
  auto stream = new_file(path);
  const bool compact = diagnostics == ResultDiagnostics::kFullDurationCompact;
  stream << '{';
  if (compact) {
    stream << "\"schema\":\"terminal-nmpc-full-duration-compact-result-v1\","
           << "\"bulk_diagnostic_omitted\":true,";
  }
  stream << "\"active_steps\":" << result.active_steps << ",\"fixed_terminal_time_s\":";
  optional_time(stream, result.fixed_terminal_time_s);
  stream << ",\"semantic\":"; text(stream, TerminalNmpcSolver::status_string(result.semantic_status));
  stream << ",\"failure_reason\":"; text(stream, result.failure_reason);
  stream << ",\"elapsed_s\":"; number(stream, result.elapsed_s);
  stream << ",\"backend_elapsed_s\":"; number(stream, result.backend_elapsed_s);
  stream << ",\"solver_called\":" << (result.solver_called ? "true" : "false");
  stream << ",\"warm_start_accepted\":" << (result.warm_start_accepted ? "true" : "false");
  stream << ",\"warm_start_reason\":"; text(stream, result.warm_start_reason);
  stream << ",\"raw\":";
  if (result.raw_backend_status) {stream << *result.raw_backend_status;} else {stream << "null";}
  stream << ",\"kkt_max\":"; number(stream, result.kkt_residual_max);
  // 失败时原结果中的默认0不是已测的candidate validation指标。
  const auto validated_metric = [&](double value) {
      if (result.candidate) {number(stream, value);} else {stream << "null";}
    };
  stream << ",\"candidate_metrics_available\":" << (result.candidate ? "true" : "false");
  stream << ",\"dynamics_defect\":"; validated_metric(result.max_dynamics_defect);
  stream << ",\"minimum_path_margin\":"; validated_metric(result.minimum_path_margin);
  stream << ",\"minimum_terminal_margin\":"; validated_metric(result.minimum_terminal_margin);
  stream << ",\"quaternion_norm_error\":"; validated_metric(result.quaternion_norm_error);
  stream << ",\"minimum_raw_gap_m\":"; validated_metric(result.minimum_raw_gap_m);
  stream << ",\"negative_raw_gap_count\":";
  if (result.candidate) {stream << result.negative_raw_gap_count;} else {stream << "null";}
  stream << ",\"candidate\":";
  if (result.candidate) {candidate_json(stream, *result.candidate);} else {stream << "null";}
  stream << ",\"attempts\":";
  write_backend_attempts(stream, result.attempts, compact);
  stream << "}\n";
}

static void write_curvature_events(
  std::ostream & stream, const std::vector<TerminalQpCurvatureEvent> & events, bool compact)
{
  stream << '[';
  for (std::size_t i = 0; i < events.size(); ++i) {
    if (i) {stream << ',';}
    const auto & e = events[i];
    stream << "{\"active_steps\":" << e.active_steps << ",\"valid\":" << (e.valid ? "true" : "false")
           << ",\"projected\":" << (e.projected ? "true" : "false");
    stream << ",\"minimum_eigenvalue\":"; number(stream, e.minimum_eigenvalue);
    stream << ",\"reduced_inf_norm\":"; number(stream, e.reduced_inf_norm);
    stream << ",\"rho\":"; number(stream, e.rho);
    stream << ",\"post_minimum_eigenvalue\":"; number(stream, e.post_minimum_eigenvalue);
    stream << ",\"failure_reason\":"; text(stream, e.failure_reason);
    if (!compact) {
      stream << ",\"hessian_before\":"; matrix(stream, e.hessian_before);
      stream << ",\"hessian_after\":"; matrix(stream, e.hessian_after);
      stream << ",\"dynamics_a\":"; matrix(stream, e.dynamics_a);
      stream << ",\"dynamics_b\":"; matrix(stream, e.dynamics_b);
      stream << ",\"reduced_before\":"; numbers(stream, e.reduced_before);
      stream << ",\"reduced_after\":"; numbers(stream, e.reduced_after);
    }
    stream << '}';
  }
  stream << ']';
}
void write_curvature_events_json(
  std::ostream & stream, const std::vector<TerminalQpCurvatureEvent> & events)
{
  write_curvature_events(stream, events, false);
}

static void write_backend_attempts(
  std::ostream & stream, const std::vector<TerminalBackendAttempt> & attempts, bool compact)
{
  stream << '[';
  for (std::size_t i = 0; i < attempts.size(); ++i) {
    if (i) {stream << ',';}
    const auto & a = attempts[i];
    const auto n = active_count(a.active_steps);
    stream << "{\"active_steps\":" << a.active_steps << ",\"fixed_terminal_time_s\":";
    optional_time(stream, a.fixed_terminal_time_s);
    stream << ",\"raw\":" << a.raw_status << ",\"sqp_iterations\":" << a.sqp_iterations;
    stream << ",\"residuals\":"; numbers(stream, a.residuals);
    stream << ",\"residuals_semantics\":\"ORIGINAL_BACKEND_CACHE_NOT_FINAL_REEVALUATION\"";
    stream << ",\"eval_residual_at_max_iter\":" << (a.eval_residual_at_max_iter ? "true" : "false");
    stream << ",\"configured_max_iterations\":" << a.configured_max_iterations;
    stream << ",\"qp_conditional_prediction_correction\":" << a.qp_conditional_prediction_correction;
    stream << ",\"cached_residual_iterate_index\":";
    if (a.cached_residual_iterate_index >= 0) {stream << a.cached_residual_iterate_index;} else {stream << "null";}
    stream << ",\"final_output_iterate_index\":";
    if (a.final_output_iterate_index >= 0) {stream << a.final_output_iterate_index;} else {stream << "null";}
    stream << ",\"residual_iterate_provenance\":"; text(stream, a.residual_iterate_provenance);
    stream << ",\"qp_iterations_total\":" << a.qp_iterations_total;
    stream << ",\"cumulative_request_elapsed_s\":"; number(stream, a.cumulative_request_elapsed_s);
    // pinned HPIPM memory status differs from the acados-mapped QP return code.
    stream << ",\"qp_status\":" << a.qp_status
           << ",\"qp_status_namespace\":\"HPIPM_RAW_MEMORY_STATUS\""
           << ",\"qp_acados_return_status_from_statistics\":";
    if (a.statistics.size() > 1U) {number(stream, a.statistics.back()[5]);}
    else {stream << "null";}
    stream << ",\"qp_return_status_namespace\":\"ACADOS_MAPPED_QP_RETURN_STATUS\""
           << ",\"qp_iterations\":" << a.qp_iterations;
    stream << ",\"elapsed_s\":"; number(stream, a.elapsed_s);
    stream << ",\"evaluated_cost\":"; number(stream, a.evaluated_cost);
    stream << ",\"initialization_mode\":"; text(stream, a.initialization);
    stream << ",\"reset_reason\":"; text(stream, a.reset_reason);
    stream << ",\"initial\":"; initial_json(stream, a.initial);
    if (a.constraint_lower_bounds) {
      stream << ",\"constraint_lower_bounds\":{\"path\":";
      matrix_prefix(stream, a.constraint_lower_bounds->path, n);
      stream << ",\"terminal\":"; numbers(stream, a.constraint_lower_bounds->terminal);
      stream << '}';
    }
    stream << ",\"curvature_guard_enabled\":" << (a.curvature_guard_enabled ? "true" : "false");
    stream << ",\"curvature_guard_failed\":" << (a.curvature_guard_failed ? "true" : "false");
    stream << ",\"curvature_events\":"; write_curvature_events(stream, a.curvature_events, compact);
    stream << ",\"final_iterate_purpose\":\"DIAGNOSTIC_ONLY_NOT_CANDIDATE_HISTORY_OR_INITIALIZATION\"";
    stream << ",\"final_iterate\":"; initial_json(stream, a.final_iterate);
    const auto cache_n = active_count(a.cached_linearization.active_steps);
    if (cache_n != n) {throw std::runtime_error("JSON attempt/cache active horizon mismatch");}
    if (!compact) {
      stream << ",\"cached_linearization\":{\"active_steps\":" << a.cached_linearization.active_steps
             << ",\"variable_order\":\"u4_z14_terminal_z14\",\"matrix_order\":\"column_major\",\"stationarity\":";
      matrix_prefix(stream, a.cached_linearization.stationarity, n + 1);
      stream << ",\"hessian_semantics\":\"POST_REGULARIZATION_CACHE_WITH_LM_NOT_ORIGINAL_HESSIAN\",\"hessian_with_lm\":";
      matrix_prefix(stream, a.cached_linearization.hessian_with_lm, n + 1);
      stream << ",\"dynamics_a\":"; matrix_prefix(stream, a.cached_linearization.dynamics_a, n);
      stream << ",\"dynamics_b\":"; matrix_prefix(stream, a.cached_linearization.dynamics_b, n);
      stream << '}';
    }
    stream << ",\"statistics_columns\":[\"iteration\",\"res_stat\",\"res_eq\",\"res_ineq\",\"res_comp\",\"qp_status\",\"qp_iterations\",\"alpha\"]";
    stream << ",\"statistics\":"; matrix(stream, a.statistics);
    stream << ",\"final_z_min\":"; numbers(stream, a.final_z_min);
    stream << ",\"final_z_max\":"; numbers(stream, a.final_z_max);
    stream << ",\"final_iterate_finite\":" << (a.final_iterate_finite ? "true" : "false") << '}';
  }
  stream << ']';
}
void write_backend_attempts_json(
  std::ostream & stream, const std::vector<TerminalBackendAttempt> & attempts)
{
  write_backend_attempts(stream, attempts, false);
}

TerminalSolveRequest make_request(
  const TerminalOfflineScenarioConfig & config, const TerminalNominalState & state,
  const TerminalNominalControl & previous_control, int cycle)
{
  if (cycle < 0) {throw std::invalid_argument("cycle must be nonnegative");}
  const double t0 = static_cast<double>(cycle) * TerminalNominalModel::kNominalDtS;
  TerminalSolveRequest request;
  request.x0 = state; request.previous_control = previous_control; request.parameters = config.model;
  request.trajectory = TerminalSyntheticDeckTrajectory::generate(
    config.deck, t0, config.epoch, config.epoch_origin_s, config.name);
  request.variant = config.variant; request.expected_epoch = config.epoch;
  request.request_sequence = static_cast<std::uint64_t>(cycle + 1);
  request.request_time_s = config.epoch_origin_s + t0;
  return request;
}
}  // namespace aruco_precision_landing_cpp::terminal_nmpc_replay
