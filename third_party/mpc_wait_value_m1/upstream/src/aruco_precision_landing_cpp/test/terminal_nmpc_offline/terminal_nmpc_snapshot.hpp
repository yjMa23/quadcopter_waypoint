// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef TERMINAL_NMPC_OFFLINE__SNAPSHOT_HPP_
#define TERMINAL_NMPC_OFFLINE__SNAPSHOT_HPP_

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <vector>

#include "aruco_precision_landing_cpp/terminal_nmpc_closed_loop.hpp"

namespace aruco_precision_landing_cpp::terminal_nmpc_replay
{

/** @brief 无损离线请求快照；前缀只含真实成功请求与已验证解，初值不是控制输出。 */
struct Snapshot
{
  std::vector<TerminalSolveRequest> prefix_requests;
  std::vector<TerminalNmpcCandidate> prefix_candidates;
  TerminalSolveRequest request;
  TerminalBackendInitialization initialization;
  bool initialization_available{true};  // JSON-only: false means no backend initial iterate was submitted.
};

/** @brief 按原N20字段和IEEE-754位模式编码；fixed请求/非20候选或初值明确抛异常。 */
std::vector<std::uint8_t> encode(const Snapshot & snapshot);
/** @brief 严格解码并拒绝错误 schema、越界长度、截断或尾随数据；失败抛异常。 */
Snapshot decode(const std::vector<std::uint8_t> & bytes);
/** @brief 比较实际初始化/prior candidate 的逐位值，不把诊断状态导入 solver。 */
std::vector<std::uint8_t> encode_initialization(const TerminalBackendInitialization & initial);
std::vector<std::uint8_t> encode_candidate(const TerminalNmpcCandidate & candidate);
/** @brief 编码完整N20滚动请求身份；fixed模式抛异常，不改变原snapshot schema。 */
std::vector<std::uint8_t> encode_request(const TerminalSolveRequest & request);
/** @brief 构造 SYN_ROLLPITCH 的冻结首请求，绝对时刻 t0=1000 s、Tc=1001 s。 */
TerminalSolveRequest frozen_fixed_pair_request();
/** @brief 无损编码唯一允许的 N20 首请求；任一字段偏离冻结值时抛异常。 */
std::vector<std::uint8_t> encode_fixed_pair_request(const TerminalSolveRequest & request);
/** @brief 解码独立二进制 schema 并检查完整冻结身份；非法字节抛异常，无 backend 副作用。 */
TerminalSolveRequest decode_fixed_pair_request(const std::vector<std::uint8_t> & bytes);
/** @brief 只读加载快照，不改输入，不补节点。 */
Snapshot read_snapshot(const std::filesystem::path & path);
/** @brief 保存新快照；拒绝覆盖既有证据，文件 I/O 失败抛异常。 */
void write_snapshot(const std::filesystem::path & path, const Snapshot & snapshot);
/** @brief 另存max_digits10 JSON，携带有效N/终端时间并仅输出有效前缀；支持fixed模式。 */
void write_snapshot_json(const std::filesystem::path & path, const Snapshot & snapshot);
/** @brief 逐周期结果的诊断载荷选择。 */
enum class ResultDiagnostics
{
  kFull,
  kFullDurationCompact,
};

/**
 * @brief 保存求解结果、每次 attempt 的状态与诊断，失败时无有效候选。
 * @param path 新证据路径，已存在或写入失败时抛异常。
 * @param result 实际求解输出，序列化不会修改求解状态。
 * @param diagnostics 默认为原完整格式。逐周期模式显式标记省略曲率矩阵与缓存线性化。
 */
void write_result_json(
  const std::filesystem::path & path, const TerminalSolveResult & result,
  ResultDiagnostics diagnostics = ResultDiagnostics::kFull);
/** @brief 复用相同attempt编码输出完整诊断数组，不伪造缺失的candidate指标。 */
void write_backend_attempts_json(std::ostream & stream, const std::vector<TerminalBackendAttempt> & attempts);
/** @brief 输出每次callback的原H/A/B与分支证据；不调用backend，不更改QP。 */
void write_curvature_events_json(std::ostream & stream, const std::vector<TerminalQpCurvatureEvent> & events);
/** @brief 按现有 runner 合同组装请求；状态/控制来自实际 nominal plant，不改场景。 */
TerminalSolveRequest make_request(
  const TerminalOfflineScenarioConfig & config, const TerminalNominalState & state,
  const TerminalNominalControl & previous_control, int cycle);

}  // namespace aruco_precision_landing_cpp::terminal_nmpc_replay
#endif  // TERMINAL_NMPC_OFFLINE__SNAPSHOT_HPP_
