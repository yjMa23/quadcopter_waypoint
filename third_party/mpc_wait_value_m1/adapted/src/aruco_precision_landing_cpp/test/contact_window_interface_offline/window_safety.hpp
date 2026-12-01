// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include "aruco_precision_landing_cpp/terminal_nominal_model.hpp"

namespace aruco_precision_landing_cpp::window_safety
{
inline bool interval_safe(const std::array<double,20> & bounds)
{
  // 原积分区间下界已减数值比较预算。
  return std::all_of(bounds.begin(),bounds.end(),[](double x) {return std::isfinite(x) && x >= 0.;});
}

inline bool feedback_alignment_safe(double alignment)
{
  return std::isfinite(alignment) && alignment > .5;
}

inline std::optional<TerminalNominalControl> project(
  const TerminalNominalControl & previous, const TerminalNominalControl & requested)
{
  const auto a = TerminalNominalModel::pack_control(previous);
  auto b = TerminalNominalModel::pack_control(requested);
  const Eigen::Vector4d lower(0.,-1.5,-1.5,-1.5), upper(30.,1.5,1.5,1.5);
  const Eigen::Vector4d delta(3.,.15,.15,.15);
  if (!a.allFinite() || !b.allFinite() || (a.array() < lower.array()).any() ||
    (a.array() > upper.array()).any()) {return std::nullopt;}
  for (int i=0; i<4; ++i) {
    b[i] = std::clamp(b[i],std::max(lower[i],a[i]-delta[i]),std::min(upper[i],a[i]+delta[i]));
    // 沿用原实际采用的浮点校验，向旧命令收紧后再严格比较。
    if (std::abs(b[i]-a[i]) > delta[i]) {b[i] = std::nextafter(b[i],a[i]);}
    if (std::abs(b[i]-a[i]) > delta[i] || b[i] < lower[i] || b[i] > upper[i]) {
      return std::nullopt;
    }
  }
  return TerminalNominalControl{b[0],b.tail<3>()};
}
}  // namespace aruco_precision_landing_cpp::window_safety
