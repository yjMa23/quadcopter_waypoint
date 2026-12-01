// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#ifndef ARUCO_PRECISION_LANDING_CPP__CONTACT_OBSERVED_CLOCK_GRID_HPP_
#define ARUCO_PRECISION_LANDING_CPP__CONTACT_OBSERVED_CLOCK_GRID_HPP_

#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace aruco_precision_landing_cpp
{
/** @brief 已独立绑定的原离线20Hz时钟索引；不是Source凭证或自行授权的标志。 */
struct ContactObservedClockGrid
{
  double base_time_s{0.0};
  std::uint64_t source_tick{0};
  std::uint64_t current_tick{0};
};

/**
 * @brief 核验实际时间位于原Source的向外时钟包络及原H1，绝不以容差延长H。
 * @param origin 原Source绝对origin；tau原节点j/200；time实际执行或已锁定Tc的原标量。
 * @return IEEE nearest域、有限输入及完整包络包含才为true；无状态或Source修改。
 */
inline bool contact_observed_time_covered(double origin, double tau, double time)
{
#ifdef __FAST_MATH__
  return false;
#endif
  if (!std::numeric_limits<double>::is_iec559 || std::fegetround() != FE_TONEAREST ||
    !std::isfinite(origin) || origin <= 0.0 || !std::isfinite(tau) || tau < 0.0 || tau > 1.0 ||
    !std::isfinite(time) || time < origin || time - origin > 1.0)
  {return false;}
  const double inf = std::numeric_limits<double>::infinity();
  const double sum = origin + tau;
  const double lower = std::nextafter(std::nextafter(sum, -inf) - origin, -inf);
  const double upper = std::nextafter(std::nextafter(sum, inf) - origin, inf);
  // 包含实际减法的整个向外区间，而不是对两个时间做近似相等判断。
  const double elapsed = time - origin;
  return std::isfinite(lower) && std::isfinite(upper) &&
         std::nextafter(elapsed, -inf) >= lower && std::nextafter(elapsed, inf) <= upper;
}

/** @brief 核验原case时钟、原Source origin与当前真实tick；不猜测或重写now。 */
inline bool contact_observed_grid_start(
  const ContactObservedClockGrid & grid, double origin, double now, int offset)
{
  return std::isfinite(grid.base_time_s) && grid.base_time_s > 0.0 &&
         grid.source_tick <= grid.current_tick && grid.current_tick <= 600 &&
         offset >= 0 && offset < 20 &&
         grid.current_tick - grid.source_tick == static_cast<std::uint64_t>(offset) &&
         origin == grid.base_time_s + .05 * grid.source_tick &&
         now == grid.base_time_s + .05 * grid.current_tick &&
         contact_observed_time_covered(origin, static_cast<double>(offset) / 20.0, now);
}

/** @brief 普通执行点只接受原canonical或原case网格标量；锁定Tc另核其原绑定与包络。 */
inline bool contact_observed_grid_point(
  const ContactObservedClockGrid & grid, double origin, std::size_t index, double time)
{
  if (index > 200) {return false;}
  const double tau = static_cast<double>(index) / 200.0;
  const double actual = grid.base_time_s + .05 * (grid.source_tick + index / 10) +
    static_cast<double>(index % 10) / 200.0;
  return (time == origin + tau || time == actual) &&
         contact_observed_time_covered(origin, tau, time);
}
}  // namespace aruco_precision_landing_cpp
#endif  // ARUCO_PRECISION_LANDING_CPP__CONTACT_OBSERVED_CLOCK_GRID_HPP_
