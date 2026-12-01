// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace aruco_precision_landing_cpp
{
/**
 * @brief 已知违反点之间的连续quiet长度上界；只排除，不输出连续正证书。
 * @details 使用记录的同域秒数和向上舍入减法；unknown不成为违反点。
 */
class PostcaptureDwellExclusion
{
public:
  /** @brief 创建评价域左边界；非有限或负时刻使本对象无效，无I/O副作用。 */
  explicit PostcaptureDwellExclusion(double begin_s)
  :last_(begin_s),anchor_(begin_s),valid_(std::isfinite(begin_s)&&begin_s>=0.){}
  /**
   * @brief 按严格递增时刻记录已验证quiet，空值为unknown。
   * @return 有效顺序时true；非法时刻永久失效并返回false，不产生违反点证据。
   * @note 首点允许等于域左边界；quiet=true和unknown均不能证明整个区间满足条件。
   */
  bool observe(double time_s,std::optional<bool> quiet)
  {
    if(!valid_||!std::isfinite(time_s)||time_s<last_||(observed_&&time_s==last_)){
      valid_=false;return false;
    }
    if(quiet && !*quiet){
      upper_=std::max(upper_,upward_gap(time_s,anchor_));anchor_=time_s;
    }
    last_=time_s;observed_=true;return true;
  }
  /**
   * @brief 返回包含左右域边界的最大违反点空档上界，单位秒。
   * @return 非有限/倒序/曾失效时nullopt；只有结果严格小于.10才可排除连续100ms。
   * @note 不修改状态；无违反点时只返回整个域长，不把全quiet采样视为成功。
   */
  std::optional<double> upper_bound_s(double end_s) const
  {
    if(!valid_||!std::isfinite(end_s)||end_s<last_){return std::nullopt;}
    const double result=std::max(upper_,upward_gap(end_s,anchor_));
    return std::isfinite(result)?std::optional<double>(result):std::nullopt;
  }
private:
  static double upward_gap(double end,double begin)
  {return std::nextafter(end-begin,std::numeric_limits<double>::infinity());}
  double last_,anchor_,upper_{0.};bool valid_,observed_{false};
};
}  // namespace aruco_precision_landing_cpp
