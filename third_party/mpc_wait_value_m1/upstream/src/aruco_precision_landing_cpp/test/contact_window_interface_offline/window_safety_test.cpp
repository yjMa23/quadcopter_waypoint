// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <limits>
#include <gtest/gtest.h>
#include "window_safety.hpp"

namespace aruco_precision_landing_cpp
{
TEST(WindowSafety, IntervalUsesStrictLowerBound)
{
  std::array<double,20> bounds{};
  EXPECT_TRUE(window_safety::interval_safe(bounds));
  bounds[5] = std::nextafter(0.,-1.);
  EXPECT_FALSE(window_safety::interval_safe(bounds));
  bounds[5] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(window_safety::interval_safe(bounds));
}

TEST(WindowSafety, NormalProjectionRequiresStrictAlignment)
{
  EXPECT_FALSE(window_safety::feedback_alignment_safe(std::nextafter(.5,0.)));
  EXPECT_FALSE(window_safety::feedback_alignment_safe(.5));
  EXPECT_TRUE(window_safety::feedback_alignment_safe(std::nextafter(.5,1.)));
  EXPECT_FALSE(window_safety::feedback_alignment_safe(std::numeric_limits<double>::quiet_NaN()));
}

TEST(WindowSafety, SlewRoundsInwardAtOneUlp)
{
  const TerminalNominalControl old{14.715,{.5,-.5,1.49}};
  const TerminalNominalControl request{40.,{2.,-2.,2.}};
  const double rounded = old.body_rate_sp_frd_radps.x()+.15;
  ASSERT_DOUBLE_EQ(rounded-old.body_rate_sp_frd_radps.x(),std::nextafter(.15,1.));
  const auto applied = window_safety::project(old,request);
  ASSERT_TRUE(applied);
  EXPECT_EQ(applied->body_rate_sp_frd_radps.x(),std::nextafter(rounded,.5));
  EXPECT_EQ(applied->body_rate_sp_frd_radps.y(),std::nextafter(-rounded,-.5));
  EXPECT_EQ(applied->body_rate_sp_frd_radps.z(),1.5);
  EXPECT_LE(std::abs(applied->collective_thrust_n-old.collective_thrust_n),3.);
  EXPECT_LE((applied->body_rate_sp_frd_radps-old.body_rate_sp_frd_radps).cwiseAbs().maxCoeff(),.15);
}
}
