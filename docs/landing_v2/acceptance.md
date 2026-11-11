# Landing v2 execution and acceptance

Baseline: `ab8505b`; branch: `refactor/target-driven-hierarchical-landing-v2`.

T0: checked actual HEAD/status; only the three expected design documents were untracked. No filesystem AGENTS.md in repository/parents; user-provided AGENTS instructions apply. Preserved baseline tag and archived previous target verbatim. Implementation proceeds in place as explicitly required by the plan.

Success criteria are the existing T0–T9 contracts, targeted behavioral tests, real CPU reset/step runs, moving/rotating closed-loop evidence, bounded learning accounting, and separately labeled deployment/GPU gates. No criterion is relaxed for a pass.

T1: 7 PX4 contract tests passed after missing-module RED. ENU/NED, FLU/FRD, NaN position, unique mode, future/expired references, loopback identity, prestream/loss checked. Sourced ROS has rclpy, not px4_msgs; no discovered firmware/SITL/agent or suitable local image. PX4-SITL NOT_RUN, message contract PASS; see px4_contract.md. Old authorized host connector returned -32603; historical assets remain external.

T2: contact-point kinematics now includes both rigid-body terms, rotating-frame transport derivative, and wxyz sign invariance. D origin is deck top centre. Vehicle offsets explicitly use metres; default -0.035 m foot is a proxy, not collision penetration. Observation schema generates 39 dimensions and a semantic hash (see obs_schema_v2.json); encoder follows in T3. 11 geometry/PX4 tests pass. Deadline is 10 s intrinsic, remaining seconds is an actor input.

T3: causal packet queue, age/validity, finite fallback, contact estimator, estimate-only authority and schema encoder implemented. 3 new behavioral tests pass (14 cumulative). Contact estimator uses proximity/motion plus positive deck-normal IMU minus known-thrust acceleration residual (>0.3 m/s²); no contact sensor enters control. Thresholds are provisional dev calibration parameters; confusion/delay must be recorded by runtime. Sensor-emulated defaults will declare latency/noise; ideal_state is explicitly oracle-state. ArUco integration requires timestamped deck pose/twist transformed from calibrated camera extrinsics into ENU, flight-controller body pose/velocity/IMU in FLU, synchronized clocks and measured vehicle offsets/thrust model. Those calibrations and actual visual input are not available and are not claimed implemented.
