# PX4 Route A transport v1

This adapter publishes the existing validated `ReferenceCommand` encoding and reads back PX4 local position and vehicle status. It does not arm, disarm, select a mode, or publish `VehicleCommand`.

The native factory requires ROS 2 Humble, generated `px4_msgs` matching the deployed PX4 v1.16 firmware contract, and compatible sensor-data QoS. Its fixed defaults are `/fmu/in/offboard_control_mode`, `/fmu/in/trajectory_setpoint`, `/fmu/out/vehicle_local_position`, and `/fmu/out/vehicle_status`; deployments with a pinned alternative mapping must provide all four topics explicitly. Versioned suffixes are never inferred.

PX4 position and velocity arrive in NED and are returned as ENU `[y, x, -z]`. PX4 source timestamps are microseconds. Qualification therefore requires an explicit `clock_offset_s` mapping into the same node-clock domain used by callback reception times and `snapshot(now_s, ...)`; an unknown mapping stays invalid and is never inferred. With a known mapping, ingress rejects a mapped source time after callback reception. It also rejects nonfinite clocks, clock regression, false position-valid flags, and nonfinite position or velocity before replacing accepted evidence or advancing either accepted watermark.

Each stream latches an explicit rejection reason while retaining its last accepted data and source/receive watermarks. Snapshot time cannot make rejected evidence valid. A later coherent packet clears the rejection when both of its clocks reach the accepted watermarks, even when they are below timestamps from a rejected packet. Position `timestamp_sample` still supplies the reported scalar measurement time; a fresh status packet cannot refresh an old position. A real epoch reset requires a new mapping and transport instance.

`max_age_s` is only a snapshot age limit and independently checks source and receive clocks. Its inclusive boundary permits a four-ULP representation tolerance to absorb floating-point subtraction roundoff; this is not physical delay allowance, and genuine excess remains stale. Reference issue, expiry, and publication times must all be finite before messages are constructed or published.

Injected tests establish only `SOFTWARE_TRANSPORT`; they are not native or SITL evidence. Native qualification next requires matching PX4 v1.16 firmware and `px4_msgs`, an identified local SITL and XRCE Agent, confirmed topics and clock synchronization, target-airframe parameters/gains/feedforward, and independently captured closed-loop and terminal-handover logs.

The research gap remains open: the 28.2 g model does not establish the real PX4 gains/feedforward response, and the simulation's wrench unloading does not establish PX4 actuator/vehicle unloading. These must be reconciled in the native closed loop before `PX4_CLOSED_LOOP` can pass.
