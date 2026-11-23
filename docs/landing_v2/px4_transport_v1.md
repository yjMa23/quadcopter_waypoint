# PX4 Route A transport v1

This adapter publishes the existing validated `ReferenceCommand` encoding and reads back PX4 local position and vehicle status. It does not arm, disarm, select a mode, or publish `VehicleCommand`.

The native factory requires ROS 2 Humble, generated `px4_msgs` matching the deployed PX4 v1.16 firmware contract, and compatible sensor-data QoS. Its fixed defaults are `/fmu/in/offboard_control_mode`, `/fmu/in/trajectory_setpoint`, `/fmu/out/vehicle_local_position`, and `/fmu/out/vehicle_status`; deployments with a pinned alternative mapping must provide all four topics explicitly. Versioned suffixes are never inferred.

PX4 position and velocity arrive in NED and are returned as ENU `[y, x, -z]`. PX4 source timestamps are microseconds. Qualification therefore requires an explicit `clock_offset_s` mapping into the same node-clock domain used by callback reception times and `snapshot(now_s, ...)`. Both position and status must be finite, nonfuture, valid, and fresh on independent source and reception clocks. Position `timestamp_sample` supplies the reported measurement time; a fresh status packet cannot refresh an old position. Clock regression invalidates its stream until a packet reaches both retained high-water marks. A real epoch reset requires a new mapping and transport instance.

Injected tests establish only `SOFTWARE_TRANSPORT`; they are not native or SITL evidence. Native qualification next requires matching PX4 v1.16 firmware and `px4_msgs`, an identified local SITL and XRCE Agent, confirmed topics and clock synchronization, target-airframe parameters/gains/feedforward, and independently captured closed-loop and terminal-handover logs.

The research gap remains open: the 28.2 g model does not establish the real PX4 gains/feedforward response, and the simulation's wrench unloading does not establish PX4 actuator/vehicle unloading. These must be reconciled in the native closed loop before `PX4_CLOSED_LOOP` can pass.
