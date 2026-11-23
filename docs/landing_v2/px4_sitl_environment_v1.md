# PX4 SITL environment qualification v1

This artifact is a bounded **source-and-dependency preflight**, not a SITL PASS. It does not alter Decision B, the 10 s deadline, policy/evaluator/PX4 command encoding, or historical results. Every deployment gate remains `NOT_RUN`.

## Host baseline and scope

The owner inspection on 2026-11-23 observed Ubuntu 22.04.5 LTS and a ROS 2 Humble setup at `/opt/ros/humble/setup.bash`. Native `px4_msgs`, a PX4 executable, `MicroXRCEAgent`, and system Gazebo were absent from the normal PATH. A `gz` executable in a separate conda environment is unqualified and does not establish PX4/Gazebo compatibility. The point-in-time resource snapshot was 177 GB free storage, 36 GiB available memory, and 32 logical processors; it is not a build guarantee.

The proposed sources are pinned to official identities:

- PX4 v1.16.0: `6ea3539157ca358c70a515878b77077af7d4611d`
- `px4_msgs` release/1.16: `392e831c1f659429ca83902e66820d7094591410`
- Micro-XRCE-DDS-Agent v2.4.3: `73622810d984349b80bbac0ef55fc0b694d62222`

PX4's firmware-generated DDS message definitions must match the ROS 2 definitions. Versioned topic differences may require the documented message translation path; matching repository labels alone is insufficient. Communication qualification is loopback-only.

Official references:

- https://docs.px4.io/v1.16/en/ros2/user_guide
- https://docs.px4.io/v1.16/en/dev_setup/building_px4

The official `gz_x500` airframe is permitted only as a transport test airframe. It cannot establish model equivalence to the 28.2 g research vehicle or validate its dynamics, controls, or landing result.

## Required next owner-side work

Under separately reviewed bounds, acquire the actual pinned checkouts, build PX4/`px4_msgs`/Agent, and record their provenance. Then run a loopback DDS transport smoke test with genuine PX4 telemetry, followed by bounded SITL step response, telemetry-dropout behavior, and terminal readback. None of those checkout, build, transport, telemetry, flight, dropout, or terminal tests were run here.
