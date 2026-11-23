# Pinned PX4 ROS 2 message build runner

This runner plans an isolated build of `px4_msgs` from the official repository at
`https://github.com/PX4/px4_msgs.git`, ref `release/1.16`, exact commit
`392e831c1f659429ca83902e66820d7094591410`. See the [PX4 v1.16 ROS 2 guide](https://docs.px4.io/v1.16/en/ros2/user_guide).

Import and `--plan` are side-effect free. Only an owner may explicitly use `--execute`, and only with the fixed ignored runtime leaf. It checks Humble, tools, disk, the actual Git HEAD, bounded commands, and a real installed `package.sh`. Existing source is never fetched, reset, cleaned, or overwritten; no global installation occurs.

The committed plan is software evidence only. Its checkout, message build, PX4/SIH, transport, and flight gates remain `NOT_RUN`. Even a successful later message build does not qualify PX4, Micro XRCE-DDS Agent, DDS transport, SIH, vehicle command, or flight. The overall method remains incomplete.
