# CUDA learner pilot v1

`landing-v2-cuda-learner-pilot-20261124-01` is an independent, single-use CUDA-learner lane. Physics remains CPU-only (N16); only the stock PPO model and fresh Adam are on `cuda:0`. It starts from the immutable absolute u020 parent (`1dc03e8b…d34b56`), retains the complete actor/critic and paired value RMS, and keeps actor input RMS `70cb2035…c7a1d7` frozen. The current control (`route-a-support-load-v3`, `792fe148…096827`), reward (`cf1dd53e…9ff64a5`), and terminal event (`terminal-failure-abort-deadline-v1`, `d3e1ad46…18ad5b`) contracts must already match the parent; there is no artificial migration.

The preflight receipt is numerical admission only. It requires real `cuda:0` parameters and compares CUDA outputs with the frozen CPU parent at `atol=rtol=1e-5`; it does not qualify a new physical baseline. The original first-minibatch limits remain mu/sigma `1e-6` and neglogp/ratio `1e-5`; flight KL `.03`, parent KL `.15`, nonfinite values, identity/RMS mismatch, or physics mismatch stop the run and remain evidence.

The PhysX callback observes completed events; it is not a native pre-step interceptor. Scene construction must produce exactly 2 solves, SDK index 2/time `.02`, task counter 0, with no flush. Each of 64 public calls reserves four solves before the call and records actual native/SDK increments in `native_physics.jsonl` from `finally`, including partial failure. The ceiling is 258 solves and 4,128 environment samples. `u000`, `u001`, the full rollout, first minibatch, five optimizer attempts/returns, ledger, model/optimizer devices, and separate rollout/optimization timings are mandatory owner evidence.

Request 042 was rejected before worker execution because the controller correctly freezes `/usr/bin/python3` (3.10 without torch). Request 042b uses that trusted interpreter only for the stdlib/PyYAML structural verifier and does not wrap another interpreter. A structural PASS is not training admission. The original behavioral `check_cuda_learner_pilot_042.py` must pass directly under the existing Isaac Python 3.11 environment both in review and immediately before owner execution.

Owner command (once, maximum 600 seconds, no retry):

```bash
ISAACLAB_ROOT=/home/wlsea1/aa-workspace/IsaacLab PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 QUADCOPTER_TASK_SET=landing_v2 PYTHONPATH=/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages:$PWD/source/quadcopter_waypoint /home/wlsea1/aa-workspace/IsaacLab/_isaac_sim/python.sh -B scripts/landing/train.py --headless --device cpu --sim-device cpu --learner-device cuda:0 --num-envs 16 --profile combined_warm --state-source sensor_emulated --seed 42 --training-seeds 42 --updates 1 --arm fixed --variant ppo_warm_start --ppo-warm-start /home/wlsea1/quadcopter_waypoint/outputs/landing_v2/support_load_ppo_v1/fixed/u020.pth --experiment configs/landing_v2/experiment_cuda_learner_pilot_v1.yaml --output-dir outputs/landing_v2/cuda_learner_pilot_v1/fixed
```

Before the owner receipt, status is `NOT_COMPLETE`. GPU physics remains `NOT_QUALIFIED` and the environment guard remains CPU-only. Native RX remains `NOT_QUALIFIED` with the preserved RX041 0/0 observation after PX4-Agent sync. Otter learning and real-sea operation also remain `NOT_QUALIFIED`.
