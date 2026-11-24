# CUDA learner pilot v2

The sealed v1 attempt remains `TECHNICAL_STOP` after 1024 transitions and zero Adam steps. Archived, normalized inputs with TF32 disabled reproduced the observed CUDA 16-versus-1024 first-forward difference; v2 therefore changes only the canonical first-minibatch limits to mu `1e-5`, sigma `1e-6`, neglogp `1e-5`, and ratio `1e-5`.

The v2 protocol is `landing-v2-cuda-learner-pilot-20261124-02` and writes to `outputs/landing_v2/cuda_learner_pilot_v2`. Its parent, controls, rewards, stock PPO settings, and one-run budget remain unchanged: one start, one 1024-transition update, at most five Adam steps, 258 native solves, and 4128 environment samples.

The worker durably records its business result and observed physics before Kit close. After process reap, the CUDA parent accepts success only when the business result is complete, exit status is zero, close errors are absent, and the durable 258/4128 physics evidence is valid. Exit zero alone is not success, and settlement does not charge starts, transitions, or optimizer steps again.

Owner execution uses the v2 YAML with the existing `scripts/landing/train.py` command shape and the frozen CUDA owner arguments. The historical v1 configuration and outputs must not be changed or rerun.
