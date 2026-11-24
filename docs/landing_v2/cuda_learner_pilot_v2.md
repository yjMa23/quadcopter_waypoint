# CUDA learner pilot v2

The sealed v1 attempt remains `TECHNICAL_STOP` after 1024 transitions and zero Adam steps. Archived, normalized inputs with TF32 disabled reproduced the observed CUDA 16-versus-1024 first-forward difference; v2 therefore changes only the canonical first-minibatch limits to mu `1e-5`, sigma `1e-6`, neglogp `1e-5`, and ratio `1e-5`.

The v2 protocol is `landing-v2-cuda-learner-pilot-20261124-02` and writes to `outputs/landing_v2/cuda_learner_pilot_v2`. Its parent, controls, rewards, stock PPO settings, and one-run budget remain unchanged: one start, one 1024-transition update, at most five Adam steps, 258 native solves, and 4128 environment samples.

The worker durably records its business result and observed physics before Kit close. Its successful CUDA return publishes the actual transitions and completed updates from the produced runs, plus optimizer steps cross-checked against the fixed-arm ledger. After process reap, the CUDA parent requires these three values to be typed integers equal to 1024/1/5 and to match that ledger. It also requires exit status zero, no close errors, and valid durable 258/4128 physics evidence. Native history is parsed line by line: a malformed or non-object tail makes settlement fail while retaining and booking the known valid prefix. Repeated failed settlement uses maximum observed consumption, preserves the first runtime error, and does not alter learning charges.

Owner execution uses the v2 YAML with the existing `scripts/landing/train.py` command shape and the frozen CUDA owner arguments. The historical v1 configuration and outputs must not be changed or rerun.

The v1 outcome remains `TECHNICAL_STOP`; terminal 047 is not reset. No v2 budget has been spent: one start, one update, 1024 transitions, five Adam steps, 258 native solves, 4128 environment samples, and 600 seconds remain available without retries.
