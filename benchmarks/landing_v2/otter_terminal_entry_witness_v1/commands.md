# Reproduction commands

Run from the repository root with Python's standard library only:

```sh
python3 -B scripts/landing/otter_terminal_entry_witness_v1.py --repository-root .
python3 -B -m unittest tests/landing_v2/test_otter_terminal_entry_witness.py
python3 -B /home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/verifiers/check_otter_terminal_entry_v1.py .
mkdir -p .otter-witness-check/a .otter-witness-check/b
python3 -B scripts/landing/otter_terminal_entry_witness_v1.py --repository-root . --output .otter-witness-check/a/summary.json
python3 -B scripts/landing/otter_terminal_entry_witness_v1.py --repository-root . --output .otter-witness-check/b/summary.json
cmp .otter-witness-check/a/summary.json .otter-witness-check/b/summary.json
cmp .otter-witness-check/a/summary.json benchmarks/landing_v2/otter_terminal_entry_witness_v1/summary.json
rm -r .otter-witness-check
```

The temporary directory above is candidate-local and contains only outputs created by these commands.
