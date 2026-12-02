# Conditional moving-deck reachable-tube diagnostic

## Result

Status is `UNOBSERVABLE`; native WAIT/COMMIT and full scientific qualification are not granted. The deck bound is `CONDITIONAL_ANALYTIC_MODEL_ONLY` for the prescribed analytic Otter family.

The independent host MAT derivation used SciPy 1.8.0 complex RAO interpolation and the fixed 100-midpoint quadrature. Its pinned witness gives Vtop=3.746012295497652 m/s and Atop=29.07298445815425 m/s^2. These are not native-positive evidence.

## Archive results

| wave | role | decisions | cells | moving-deck passing cells | body-only passing cells | all-five-cell passes | min / median / max margin (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 64210 | archive screen | 199 | 995 | 37 | 970 | 0 | -0.703895 / -0.231962 / 0.018855 |
| 64211 | archive screen | 199 | 995 | 28 | 957 | 0 | -0.647419 / -0.245489 / 0.021277 |
| 64212 | diagnostic only | 199 | 995 | 37 | 978 | 0 | -0.682216 / -0.229432 / 0.010323 |
| 64213 | diagnostic only | 199 | 995 | 53 | 833 | 0 | -0.781537 / -0.256292 / 0.020836 |

The 796 decisions and 3980 closed cells use observation source age. For each cell, body nominal motion is p0+v0*t at both endpoints with fixed observed attitude. The radius adds body position/proxy sweep, Vtop*t deck translation, and the chord bound 2*sin(min(pi,W*t)/2)*Rrel. Rrel is the largest endpoint nominal relative norm plus translation and body errors, so the triangle inequality covers x/y and normal gap throughout the conditional interval.

The prior body-only component remains represented by the body envelope. A negative sufficient margin does not prove that no legal action exists.

## Remaining blockers

- qualified physical body collider and contact-pair geometry
- initial-state uncertainty bound
- unmodeled external-force/residual bound
- qualified continuous simulator interpolation
- genuine dynamic terminal handover

The 0.035 m proxy is not a native collider/contact qualification. The practical next step is a dynamic terminal-handover qualification independent of WAIT: measure native collision/contact shapes and initial uncertainty, bound external-force residual and continuous simulator interpolation, then validate handover with the unchanged 50 ms WAIT, 10 ms cells, 10 s deadline, and 1 s dwell. No scoring, training, new physics, A/B, forward rollout, or new video was performed.
