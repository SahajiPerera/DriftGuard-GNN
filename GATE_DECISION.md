# Gate decision (18 Dec 2026)

## Findings
- Threshold/prior correction cannot recover the t43 collapse. After t43 the ranking itself
  fails (RF AUPRC ~ base rate at t43-47), and even a true-prior correction does not help
  (macro F1 t43-49: static 0.039, BBSE 0.046, true prior 0.005).
- Retraining on labels up to the previous timestep lifts t43-49 pooled AUPRC from 0.048 to
  0.412 (RF, one seed, 50 trees). With lag >= 3 the gain mostly disappears (0.085-0.087).
- In the stable window (t35-42) retraining changes AUPRC by -0.03 to +0.03, so unnecessary
  updates cost almost nothing for RF.
- Retraining oracle (AUPRC gain > 0.05, n_illicit >= 20) fires at t44, 47, 48, 49 (4 of 13
  usable timesteps). t43 gain is only 0.03: a perfect gate cannot fix the first collapse
  step because the labels have not arrived.

## Gate signals vs the retraining oracle
| Signal | Fires (usable) | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| MMD | 0 | 0 | 0 | 4 | 0 | 0 |
| Label prior (BBSE) | 0 | 0 | 0 | 4 | 0 | 0 |
| Entropy | 0 | 0 | 0 | 4 | 0 | 0 |
| Sliding window | 1 | 0 | 1 | 4 | 0 | 0 |
| ADWIN | 0 | 0 | 0 | 4 | 0 | 0 |
| Edge-similarity | 10 | 4 | 6 | 0 | 0.40 | 1.0 |

Edge-similarity recall comes from firing on 10 of 13 timesteps; its precision (0.40) is
close to the base rate of oracle events (4/13 = 0.31). It is not a reliable gate.

## Decision
- Primary gate: MMD (the proposal's method), reported honestly with zero recall.
- Fallback: sliding window.
- Add a lagged-performance gate (recall/AUPRC on labels that have arrived) because only
  labels reveal this failure.
- Compare everything against always-on, periodic and oracle updating.
- All choices above were made after seeing the results (post hoc).

## Limits
One seed (42), 50 trees, RF only. Oracle margin (0.05), min_illicit (20) and the L=0
definition (labels up to t-1) were chosen by me. Retraining threshold was not re-tuned,
so F1 comparisons are secondary to AUPRC.