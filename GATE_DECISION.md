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

## Update, 28 Dec 2026

Findings since the 20 Dec decision. Windows (t35-42 and t43-49) were chosen after seeing the data and are exploratory.

**Failure mode.** The Elliptic t43 collapse is a ranking failure: RF AUPRC at t43-47 is close to the base rate. Threshold changes and Bayes prior correction do not recover it.

**Gate signals vs retraining oracle** (oracle fires at t44, 47, 48, 49; usable = at least 20 illicit nodes):

| Signal | Usable fires | Precision | Recall |
|---|---|---|---|
| MMD, label prior, entropy, ADWIN | 0 | 0 | 0 |
| Sliding window | 1 | 0 | 0 |
| Edge similarity | 10 | 0.40 | 1.00 |
| Lagged performance (L=1) | 4 | 1.00 | 1.00 |
| Lagged performance (L=3) | 3 | 1.00 | 0.75 |

No label-free signal fires at the collapse. The lagged-performance gate uses labels and fires one lag after it.

**RF update policies, t43-49** (3 seeds, L=1, AUPRC): static 0.047, periodic 0.096 (3 updates), gated 0.254 (5), oracle 0.443 (5), always-on 0.475 (15). In t35-42 all policies are within 0.011 of each other.

**Label lag.** The benefit of retraining largely disappears at L>=3 (always-on 0.095, gated 0.070 at L=3).

**Decision level.** At a fixed threshold of 0.5 the gated policy does not classify any additional illicit node correctly relative to static (exact McNemar, all 3 seeds), and its F1 gain is not significant (p=0.05-0.07). Always-on does recover illicit nodes. The AUPRC gain of the gated policy has not yet been shown to translate into decisions.

**Edge reliability.** On Elliptic, per-bin reliability is 0.92-1.0 in every window (homophily 0.95-0.98), and reweighting changes no result. Retraining with reweighting vs retraining alone (GNN, 3 seeds): AUPRC +0.001 +/- 0.009 (Elliptic t35-42), +0.003 +/- 0.012 (BTS 2021).

**BTS go/no-go.** The first homophily rule gave GO, but this was a base-rate artifact. A base-rate-adjusted rule (post hoc) gives NO-GO. Both are reported.

**Prior correction.** No robust effect; the sign of the F1 change depends on the threshold.

**BTS baselines.** On 2021, static SAGE (AUPRC 0.58-0.62) and RF (0.55) are above the DriftGuard GNN variants (0.42-0.52), which use a different network and training recipe. Two of the four BTS windows have fewer than 5 positives and are not reported.

**Limitations.** 3-5 seeds; seed variance reflects model randomness on a fixed test set; nodes within a timestep are not independent; about 60 tests without multiplicity correction; only 24 and 5 to 56 illicit nodes per post-collapse timestep; the dataset ends at t49.