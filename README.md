# DriftGuard-GNN: Drift-Gated Edge-Reliability Reweighting for Graph Neural Networks Under Concept Drift in Streaming Graphs

Edge reliability is re-estimated, and the decision threshold corrected, only
when a drift gate fires (SE4012).

## Applications
| Application | Dataset | Task | Status |
|-------------|---------|------|--------|
| Bitcoin fraud detection | Elliptic | illicit vs licit transaction classification | baselines done |
| Flight delay | BTS On-Time Performance | high-delay airport classification | data downloaded |

## Status
- Done: leak-free protocol, RF/XGBoost/GCN/GraphSAGE/GAT baselines on Elliptic,
  MMD and BBSE label-prior signals
- Not yet done: other gate signals, oracle gate, edge-reliability module,
  EM prior estimate, threshold correction, BTS pipeline, ablations,
  significance tests

Neither MMD nor BBSE detected the performance collapse at t=43.

## Data
Data is not committed.

**Elliptic:** place these files in `data/`:
- `elliptic_txs_features.csv`
- `elliptic_txs_classes.csv`
- `elliptic_txs_edgelist.csv`

**BTS:** Reporting Carrier On-Time Performance (1987-present), 2018-2021,
from https://transtats.bts.gov. Airports are nodes and routes are edges.
Train on 2018-2019, test on 2020 onward.

## Current status (28 Dec 2026)

- **Baselines:** RF, XGBoost, GCN, SAGE, GAT on Elliptic (5 seeds, leak-free inductive protocol, threshold tuned on validation) and on BTS (`experiments/run_bts_baselines.py`).
- **Drift gates:** label-free signals (MMD, label prior, entropy, sliding window, ADWIN, edge similarity) and a labelled lagged-performance gate, compared against a retraining oracle. See `GATE_DECISION.md`.
- **Update policies (RF):** static, periodic, gated, oracle and always-on, with a lag ablation (`experiments/run_rf_policies.py`).
- **Edge reliability:** implemented (`recal/`). On Elliptic and BTS it had no measurable effect in these experiments.
- **Statistics:** `experiments/rf_significance.py` (exact McNemar, Welch t, Cohen's d).

Results are in `results/`. Large prediction files (`.npz`) are kept outside the repository. Several analysis windows were chosen after inspecting the data and are marked as exploratory in the write-ups.
