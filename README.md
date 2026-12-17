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
