import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import metrics

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True, help="Drive results dir containing preds/")
ap.add_argument("--gates", default="results/gates")
ap.add_argument("--model", default="rf_all_seed42")
ap.add_argument("--lag", type=int, default=1, help="label lag L (>=1): labels of t-L are visible at t")
ap.add_argument("--frac", type=float, default=0.5, help="fire if AUPRC < frac * reference")
ap.add_argument("--min_illicit", type=int, default=20)
ap.add_argument("--oracle", default="oracle_retrain_L0_auprc_m0.05.csv")
a = ap.parse_args()

d = np.load(os.path.join(a.res, "preds", f"{a.model}.npz"))

# per-timestep (y, p) for val + test; these are out-of-sample for the static model
data = {}
for s in ("val", "test"):
    for t in np.unique(d[f"t_{s}"]):
        m = d[f"t_{s}"] == t
        data[int(t)] = (d[f"y_{s}"][m], d[f"p_{s}"][m])


def auprc(t):
    y, p = data[t]
    return metrics(y, p, 0.5)["auprc"], int(y.sum())


# reference: median AUPRC over val timesteps with enough illicit nodes (pre-monitoring only)
val_ts = sorted(int(t) for t in np.unique(d["t_val"]))
ref_vals = [auprc(t)[0] for t in val_ts if auprc(t)[1] >= a.min_illicit]
ref = float(np.median(ref_vals))
print(f"model={a.model} lag={a.lag} frac={a.frac}  val timesteps={val_ts}")
print(f"reference AUPRC (median of {len(ref_vals)} val timesteps) = {ref:.3f}  -> alarm below {a.frac * ref:.3f}")

rows, state = [], False
for t in range(35, 50):
    s = t - a.lag
    if s in data and auprc(s)[1] >= a.min_illicit:
        val, n = auprc(s)
        state = val < a.frac * ref          # fresh evidence: update the alarm state
        note = ""
    else:
        val, n = (auprc(s) if s in data else (np.nan, 0))
        note = "held"                        # too few illicit labels: keep previous state
    rows.append(dict(timestep=t, label_t=s, n_illicit=n, auprc=val, fired=state, note=note))
df = pd.DataFrame(rows)
df["fired_2_in_row"] = df.fired & df.fired.shift(1, fill_value=False)
print(df.round(3).to_string(index=False))
print("first alarm:", df.timestep[df.fired].min() if df.fired.any() else "none")
df.to_csv(os.path.join(a.gates, f"gate_lagperf_{a.model}_L{a.lag}.csv"), index=False)

# score against the retraining oracle, usable timesteps only
op = os.path.join(a.gates, a.oracle)
if os.path.exists(op):
    o = pd.read_csv(op).set_index("timestep")
    g = df.set_index("timestep")["fired"]
    use = o.usable.astype(bool)
    orc = o.oracle.astype(bool)
    tp = int((g[use.index] & orc & use).sum())
    fp = int((g[use.index] & ~orc & use).sum())
    fn = int((~g[use.index] & orc & use).sum())
    print(f"\nvs oracle ({a.oracle}): TP={tp} FP={fp} FN={fn} "
          f"precision={tp / max(tp + fp, 1):.2f} recall={tp / max(tp + fn, 1):.2f}")
    print("(the oracle was built for lag 1; comparing other lags to it is only indicative)")
else:
    print("oracle file not found:", op)