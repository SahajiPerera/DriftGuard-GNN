import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--lag", type=int, default=1)
ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args()

PAIRS = [("gated", "always"), ("gated", "static"), ("always", "static"),
         ("oracle", "gated"), ("periodic", "gated")]
WIN = {"t35_42": (35, 42), "t43_49": (43, 49)}

print(f"McNemar (exact) at threshold {a.thr}, per seed. 'illicit' = illicit nodes only (recall).")
print("Nodes within a timestep are not independent, so treat p-values as indicative.")
for f in sorted(glob.glob(os.path.join(a.res, f"rf_policy_preds_seed*_lag{a.lag}.npz"))):
    z = np.load(f)
    seed = os.path.basename(f).split("seed")[1].split("_")[0]
    for wname, (t0, t1) in WIN.items():
        win = (z["t"] >= t0) & (z["t"] <= t1)
        for sub in ("all", "illicit"):
            m = win & (z["y"] == 1) if sub == "illicit" else win
            y = z["y"][m]
            for A, B in PAIRS:
                ca = (z[A][m] >= a.thr).astype(int) == y
                cb = (z[B][m] >= a.thr).astype(int) == y
                b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
                p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
                print(f"seed {seed} {wname} {sub:7s} {A:8s} vs {B:8s} A-only={b:5d} B-only={c:5d} p={p:.4g}")

df = pd.read_csv(os.path.join(a.res, f"rf_policies_lag{a.lag}.csv"))
print("\nWelch t-test and Cohen's d across seeds (3 seeds: indicative only)")
for w in WIN:
    for metric in ("auprc", "f1_val", "f1_0.5"):
        for A, B in PAIRS:
            xa = df[(df.window == w) & (df.policy == A)].sort_values("seed")[metric].values
            xb = df[(df.window == w) & (df.policy == B)].sort_values("seed")[metric].values
            t, p = stats.ttest_ind(xa, xb, equal_var=False)
            sp = np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)
            d = (xa.mean() - xb.mean()) / sp if sp > 0 else np.nan
            print(f"{w} {metric:7s} {A:8s} vs {B:8s} diff={xa.mean() - xb.mean():+.3f} t={t:.2f} p={p:.3g} d={d:.2f}")
