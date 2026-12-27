import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import baselines
from protocol import build_protocol
from evaluate import metrics, pick_threshold

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
ap.add_argument("--trees", type=int, default=100)
ap.add_argument("--lag", type=int, default=1)
ap.add_argument("--period", type=int, default=5)
ap.add_argument("--margin", type=float, default=0.05)
ap.add_argument("--frac", type=float, default=0.5)
ap.add_argument("--min_pos", type=int, default=20)
ap.add_argument("--out", default="results/gates")
a = ap.parse_args()
L = max(a.lag, 1)
os.makedirs(a.out, exist_ok=True)

splits, _ = build_protocol("data")
Xs, ys, ts = [], [], []
for s in ("fit", "val", "test"):
    sp = splits[s]
    lab = sp["labelled"]
    Xs.append(np.asarray(baselines._xy(sp, None)[0]))
    ys.append(np.asarray(sp["y"])[lab])
    ts.append(np.asarray(sp["timestep"])[lab])
X, y, t = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ts)
print("labelled rows:", len(y), " timesteps:", t.min(), "-", t.max(), " lag:", L)

TEST_T = list(range(35, 50))
WIN = {"t35_42": (35, 42), "t43_49": (43, 49)}
rows = []

for seed in a.seeds:
    def fit(mask):
        return RandomForestClassifier(n_estimators=a.trees, n_jobs=-1,
                                      random_state=seed).fit(X[mask], y[mask])

    cache = {}

    def model_at(u):
        """Model deployed after an update at time u; None = static (trained on t<=34).
        An update uses everything known at deployment (t<=34) plus labels that have arrived (<= u-L)."""
        key = "static" if u is None else u
        if key not in cache:
            cache[key] = fit(t <= 34 if u is None else t <= max(34, u - L))
        return cache[key]

    def proba(mdl, tt):
        return mdl.predict_proba(X[t == tt])[:, 1]

    def ap_of(p, tt):
        m = t == tt
        return metrics(y[m], p, 0.5)["auprc"], int(y[m].sum())

    # reference AUPRC and val-tuned threshold: model trained on t<=28, scored on t29-34
    m28 = fit(t <= 28)
    vm = (t >= 29) & (t <= 34)
    tau = pick_threshold(y[vm], m28.predict_proba(X[vm])[:, 1])
    refs = [metrics(y[t == s], m28.predict_proba(X[t == s])[:, 1], 0.5)["auprc"]
            for s in range(29, 35) if y[t == s].sum() >= a.min_pos]
    ref = float(np.median(refs))
    print(f"seed {seed}: val-tuned tau={tau:.2f}  reference AUPRC={ref:.3f}  "
          f"gate below {a.frac * ref:.3f}", flush=True)

    # oracle: update at t if a refit beats the static model at t by more than the margin
    oracle_upd = {}
    for tt in TEST_T:
        ps, n = ap_of(proba(model_at(None), tt), tt)
        pr, _ = ap_of(proba(model_at(tt), tt), tt)
        oracle_upd[tt] = bool(n >= a.min_pos and (pr - ps) > a.margin)

    def run(name):
        deployed, state, upd_list, preds, aps = None, False, [], {}, {}
        for tt in TEST_T:
            if name == "always":
                upd = True
            elif name == "periodic":
                upd = (tt - 35) % a.period == 0
            elif name == "oracle":
                upd = oracle_upd[tt]
            elif name == "gated":
                s = tt - L
                if s in aps and aps[s][1] >= a.min_pos:
                    state = aps[s][0] < a.frac * ref
                upd = state
            else:
                upd = False
            if upd:
                deployed = tt
                upd_list.append(tt)
            p = proba(model_at(deployed), tt)
            preds[tt] = p
            aps[tt] = ap_of(p, tt)
        return preds, upd_list

    store = {}
    for name in ("static", "always", "periodic", "gated", "oracle"):
        preds, upd = run(name)
        store[name] = np.concatenate([preds[tt] for tt in TEST_T])
        print(f"  {name:9s} updates={len(upd):2d} at {upd}", flush=True)
        for wname, (t0, t1) in WIN.items():
            yy = np.concatenate([y[t == tt] for tt in range(t0, t1 + 1)])
            pp = np.concatenate([preds[tt] for tt in range(t0, t1 + 1)])
            row = dict(seed=seed, policy=name, window=wname, n_updates=len(upd),
                       auprc=metrics(yy, pp, 0.5)["auprc"], f1_val=metrics(yy, pp, tau)["f1"])
            for thr in (0.3, 0.4, 0.5):
                row[f"f1_{thr}"] = metrics(yy, pp, thr)["f1"]
            rows.append(row)

    np.savez_compressed(os.path.join(a.out, f"rf_policy_preds_seed{seed}_lag{L}.npz"),
                        y=np.concatenate([y[t == tt] for tt in TEST_T]),
                        t=np.concatenate([t[t == tt] for tt in TEST_T]), tau=tau, **store)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, f"rf_policies_lag{L}.csv"), index=False)
cols = ["auprc", "f1_val", "f1_0.3", "f1_0.4", "f1_0.5"]
g = df.groupby(["window", "policy"])[cols + ["n_updates"]].agg(["mean", "std"]).round(3)
print(g.to_string())