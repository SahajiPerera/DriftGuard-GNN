import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import metrics, pick_threshold
from recal.edge_reliability import edge_sim, to_bin, estimate_r, N_BINS
from recal.reweighted_gnn import train_model, predict

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["elliptic", "bts"], default="elliptic")
ap.add_argument("--npz", default="data/bts_graph.npz")
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
ap.add_argument("--lag", type=int, default=1)
ap.add_argument("--window", type=int, default=5)
ap.add_argument("--n_min", type=int, default=30)
ap.add_argument("--period", type=int, default=5)
ap.add_argument("--margin", type=float, default=0.05)
ap.add_argument("--frac", type=float, default=0.5)
ap.add_argument("--min_pos", type=int, default=20)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--out", default="results/gates")
a = ap.parse_args()

if a.dataset == "elliptic":
    from protocol import build_protocol
    from recal.graph_data import load_global, _np
    splits, _ = build_protocol("data")
    x, y, lab, ts, ei = load_global(splits)
    fit_max = int(_np(splits["fit"]["timestep"]).max())
    val_max, lo, hi = 34, 35, 49
    WIN = {"t35_42": (35, 42), "t43_49": (43, 49)}
else:
    z = np.load(a.npz)
    x, y, lab, ts, ei = z["x"], z["y"], z["lab"].astype(bool), z["ts"], z["ei"]
    fit_max, val_max, lo, hi = 18, 24, 25, 48
    WIN = {"2020JanFeb": (25, 26), "2020Mar-Jun": (27, 30),
           "2020Jul-Dec": (31, 36), "2021": (37, 48)}
y = np.where(lab, y, 0).astype(np.int64)
n_dir = ei.shape[1]
if a.dataset == "elliptic":          # undirected messages, same as the baselines
    ei = np.concatenate([ei, ei[::-1]], axis=1)
    WIN["t35_49"] = (35, 49)         # pooled test, comparable to baseline table
test_ts = list(range(lo, hi + 1))
val_ts = list(range(fit_max + 1, val_max + 1))
print(f"{a.dataset}: nodes={len(x)} edges={ei.shape[1]} fit<=t{fit_max} val<=t{val_max} test t{lo}-{hi}")

sim = edge_sim(x, ei)
bins = to_bin(sim)
edge_t = ts[ei[0]]
ys, yd, ls, ld = y[ei[0]], y[ei[1]], lab[ei[0]], lab[ei[1]]
fit_m, val_m = lab & (ts <= fit_max), lab & (ts > fit_max) & (ts <= val_max)
tm = {t: lab & (ts == t) for t in val_ts + test_ts}

# trust learned once, from fit-period labels only
r_dev, cnt = estimate_r(sim[:n_dir], edge_t[:n_dir], ys[:n_dir], yd[:n_dir], ls[:n_dir], ld[:n_dir], fit_max + 1, 1, 10**6, N_BINS, a.n_min)
print("r_dev per bin:", np.round(r_dev, 2), " edges per bin:", cnt)


def edge_w(r_by_t):
    R = np.tile(r_dev, (int(ts.max()) + 2, 1))
    for t, r in r_by_t.items():
        R[t] = r
    return R[edge_t, bins].astype(np.float32)


def schedule(update_at):
    r_cur, out = r_dev.copy(), {}
    for t in test_ts:
        if t in update_at:
            r_cur, _ = estimate_r(sim[:n_dir], edge_t[:n_dir], ys[:n_dir], yd[:n_dir], ls[:n_dir], ld[:n_dir], t, a.lag, a.window,
                                  N_BINS, a.n_min, prev=r_cur)
        out[t] = r_cur.copy()
    return out


def ap_t(p, t):
    return metrics(y[tm[t]], p[tm[t]], 0.5)["auprc"]


def lagperf_updates(p):
    ref_vals = [v for v in (ap_t(p, t) for t in val_ts if y[tm[t]].sum() >= a.min_pos)
                if not np.isnan(v)]
    ref, state, upd, L = float(np.median(ref_vals)), False, set(), max(a.lag, 1)
    for t in test_ts:
        s = t - L
        if s > fit_max and s in tm and y[tm[s]].sum() >= a.min_pos:
            state = ap_t(p, s) < a.frac * ref
        if state:
            upd.add(t)
    return upd


dev = "cuda" if torch.cuda.is_available() else "cpu"
X = torch.tensor(x, dtype=torch.float32, device=dev)
EI = torch.tensor(ei, dtype=torch.long, device=dev)
Y = torch.tensor(y, dtype=torch.long, device=dev)
TR, VA = torch.tensor(fit_m, device=dev), torch.tensor(val_m, device=dev)

rows = []
for seed in a.seeds:
    model = train_model(X, EI, edge_w({}), Y, TR, VA, seed, a.epochs, dev)
    p_static = predict(model, X, EI, edge_w({}))
    tau = pick_threshold(y[val_m], p_static[val_m])
    p_alw = predict(model, X, EI, edge_w(schedule(set(test_ts))))
    gain = {t: ap_t(p_alw, t) - ap_t(p_static, t) for t in test_ts if y[tm[t]].sum() >= a.min_pos}
    settings = {
        "static": (set(), p_static),
        "always": (set(test_ts), p_alw),
        "periodic": ({t for t in test_ts if (t - lo) % a.period == 0}, None),
        "gated_lagperf": (lagperf_updates(p_static), None),
        "oracle": ({t for t, g in gain.items() if g > a.margin}, None),
    }
    for name, (upd, p) in settings.items():
        if p is None:
            p = predict(model, X, EI, edge_w(schedule(upd)))
        for w, (t0, t1) in WIN.items():
            m = np.zeros_like(lab)
            for t in range(t0, t1 + 1):
                m |= tm[t]
            r = metrics(y[m], p[m], tau)
            rows.append(dict(seed=seed, setting=name, window=w, n_updates=len(upd),
                             auprc=r["auprc"], f1=r["f1"], precision=r["precision"], recall=r["recall"]))
    print(f"seed {seed}: tau={tau:.2f} oracle fires at {sorted(settings['oracle'][0])} "
          f"gated fires at {sorted(settings['gated_lagperf'][0])}", flush=True)

df = pd.DataFrame(rows)
os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, f"reweighted_{a.dataset}.csv"), index=False)
print(df.groupby(["setting", "window"])[["auprc", "f1"]].agg(["mean", "std"]).round(3).to_string())
print("\nupdates per setting:", df.groupby("setting").n_updates.mean().round(1).to_dict())