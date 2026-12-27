import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import metrics, pick_threshold
from recal.edge_reliability import edge_sim, to_bin, estimate_r, N_BINS
from recal.reweighted_gnn import RWGNN, with_self_loops, predict
from recal.threshold import correct

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["elliptic", "bts"], default="elliptic")
ap.add_argument("--npz", default="data/bts_graph.npz")
ap.add_argument("--seeds", type=int, nargs="+", default=[42])
ap.add_argument("--lag", type=int, default=1)
ap.add_argument("--window", type=int, default=5)
ap.add_argument("--n_min", type=int, default=30)
ap.add_argument("--base_epochs", type=int, default=200)
ap.add_argument("--base_all", action="store_true",
                help="train the base on fit+val (t<=val_max), fixed epochs, threshold 0.5")
ap.add_argument("--ft_epochs", type=int, default=60)
ap.add_argument("--ft_lr", type=float, default=0.005)
ap.add_argument("--min_pos", type=int, default=20)
ap.add_argument("--out", default="results/gates")
a = ap.parse_args()
L = max(a.lag, 1)

# ---------- data (same layout and undirected handling as run_reweighted) ----------
if a.dataset == "elliptic":
    from protocol import build_protocol
    from recal.graph_data import load_global, _np
    splits, _ = build_protocol("data")
    x, y, lab, ts, ei = load_global(splits)
    fit_max = int(_np(splits["fit"]["timestep"]).max())
    val_max, lo, hi = 34, 35, 49
    WIN = {"t35_42": (35, 42), "t43_49": (43, 49), "t35_49": (35, 49)}
    n_dir = ei.shape[1]
    ei = np.concatenate([ei, ei[::-1]], axis=1)
else:
    z = np.load(a.npz)
    x, y, lab, ts, ei = z["x"], z["y"], z["lab"].astype(bool), z["ts"], z["ei"]
    fit_max, val_max, lo, hi = 18, 24, 25, 48
    WIN = {"2020JanFeb": (25, 26), "2020Mar-Jun": (27, 30), "2020Jul-Dec": (31, 36), "2021": (37, 48)}
    n_dir = ei.shape[1]
y = np.where(lab, y, 0).astype(np.int64)
test_ts = list(range(lo, hi + 1))
print(f"{a.dataset}: nodes={len(x)} edges={ei.shape[1]} fit<=t{fit_max} val<=t{val_max} test t{lo}-{hi} lag={L}")

sim = edge_sim(x, ei)
bins = to_bin(sim)
edge_t = ts[ei[0]]
ys, yd, ls, ld = y[ei[0]], y[ei[1]], lab[ei[0]], lab[ei[1]]
fit_m = lab & (ts <= fit_max)
val_m = lab & (ts > fit_max) & (ts <= val_max)
tm = {t: lab & (ts == t) for t in test_ts}


def est(t, L_, window, prev=None):
    return estimate_r(sim[:n_dir], edge_t[:n_dir], ys[:n_dir], yd[:n_dir], ls[:n_dir], ld[:n_dir],
                      t, L_, window, N_BINS, a.n_min, prev=prev)[0]


r_dev = est((val_max if a.base_all else fit_max) + 1, 1, 10**6)
print("r_dev:", np.round(r_dev, 2))

dev = "cuda" if torch.cuda.is_available() else "cpu"
X = torch.tensor(x, dtype=torch.float32, device=dev)
EI = torch.tensor(ei, dtype=torch.long, device=dev)
Y = torch.tensor(y, dtype=torch.long, device=dev)
ONES = np.ones(ei.shape[1], dtype=np.float32)


def class_w(mask_np):
    pos = max(int(y[mask_np].sum()), 1)
    return torch.tensor([1.0, min((mask_np.sum() - pos) / pos, 5.0)], device=dev).float()


def train(model, w_np, mask_np, epochs, lr, val_np=None):
    w = torch.tensor(w_np, dtype=torch.float32, device=dev)
    ei_s, w_s = with_self_loops(EI, w, X.size(0))
    m = torch.tensor(mask_np, device=dev)
    cw = class_w(mask_np)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best, state = -1.0, None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(X, ei_s, w_s)[m], Y[m], weight=cw).backward()
        opt.step()
        if val_np is not None and ep % 5 == 4:
            p = predict(model, X, EI, w_np)
            s = metrics(y[val_np], p[val_np], 0.5)["auprc"]
            if s > best:
                best, state = s, copy.deepcopy(model.state_dict())
    if state is not None:
        model.load_state_dict(state)
    return model


def make_base(seed, w_np):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if a.base_all:
        return train(RWGNN(X.size(1)).to(dev), w_np, lab & (ts <= val_max), a.base_epochs, 0.01, None)
    return train(RWGNN(X.size(1)).to(dev), w_np, fit_m, a.base_epochs, 0.01, val_m)


def stitch(per_t):
    p = np.zeros(len(y))
    for t, pt in per_t.items():
        m = ts == t
        p[m] = pt[m]
    return p


rows = []
for seed in a.seeds:
    w_dev = r_dev[bins].astype(np.float32)
    base_plain, base_rw = make_base(seed, ONES), make_base(seed, w_dev)
    p_plain = predict(base_plain, X, EI, ONES)
    tau = 0.5 if a.base_all else pick_threshold(y[val_m], p_plain[val_m])
    pi_ref = float(y[val_m].mean())
    print(f"seed {seed}: tau={tau:.2f} pi_ref={pi_ref:.3f}", flush=True)

    P = {"static": p_plain}
    # prior correction on the frozen model: labelled prior of timestep t-L only
    pc, pi_last = {}, pi_ref
    for t in test_ts:
        s = t - L
        if s in tm and tm[s].sum() >= a.min_pos:
            pi_last = float(y[tm[s]].mean())
        pc[t] = correct(p_plain, pi_last, pi_ref)
    P["static_prior"] = stitch(pc)

    # edge weights updated each t, classifier frozen
    r_cur, rw_only = r_dev.copy(), {}
    for t in test_ts:
        r_cur = est(t, L, a.window, prev=r_cur)
        rw_only[t] = predict(base_rw, X, EI, r_cur[bins].astype(np.float32))
    P["rw_only"] = stitch(rw_only)

    # retraining: fine-tune on all labels that have arrived (ts <= t-L)
    for name, base, use_w in (("retrain_plain", base_plain, False), ("retrain_rw", base_rw, True)):
        mdl, r_cur, per_t = copy.deepcopy(base), r_dev.copy(), {}
        for t in test_ts:
            if use_w:
                r_cur = est(t, L, a.window, prev=r_cur)
                w_np = r_cur[bins].astype(np.float32)
            else:
                w_np = ONES
            seen = lab & (ts <= t - L)
            mdl = train(mdl, w_np, seen, a.ft_epochs, a.ft_lr)
            per_t[t] = predict(mdl, X, EI, w_np)
        P[name] = stitch(per_t)
        print("  done", name, flush=True)

    for name, p in P.items():
        for wname, (t0, t1) in WIN.items():
            m = np.zeros(len(y), bool)
            for t in range(t0, t1 + 1):
                m |= tm[t]
            r = metrics(y[m], p[m], tau)
            rows.append(dict(seed=seed, setting=name, window=wname, n_pos=int(y[m].sum()),
                             flagged=int((p[m] >= tau).sum()), auprc=r["auprc"], f1=r["f1"],
                             precision=r["precision"], recall=r["recall"]))

df = pd.DataFrame(rows)
os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, f"retrain_gnn_{a.dataset}{'_baseall' if a.base_all else ''}.csv"), index=False)
g = df.groupby(["window", "setting"])[["auprc", "f1", "precision", "recall", "flagged"]].mean().round(3)
print(g.to_string())