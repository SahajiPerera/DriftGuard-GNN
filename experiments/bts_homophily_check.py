import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recal.edge_reliability import edge_sim, to_bin, N_BINS

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="data/bts_graph.npz")
ap.add_argument("--min_bin_edges", type=int, default=200)
ap.add_argument("--delta", type=float, default=0.10)
ap.add_argument("--out", default="results/gates")
a = ap.parse_args()

z = np.load(a.npz)
x, y, lab, ts, ei = z["x"], z["y"], z["lab"].astype(bool), z["ts"], z["ei"]
sim, b, et = edge_sim(x, ei), to_bin(edge_sim(x, ei)), ts[ei[0]]
both = lab[ei[0]] & lab[ei[1]]
same = y[ei[0]] == y[ei[1]]

rows = []
for t in range(2, 49):
    m, nm = both & (et == t), lab & (ts == t)
    if m.sum() < 50 or nm.sum() < 20:
        continue
    p = y[nm].mean()
    h = same[m].mean()
    ch = p * p + (1 - p) ** 2
    rows.append(dict(t=t, labelled=int(nm.sum()), edges=int(m.sum()), high_rate=p,
                     homophily=h, chance=ch, excess=h - ch))
per = pd.DataFrame(rows)
print(per.round(3).to_string(index=False))

W = {"train t2-24": (2, 24), "2020 Jan-Feb": (25, 26), "2020 Mar-Jun": (27, 30),
     "2020 Jul-Dec": (31, 36), "2021": (37, 48)}


def rb(lo, hi):
    m = both & (et >= lo) & (et <= hi)
    n = np.bincount(b[m], minlength=N_BINS)
    s = np.bincount(b[m], weights=same[m].astype(float), minlength=N_BINS)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


tr_rows = per[per.t.between(2, 24)]
tr_exc, tr_sd = tr_rows.excess.mean(), tr_rows.excess.std()
tr_r, tr_n = rb(2, 24)
thresh = max(a.delta, 2 * tr_sd)
print(f"\ntrain excess mean={tr_exc:.3f} sd={tr_sd:.3f}  -> excess flag if |change| > {thresh:.3f}")

go, out = False, []
for name, (lo, hi) in W.items():
    w = per[per.t.between(lo, hi)]
    if w.empty:
        continue
    r, n = rb(lo, hi)
    ok = (tr_n >= a.min_bin_edges) & (n >= a.min_bin_edges)
    dbins = int((np.abs(r - tr_r)[ok] > a.delta).sum())
    d_exc = w.excess.mean() - tr_exc
    flag = (name != "train t2-24") and (abs(d_exc) > thresh or dbins >= 2)
    go |= flag
    out.append(dict(window=name, high_rate=w.high_rate.mean(), homophily=w.homophily.mean(),
                    excess=w.excess.mean(), d_excess=d_exc, bins_compared=int(ok.sum()),
                    bins_changed=dbins, flag=flag))
res = pd.DataFrame(out)
print(res.round(3).to_string(index=False))
print("\nr_b per bin (train vs windows):")
print(pd.DataFrame({k: rb(*v)[0] for k, v in W.items()}).round(2).to_string())
print("\nedges per bin (train):", tr_n.tolist())
print("\n==>", "GO: edge trust changes over time on BTS" if go else
      "NO-GO: no change beyond the pre-set rule; talk to supervisor (null result, or Elliptic2/AMLSim)")

os.makedirs(a.out, exist_ok=True)
per.to_csv(os.path.join(a.out, "bts_homophily_per_period.csv"), index=False)
res.to_csv(os.path.join(a.out, "bts_homophily_windows.csv"), index=False)