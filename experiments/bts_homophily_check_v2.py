import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recal.edge_reliability import edge_sim, to_bin, N_BINS

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="data/bts_graph.npz")
ap.add_argument("--min_bin_edges", type=int, default=200)
ap.add_argument("--delta", type=float, default=0.10)
ap.add_argument("--min_bins", type=int, default=2)
ap.add_argument("--out", default="results/gates")
a = ap.parse_args()

z = np.load(a.npz)
x, y, lab, ts, ei = z["x"], z["y"], z["lab"].astype(bool), z["ts"], z["ei"]
sim = edge_sim(x, ei)
b, et = to_bin(sim), ts[ei[0]]
both = lab[ei[0]] & lab[ei[1]]
same = (y[ei[0]] == y[ei[1]]).astype(float)

# chance agreement per period from that period's labelled base rate
chance = np.full(int(ts.max()) + 2, np.nan)
for t in np.unique(ts):
    nm = lab & (ts == t)
    if nm.sum() >= 20:
        p = y[nm].mean()
        chance[t] = p * p + (1 - p) ** 2
c_e = chance[et]
ok = both & ~np.isnan(c_e)
d = same - c_e                              # edge-level excess over random mixing

W = {"train t2-24": (2, 24), "2020 Jan-Feb": (25, 26), "2020 Mar-Jun": (27, 30),
     "2020 Jul-Dec": (31, 36), "2021": (37, 48)}


def per_bin(lo, hi):
    m = ok & (et >= lo) & (et <= hi)
    n = np.bincount(b[m], minlength=N_BINS) / 2.0          # edges stored in both directions
    cnt = np.maximum(n * 2, 1)
    mean = np.bincount(b[m], weights=d[m], minlength=N_BINS) / cnt
    sq = np.bincount(b[m], weights=d[m] ** 2, minlength=N_BINS) / cnt
    se = np.sqrt(np.maximum(sq - mean ** 2, 0) / np.maximum(n, 1))
    mean = np.where(n > 0, mean, np.nan)
    return mean, se, n, float(d[m].mean()) if m.any() else np.nan


tr_mean, tr_se, tr_n, tr_all = per_bin(*W["train t2-24"])
print(f"train overall excess = {tr_all:.3f}   edges per bin (train, unique) = {tr_n.astype(int).tolist()}")
rows, go, tabs = [], False, {"train t2-24": tr_mean}
for name, (lo, hi) in W.items():
    mean, se, n, allx = per_bin(lo, hi)
    tabs[name] = mean
    if name.startswith("train"):
        continue
    use = (tr_n >= a.min_bin_edges) & (n >= a.min_bin_edges)
    diff = mean - tr_mean
    thr = np.maximum(a.delta, 3 * np.sqrt(se ** 2 + tr_se ** 2))
    changed = use & (np.abs(diff) > thr)
    flag = int(np.nansum(changed)) >= a.min_bins
    go |= flag
    rows.append(dict(window=name, overall_excess=allx, d_overall=allx - tr_all,
                     bins_compared=int(use.sum()), bins_changed=int(np.nansum(changed)), flag=flag))
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))
print("\nmean excess per bin (edge-level, base-rate adjusted):")
print(pd.DataFrame(tabs).round(3).to_string())
print("\n==>", "GO (v2): base-rate-adjusted edge trust changes in >= %d bins" % a.min_bins if go
      else "NO-GO (v2): no base-rate-adjusted change in >= %d bins; BTS edge trust is stable" % a.min_bins)
os.makedirs(a.out, exist_ok=True)
res.to_csv(os.path.join(a.out, "bts_homophily_v2_windows.csv"), index=False)
pd.DataFrame(tabs).to_csv(os.path.join(a.out, "bts_homophily_v2_bins.csv"))
