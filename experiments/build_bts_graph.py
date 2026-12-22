import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/content/drive/MyDrive/DriftGuard-BTS")
ap.add_argument("--out", default="data/bts_graph.npz")
ap.add_argument("--min_arr", type=int, default=100)
ap.add_argument("--q", type=float, default=0.75)
ap.add_argument("--train_last", type=int, default=24)
a = ap.parse_args()

COLS = ["Origin", "Dest", "Distance", "DepDelay", "ArrDelay", "ArrDel15", "Cancelled", "Diverted"]
months = [(y, m) for y in range(2018, 2022) for m in range(1, 13)]
stats, routes = {}, {}
for k, (y, m) in enumerate(months, start=1):
    df = pd.read_parquet(os.path.join(a.src, f"{y}_{m:02d}.parquet"), columns=COLS)
    df["arr_c"] = df.ArrDelay.clip(-30, 300)
    df["dep15"] = np.where(df.DepDelay.notna(), (df.DepDelay > 15).astype(float), np.nan)
    ok = (df.Cancelled == 0) & (df.Diverted == 0) & df.ArrDel15.notna()
    arr = df[ok].groupby("Dest").agg(arrivals=("ArrDel15", "size"), arr15=("ArrDel15", "mean"),
                                     arr_delay=("arr_c", "mean"))
    dep = df.groupby("Origin").agg(deps=("Cancelled", "size"), cancel=("Cancelled", "mean"),
                                   divert=("Diverted", "mean"), dist=("Distance", "mean"),
                                   dep15=("dep15", "mean"))
    stats[k] = arr.join(dep, how="outer")
    rt = df[["Origin", "Dest"]].drop_duplicates()
    routes[k] = rt[rt.Origin != rt.Dest]
    print("read", y, m, flush=True)

vals = pd.concat([stats[k].loc[stats[k].arrivals.fillna(0) >= a.min_arr, "arr15"]
                  for k in range(2, a.train_last + 1)])
thr = float(vals.quantile(a.q))
print(f"high-delay threshold (q={a.q}, train periods 2-{a.train_last}) = {thr:.4f}")

xs, ys, labs, tss, eis, names, summ, off = [], [], [], [], [], [], [], 0
for t in range(2, 49):
    prev, cur = stats[t - 1], stats[t]
    nodes = prev.index[prev.arrivals.fillna(0) >= a.min_arr]
    p, rt = prev.loc[nodes], routes[t - 1]
    outd = rt.groupby("Origin").size().reindex(nodes).fillna(0).values
    ind = rt.groupby("Dest").size().reindex(nodes).fillna(0).values
    f = np.column_stack([np.log1p(p.arrivals.fillna(0)), p.arr15.fillna(0), p.arr_delay.fillna(0),
                         np.log1p(p.deps.fillna(0)), p.cancel.fillna(0), p.divert.fillna(0),
                         np.log1p(p.dist.fillna(0)), p.dep15.fillna(0), np.log1p(outd), np.log1p(ind)])
    c = cur.reindex(nodes)
    lab = (c.arrivals.fillna(0) >= a.min_arr).values
    y = (c.arr15 > thr).values.astype(int) * lab
    idx = {n: i for i, n in enumerate(nodes)}
    keep = rt[rt.Origin.isin(nodes) & rt.Dest.isin(nodes)]
    s, d = keep.Origin.map(idx).values, keep.Dest.map(idx).values
    pairs = np.unique(np.sort(np.column_stack([s, d]), axis=1), axis=0)
    ei_t = np.concatenate([pairs.T, pairs[:, ::-1].T], 1) + off
    xs.append(f); ys.append(y); labs.append(lab); tss.append(np.full(len(nodes), t))
    eis.append(ei_t); names += list(nodes); off += len(nodes)
    ym = months[t - 1]
    summ.append(dict(t=t, month=f"{ym[0]}-{ym[1]:02d}", nodes=len(nodes), labelled=int(lab.sum()),
                     high_delay_rate=round(float(y[lab].mean()), 3) if lab.any() else np.nan,
                     routes=len(pairs)))

x, y, lab, ts = np.concatenate(xs), np.concatenate(ys), np.concatenate(labs), np.concatenate(tss)
ei = np.concatenate(eis, 1)
tr = ts <= a.train_last
mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6          # train-only scaling
x = np.clip((x - mu) / sd, -5, 5).astype(np.float32)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
np.savez_compressed(a.out, x=x, y=y, lab=lab, ts=ts, ei=ei, airport=np.array(names), thr=thr)
sm = pd.DataFrame(summ)
print(sm.to_string(index=False))
sm.to_csv(os.path.splitext(a.out)[0] + "_summary.csv", index=False)
print("saved", a.out, " nodes", len(x), " edges", ei.shape[1])