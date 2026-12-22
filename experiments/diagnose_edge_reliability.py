import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from protocol import build_protocol
from recal.graph_data import load_global
from recal.edge_reliability import edge_sim, to_bin, N_BINS

splits, _ = build_protocol("data")
x, y, lab, ts, ei = load_global(splits)
sim = edge_sim(x, ei)
et = ts[ei[0]]
both = lab[ei[0]] & lab[ei[1]]
same = (y[ei[0]] == y[ei[1]])
ill = (y[ei[0]] == 1) & (y[ei[1]] == 1)

windows = {"dev t1-34": (1, 34), "t35-42": (35, 42), "t43-49": (43, 49)}
rows = []
for wname, (lo, hi) in windows.items():
    m = both & (et >= lo) & (et <= hi)
    b = to_bin(sim[m], N_BINS)
    for k in range(N_BINS):
        mk = b == k
        n = int(mk.sum())
        rows.append(dict(window=wname, bin=k, n_edges=n,
                         r_b=same[m][mk].mean() if n else np.nan,
                         illicit_pair_share=ill[m][mk].mean() if n else np.nan))
df = pd.DataFrame(rows)
print(df.pivot(index="bin", columns="window", values="r_b").round(3).to_string())
print()
print(df.pivot(index="bin", columns="window", values="n_edges").to_string())
print()
for wname, (lo, hi) in windows.items():
    m = both & (et >= lo) & (et <= hi)
    print(f"{wname}: labelled edges={int(m.sum())}  overall homophily={same[m].mean():.3f}  "
          f"illicit-illicit share={ill[m].mean():.4f}")