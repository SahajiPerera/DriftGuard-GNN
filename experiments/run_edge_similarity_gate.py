import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from protocol import build_protocol

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--feat", default="x", choices=["x", "x_raw"])
ap.add_argument("--q", type=float, default=0.95)
args = ap.parse_args()

def np_(a):
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

splits, _ = build_protocol("data")

def edge_sims(sp):
    x = np_(sp[args.feat]).astype(np.float32)
    ei = np_(sp["edge_index"])
    t = np_(sp["timestep"])
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    cos = (xn[ei[0]] * xn[ei[1]]).sum(1)
    return (cos + 1) / 2, t[ei[0]]          # s in [0,1], edge timestep

# per-timestep edge similarities
sims = {}
for name in ("fit", "val", "test"):
    s, t = edge_sims(splits[name])
    for tt in np.unique(t):
        sims[int(tt)] = s[t == tt]

dev_t = sorted(t for t in sims if t <= 34)
mon_t = sorted(t for t in sims if t >= 35)
pool = lambda ts: np.concatenate([sims[t] for t in ts])
ref_all = pool(dev_t)

# null: each dev timestep vs pooled dev EXCLUDING itself (avoids in-sample bias)
null = np.array([wasserstein_distance(sims[t], pool([u for u in dev_t if u != t]))
                 for t in dev_t])
stat = np.array([wasserstein_distance(sims[t], ref_all) for t in mon_t])

thr = np.quantile(null, args.q)
p = [(np.sum(null >= s) + 1) / (len(null) + 1) for s in stat]
df = pd.DataFrame({"timestep": mon_t, "n_edges": [len(sims[t]) for t in mon_t],
                   "stat": stat, "p_value": p})
df["fired"] = df.stat > thr
df["fired_2_in_row"] = df.fired & df.fired.shift(1, fill_value=False)

print(f"Null (dev t={dev_t[0]}-{dev_t[-1]}, n={len(null)}): "
      f"mean={null.mean():.4f} max={null.max():.4f} thr={thr:.4f}")
print(df.round(4).to_string(index=False))
print("\nFirst alarm:", df.timestep[df.fired].min() if df.fired.any() else "none")
df.to_csv(os.path.join(args.out, "gate_edge_similarity.csv"), index=False)