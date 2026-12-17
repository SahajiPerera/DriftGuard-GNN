import argparse, os
import numpy as np, pandas as pd
from river.drift import ADWIN

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True, help="results dir that contains preds/")
ap.add_argument("--model", default="rf_all_seed42")
ap.add_argument("--q", type=float, default=0.95)
args = ap.parse_args()

d = np.load(os.path.join(args.res, "preds", f"{args.model}.npz"))

def mean_entropy(p, t):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    H = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return pd.Series(H).groupby(t).mean()

H_val = mean_entropy(d["p_val"], d["t_val"])
H_test = mean_entropy(d["p_test"], d["t_test"])
H_all = pd.concat([H_val, H_test]).sort_index()
mon = H_test.index.values  # t35-49

def finish(name, df):
    df["fired_2_in_row"] = df.fired & df.fired.shift(1, fill_value=False)
    df.to_csv(os.path.join(args.res, f"gate_{name}_{args.model}.csv"), index=False)
    print(f"\n[{name}]")
    print(df.round(4).to_string(index=False))
    first = df.timestep[df.fired].min() if df.fired.any() else "none"
    print("first alarm:", first)

# 1) Entropy: |H_t - mean(H_val)|, null = val timesteps
mu = H_val.mean()
null = (H_val - mu).abs().values
stat = (H_test - mu).abs().values
thr = np.quantile(null, args.q)
p = [(np.sum(null >= s) + 1) / (len(null) + 1) for s in stat]
df = pd.DataFrame({"timestep": mon, "stat": stat, "p_value": p})
df["fired"] = df.stat > thr
finish("entropy", df)

# 2) Sliding-window fallback: z-score vs previous 5 timesteps
z = []
for t in mon:
    w = H_all[H_all.index < t].iloc[-5:]
    z.append(abs(H_all[t] - w.mean()) / (w.std() + 1e-9))
df = pd.DataFrame({"timestep": mon, "stat": z})
df["fired"] = df.stat > 2.0
finish("sliding", df)

# 3) ADWIN on the same entropy stream (val history first, then test)
ad, fired = ADWIN(delta=0.002), {}
for t, x in H_all.items():
    ad.update(x)
    fired[t] = ad.drift_detected
df = pd.DataFrame({"timestep": mon, "fired": [fired[t] for t in mon]})
finish("adwin", df)