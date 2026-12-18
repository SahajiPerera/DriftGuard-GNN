import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True, help="Drive results dir with retrain_oracle_rf.csv")
ap.add_argument("--gates", default="results/gates")
ap.add_argument("--lag", default="L=0", help="which retraining setting is the update")
ap.add_argument("--metric", default="auprc", choices=["auprc", "f1"])
ap.add_argument("--margin", type=float, default=0.05)
ap.add_argument("--min_illicit", type=int, default=20)
ap.add_argument("--thr", type=float, default=0.3, help="threshold used when metric=f1")
ap.add_argument("--model", default="rf_all_seed42", help="suffix of the entropy/sliding/adwin CSVs")
a = ap.parse_args()

r = pd.read_csv(os.path.join(a.res, "retrain_oracle_rf.csv"))
if a.metric == "f1":
    r = r[r.thr == a.thr]
else:
    r = r[r.thr == r.thr.min()]          # auprc does not depend on thr

p = r.pivot(index="timestep", columns="setting", values=a.metric)
n = r.drop_duplicates("timestep").set_index("timestep")["n_illicit"]

df = pd.DataFrame({"n_illicit": n, "static": p["static"], "update": p[a.lag]})
df["gain"] = df.update - df.static
df["usable"] = df.n_illicit >= a.min_illicit        # skip timesteps with too few illicit nodes
df["oracle"] = (df.gain > a.margin) & df.usable
df = df.reset_index()
print(f"update={a.lag}  metric={a.metric}  margin={a.margin}  min_illicit={a.min_illicit}")
print(df.round(3).to_string(index=False))
print(f"\noracle fires: {int(df.oracle.sum())} of {int(df.usable.sum())} usable timesteps "
      f"-> {df.timestep[df.oracle].tolist()}")

files = {
    "mmd": "drift_mmd_scan.csv",
    "label_prior": "drift_label_prior_scan.csv",
    "entropy": f"gate_entropy_{a.model}.csv",
    "sliding": f"gate_sliding_{a.model}.csv",
    "adwin": f"gate_adwin_{a.model}.csv",
    "edge_sim": "gate_edge_similarity.csv",
}
use = df.usable.values
o = df.oracle.values
out = []
for name, f in files.items():
    path = os.path.join(a.gates, f)
    if not os.path.exists(path):
        print("skip", name, "(missing)")
        continue
    g = pd.read_csv(path).set_index("timestep")["fired"].astype(bool)
    g = g.reindex(df.timestep).fillna(False).values
    tp = int((g & o & use).sum())
    fp = int((g & ~o & use).sum())
    fn = int((~g & o & use).sum())
    out.append(dict(signal=name, fires_usable=int((g & use).sum()), oracle_fires=int(o.sum()),
                    TP=tp, FP=fp, FN=fn,
                    precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1)))
gt = pd.DataFrame(out)
print("\ngate vs oracle (usable timesteps only):")
print(gt.round(2).to_string(index=False))

tag = f"{a.lag.replace('=', '')}_{a.metric}_m{a.margin:g}"
df.to_csv(os.path.join(a.gates, f"oracle_retrain_{tag}.csv"), index=False)
gt.to_csv(os.path.join(a.gates, f"gate_vs_oracle_retrain_{tag}.csv"), index=False)