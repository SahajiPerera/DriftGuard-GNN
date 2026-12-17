import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import metrics, pick_threshold
from recal.threshold import correct

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True, help="results dir on Drive that contains preds/")
ap.add_argument("--gates", default="results/gates", help="folder with the gate CSVs (in the repo)")
ap.add_argument("--model", default="rf_all_seed42")
ap.add_argument("--pi_ref", type=float, default=0.1295, help="dev mean of pi_hat")
ap.add_argument("--margin", type=float, default=0.02, help="min F1 gain for oracle to fire")
a = ap.parse_args()

tag = f"{a.model}_m{a.margin:g}"

d = np.load(os.path.join(a.res, "preds", f"{a.model}.npz"))
tau = pick_threshold(d["y_val"], d["p_val"])
print(f"model={a.model}  tau_val={tau:.2f} (rf_all seed42 should be 0.27)  "
      f"pi_ref={a.pi_ref}  margin={a.margin}")

scan = pd.read_csv(os.path.join(a.gates, "drift_label_prior_scan.csv")).set_index("timestep")


def f1_at(y, p):
    return metrics(y, p, tau)["f1"]


# ---------- per-timestep: static vs BBSE-corrected vs true-prior-corrected ----------
rows = []
for t in sorted(np.unique(d["t_test"])):
    m = d["t_test"] == t
    y, p = d["y_test"][m], d["p_test"][m]
    pi_hat = scan.loc[t, "pi_hat"] if t in scan.index else np.nan
    pi_true = float(y.mean())
    rows.append(dict(
        timestep=int(t),
        n_illicit=int(y.sum()),
        pi_hat=pi_hat,
        pi_true=pi_true,
        f1_static=f1_at(y, p),
        f1_bbse=f1_at(y, correct(p, pi_hat, a.pi_ref)) if not np.isnan(pi_hat) else np.nan,
        f1_trueprior=f1_at(y, correct(p, pi_true, a.pi_ref)),
    ))
df = pd.DataFrame(rows)
df["gain_bbse"] = df.f1_bbse - df.f1_static
df["gain_true"] = df.f1_trueprior - df.f1_static
df["oracle"] = (df.gain_bbse > a.margin).fillna(False)      # oracle gate for the BBSE update
df["f1_oracle"] = np.where(df.oracle, df.f1_bbse, df.f1_static)
print()
print(df.round(3).to_string(index=False))

# ---------- macro F1 by window (same windows as evaluate.summarize) ----------
w1, w2 = df.timestep <= 42, df.timestep > 42
print("\nmacro F1 per timestep (t35-42 / t43-49):")
for k in ["f1_static", "f1_bbse", "f1_oracle", "f1_trueprior"]:
    print(f"  {k:13s} {np.nanmean(df.loc[w1, k]):.3f} / {np.nanmean(df.loc[w2, k]):.3f}")
print(f"oracle fires: {int(df.oracle.sum())} of {len(df)}  "
      f"(timesteps: {df.timestep[df.oracle].tolist()})")
df.to_csv(os.path.join(a.gates, f"oracle_{tag}.csv"), index=False)

# ---------- gate precision / recall of every signal against the oracle ----------
files = {
    "mmd": "drift_mmd_scan.csv",
    "label_prior": "drift_label_prior_scan.csv",
    "entropy": f"gate_entropy_{a.model}.csv",
    "sliding": f"gate_sliding_{a.model}.csv",
    "adwin": f"gate_adwin_{a.model}.csv",
    "edge_sim": "gate_edge_similarity.csv",
}
o = df.oracle.values
out = []
for name, f in files.items():
    path = os.path.join(a.gates, f)
    if not os.path.exists(path):
        print(f"skip {name}: {path} not found")
        continue
    g = pd.read_csv(path).set_index("timestep")["fired"].astype(bool)
    g = g.reindex(df.timestep).fillna(False).values
    tp, fp, fn = int((g & o).sum()), int((g & ~o).sum()), int((~g & o).sum())
    out.append(dict(signal=name, fires=int(g.sum()), oracle_fires=int(o.sum()),
                    TP=tp, FP=fp, FN=fn,
                    precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1)))
gt = pd.DataFrame(out)
print("\ngate vs oracle:")
print(gt.round(2).to_string(index=False))
gt.to_csv(os.path.join(a.gates, f"gate_vs_oracle_{tag}.csv"), index=False)