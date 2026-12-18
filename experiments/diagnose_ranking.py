import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import metrics, pick_threshold

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--model", default="rf_all_seed42")
a = ap.parse_args()

d = np.load(os.path.join(a.res, "preds", f"{a.model}.npz"))
tau = pick_threshold(d["y_val"], d["p_val"])
rows = []
for t in sorted(np.unique(d["t_test"])):
    m = d["t_test"] == t
    y, p = d["y_test"][m], d["p_test"][m]
    pos, neg = p[y == 1], p[y == 0]
    rows.append(dict(
        timestep=int(t), n_illicit=len(pos), base_rate=y.mean(),
        auprc=metrics(y, p, tau)["auprc"],
        med_p_illicit=np.median(pos) if len(pos) else np.nan,
        illicit_caught=(pos >= tau).mean() if len(pos) else np.nan,
        med_p_licit=np.median(neg),
        licit_flagged=(neg >= tau).mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))