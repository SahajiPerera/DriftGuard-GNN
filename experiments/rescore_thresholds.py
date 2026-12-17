import glob, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import FIXED_THRESHOLDS, per_timestep, pick_threshold, summarize

out = sys.argv[1]
files = sorted(glob.glob(os.path.join(out, "preds", "*.npz")))
print("prediction files:", len(files))
frames = []
for f in files:
    name, seed = os.path.basename(f)[:-4].rsplit("_seed", 1)
    d = np.load(f)
    policies = [("val_f1", pick_threshold(d["y_val"], d["p_val"]))]
    policies += [(f"fixed_{t}", t) for t in FIXED_THRESHOLDS]
    for policy, thr in policies:
        for s in ("val", "test"):
            df = per_timestep(d["y_" + s], d["p_" + s], d["t_" + s], thr)
            frames.append(df.assign(model=name, seed=int(seed), policy=policy, thr=thr, split=s))
res = pd.concat(frames, ignore_index=True)
res.to_csv(os.path.join(out, "baselines_all_thresholds_per_timestep.csv"), index=False)
pooled, macro = summarize(res)
pooled.to_csv(os.path.join(out, "baselines_all_thresholds_summary.csv"))
print(pooled.to_string())
print(macro.to_string())
