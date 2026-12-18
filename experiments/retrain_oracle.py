import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import baselines
from protocol import build_protocol
from evaluate import metrics

ap = argparse.ArgumentParser()
ap.add_argument("--lags", type=int, nargs="+", default=[0, 3, 5, 10])
ap.add_argument("--trees", type=int, default=100)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", required=True)
a = ap.parse_args()

splits, _ = build_protocol("data")
Xs, ys, ts = [], [], []
for s in ("fit", "val", "test"):
    sp = splits[s]
    lab = sp["labelled"]
    Xs.append(np.asarray(baselines._xy(sp, None)[0]))
    ys.append(np.asarray(sp["y"])[lab])
    ts.append(np.asarray(sp["timestep"])[lab])
X, y, t = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ts)
print("labelled rows:", len(y), " timesteps:", t.min(), "-", t.max())

def fit(mask):
    m = RandomForestClassifier(n_estimators=a.trees, n_jobs=-1, random_state=a.seed)
    return m.fit(X[mask], y[mask])

TEST_T = list(range(35, 50))
preds = {}   # (setting, timestep) -> (y, p)

# static: trained once on t<=34
static = fit(t <= 34)
for tt in TEST_T:
    m = t == tt
    preds[("static", tt)] = (y[m], static.predict_proba(X[m])[:, 1])

# retrain at every timestep with labels that have arrived (lag L, minimum 1)
for L in a.lags:
    for tt in TEST_T:
        mdl = fit(t <= tt - max(L, 1))
        m = t == tt
        preds[(f"L={L}", tt)] = (y[m], mdl.predict_proba(X[m])[:, 1])
    print("done L =", L, flush=True)

rows = []
for (name, tt), (yy, pp) in preds.items():
    for thr in (0.3, 0.5):
        r = metrics(yy, pp, thr)
        rows.append(dict(setting=name, timestep=tt, thr=thr, n_illicit=r["n_illicit"],
                         auprc=r["auprc"], f1=r["f1"]))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "retrain_oracle_rf.csv"), index=False)

print("\nPer-timestep AUPRC (thr irrelevant):")
pt = df[df.thr == 0.3].pivot(index="timestep", columns="setting", values="auprc")
print(pt.round(3).to_string())

print("\nWindow summary (pooled AUPRC, macro F1 at 0.3 / 0.5):")
for name in ["static"] + [f"L={L}" for L in a.lags]:
    out = [name]
    for lo, hi in ((35, 42), (43, 49)):
        ys_ = np.concatenate([preds[(name, tt)][0] for tt in range(lo, hi + 1)])
        ps_ = np.concatenate([preds[(name, tt)][1] for tt in range(lo, hi + 1)])
        out.append(f"t{lo}-{hi}: AUPRC={metrics(ys_, ps_, 0.3)['auprc']:.3f}")
        for thr in (0.3, 0.5):
            w = df[(df.setting == name) & (df.thr == thr) & df.timestep.between(lo, hi)]
            out.append(f"F1@{thr}={w.f1.mean():.3f}")
    print("  " + "  ".join(out))