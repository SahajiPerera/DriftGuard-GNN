"""BTS static baselines: RF, XGBoost, GCN, SAGE, GAT.
Same splits/windows as run_retrain_gnn.py (bts): fit<=18, val 19-24, test 25-48.
Protocols:
  fitval : train on fit, tau tuned on val (primary), plus fixed 0.3/0.4/0.5
  fitall : train on fit+val, tau fixed 0.5 (matches the 'baseline (no update)' row of the GNN component table)
"""
import argparse, os, sys, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="/content/drive/MyDrive/DriftGuard-BTS/bts_graph.npz")
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024, 7, 99])
ap.add_argument("--models", nargs="+", default=["rf", "xgb", "gcn", "sage", "gat"])
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--min_pos", type=int, default=20)
ap.add_argument("--out", default="results/baselines")
a = ap.parse_args()

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in glob.glob(os.path.join(root, "**", "evaluate.py"), recursive=True):
    sys.path.insert(0, os.path.dirname(p))
sys.path.insert(0, root)
from evaluate import metrics, pick_threshold

z = np.load(a.npz, allow_pickle=True)
x, y, lab, ts, ei = z["x"].astype(np.float32), z["y"].astype(int), z["lab"].astype(bool), z["ts"], z["ei"]
FIT, VAL, LO, HI = 18, 24, 25, 48
WIN = {"2020JanFeb": (25, 26), "2020Mar-Jun": (27, 30), "2020Jul-Dec": (31, 36), "2021": (37, 48)}
for w, (s, e) in WIN.items():
    m = lab & (ts >= s) & (ts <= e)
    print(f"{w}: ts {s}-{e} labelled={m.sum()} pos={y[m].sum()}")

fm = lab & (ts <= FIT)
mu, sd = x[fm].mean(0), x[fm].std(0) + 1e-6
x = (x - mu) / sd
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X, Y = torch.as_tensor(x).to(dev), torch.as_tensor(y).to(dev)

_ecache = {}
def edges(tmax):
    if tmax not in _ecache:
        from torch_geometric.utils import to_undirected
        m = (ts[ei[0]] <= tmax) & (ts[ei[1]] <= tmax)
        _ecache[tmax] = to_undirected(torch.as_tensor(ei[:, m])).to(dev)
    return _ecache[tmax]

class Net(nn.Module):
    def __init__(s, kind, d, h=64):
        super().__init__()
        from torch_geometric.nn import GCNConv, SAGEConv, GATConv
        if kind == "gcn":
            s.c1, s.c2 = GCNConv(d, h), GCNConv(h, h)
        elif kind == "sage":
            s.c1, s.c2 = SAGEConv(d, h), SAGEConv(h, h)
        else:
            s.c1, s.c2 = GATConv(d, h // 4, heads=4), GATConv(h, h // 4, heads=4)
        s.out = nn.Linear(h, 1)
    def forward(s, x, e):
        h = F.dropout(F.relu(s.c1(x, e)), 0.5, s.training)
        h = F.dropout(F.relu(s.c2(h, e)), 0.5, s.training)
        return s.out(h).squeeze(-1)

def fit_model(kind, seed, tr, tmax):
    pos = max(int(y[tr].sum()), 1)
    spw = min((tr.sum() - pos) / pos, 50.0)
    if kind in ("rf", "xgb"):
        if kind == "rf":
            from sklearn.ensemble import RandomForestClassifier
            m = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                       n_jobs=2, random_state=seed)
        else:
            from xgboost import XGBClassifier
            m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                              n_jobs=2, random_state=seed, tree_method="hist")
        m.fit(x[tr], y[tr])
        p_all = m.predict_proba(x)[:, 1]
        return lambda mask, t: p_all[mask]
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(kind, X.size(1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
    e, trt = edges(tmax), torch.as_tensor(tr).to(dev)
    pw = torch.tensor(float(spw), device=dev)
    for _ in range(a.epochs):
        net.train(); opt.zero_grad()
        out = net(X, e)
        F.binary_cross_entropy_with_logits(out[trt], Y[trt].float(), pos_weight=pw).backward()
        opt.step()
    net.eval()
    def f(mask, t):
        with torch.no_grad():
            return torch.sigmoid(net(X, edges(t))).cpu().numpy()[mask]
    return f

rows = []
vm = lab & (ts > FIT) & (ts <= VAL)
for kind in a.models:
    for seed in a.seeds:
        for proto in ("fitval", "fitall"):
            tr = lab & (ts <= (FIT if proto == "fitval" else VAL))
            f = fit_model(kind, seed, tr, FIT if proto == "fitval" else VAL)
            tau = pick_threshold(y[vm], f(vm, VAL)) if proto == "fitval" else 0.5
            P = {t: f(lab & (ts == t), t) for t in range(LO, HI + 1)}
            for w, (s, e) in WIN.items():
                yy = np.concatenate([y[lab & (ts == t)] for t in range(s, e + 1)])
                pp = np.concatenate([P[t] for t in range(s, e + 1)])
                r = dict(model=kind, seed=seed, protocol=proto, window=w, n_pos=int(yy.sum()),
                         reported=bool(yy.sum() >= a.min_pos), tau=float(tau))
                r["auprc"] = metrics(yy, pp, tau)["auprc"]
                r["f1_val"] = metrics(yy, pp, tau)["f1"]
                for thr in (0.3, 0.4, 0.5):
                    r[f"f1_{thr}"] = metrics(yy, pp, thr)["f1"]
                rows.append(r)
            print(kind, seed, proto, "done", flush=True)

df = pd.DataFrame(rows)
os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, "bts_baselines.csv"), index=False)
d = df[df.reported]
for proto in ("fitval", "fitall"):
    g = d[d.protocol == proto].groupby(["window", "model"])[["auprc", "f1_val", "f1_0.5"]].agg(["mean", "std"]).round(3)
    print(f"\n== {proto} (windows with >= {a.min_pos} positives) ==")
    print(g.to_string())
print("\nnot reported (too few positives):", sorted(set(df[~df.reported].window)))