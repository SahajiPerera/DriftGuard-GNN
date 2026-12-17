import glob, os, sys
import joblib
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import baselines
from protocol import build_protocol, N_LOCAL

ckpt, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, "preds"), exist_ok=True)
splits, _ = build_protocol("data")
dev = "cuda" if torch.cuda.is_available() else "cpu"
lab = {s: splits[s]["labelled"] for s in ("val", "test")}

for f in sorted(glob.glob(os.path.join(ckpt, "*_seed*"))):
    stem, ext = os.path.splitext(os.path.basename(f))
    name = stem.rsplit("_seed", 1)[0]
    n_feat = N_LOCAL if name.endswith("_local") else None
    probs = {}
    if ext == ".joblib":
        model = joblib.load(f)
        for s in lab:
            probs[s] = model.predict_proba(baselines._xy(splits[s], n_feat)[0])[:, 1]
    else:
        for s in lab:
            x, ei, y, m = baselines._graph(splits[s], dev, n_feat)
            model = baselines.make_gnn(name.replace("_local", ""), x.shape[1]).to(dev)
            model.load_state_dict(torch.load(f, map_location=dev))
            model.eval()
            with torch.no_grad():
                probs[s] = torch.softmax(model(x, ei), dim=1)[:, 1][m].cpu().numpy()
    data = {}
    for s in lab:
        data["y_" + s] = splits[s]["y"][lab[s]]
        data["p_" + s] = probs[s]
        data["t_" + s] = splits[s]["timestep"][lab[s]]
    np.savez_compressed(os.path.join(out, "preds", stem + ".npz"), **data)
    print("done", stem)
