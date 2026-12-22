import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import metrics


class WMeanLayer(nn.Module):
    """h_i' = sum_j w_ij W x_j / sum_j w_ij  (weighted mean; self-loops are edges with w=1)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, ei, w):
        src, dst = ei
        h = self.lin(x)
        num = torch.zeros_like(h).index_add_(0, dst, h[src] * w.unsqueeze(1))
        den = torch.zeros(x.size(0), device=x.device).index_add_(0, dst, w)
        return num / den.clamp_min(1e-9).unsqueeze(1)


class RWGNN(nn.Module):
    def __init__(self, d_in, hidden=64, dropout=0.5):
        super().__init__()
        self.l1, self.l2, self.p = WMeanLayer(d_in, hidden), WMeanLayer(hidden, 2), dropout

    def forward(self, x, ei, w):
        x = F.dropout(x, self.p, self.training)
        h = F.relu(self.l1(x, ei, w))
        h = F.dropout(h, self.p, self.training)
        return self.l2(h, ei, w)


def with_self_loops(ei, w, n):
    loop = torch.arange(n, device=ei.device)
    return (torch.cat([ei, torch.stack([loop, loop])], 1),
            torch.cat([w, torch.ones(n, device=w.device)]))


def predict(model, x, ei, w_np):
    model.eval()
    w = torch.tensor(w_np, dtype=torch.float32, device=x.device)
    ei_s, w_s = with_self_loops(ei, w, x.size(0))
    with torch.no_grad():
        return torch.softmax(model(x, ei_s, w_s), 1)[:, 1].cpu().numpy()


def train_model(x, ei, w_np, y, train_m, val_m, seed, epochs=300, device="cpu",
                lr=0.01, wd=5e-4, hidden=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    w = torch.tensor(w_np, dtype=torch.float32, device=device)
    ei_s, w_s = with_self_loops(ei, w, x.size(0))
    y_np, tr, va = y.cpu().numpy(), train_m.cpu().numpy(), val_m.cpu().numpy()
    n_pos = max(int(y_np[tr].sum()), 1)
    cw = torch.tensor([1.0, min((tr.sum() - n_pos) / n_pos, 5.0)], device=device).float()
    model = RWGNN(x.size(1), hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, state = -1.0, None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei_s, w_s)[train_m], y[train_m], weight=cw)
        loss.backward()
        opt.step()
        p = predict(model, x, ei, w_np)
        ap = metrics(y_np[va], p[va], 0.5)["auprc"]
        if ap > best:
            best, state = ap, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    print(f"  seed {seed}: best val AUPRC {best:.3f}", flush=True)
    return model