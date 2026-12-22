import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recal.edge_reliability import estimate_r, last_visible

rng = np.random.default_rng(0)
n_nodes, n_edges = 4000, 20000
ts = rng.integers(1, 50, n_nodes)
y = rng.integers(0, 2, n_nodes)
lab = rng.random(n_nodes) < 0.4
src = rng.integers(0, n_nodes, n_edges)
dst = src.copy()
for i in range(n_edges):                      # edges join nodes of the same timestep
    cand = np.flatnonzero(ts == ts[src[i]])
    dst[i] = rng.choice(cand)
edge_t = ts[src]
sim = rng.random(n_edges)

def run(y_, lab_, t, L):
    return estimate_r(sim, edge_t, y_[src], y_[dst], lab_[src], lab_[dst], t, L, n_min=5)

checked = 0
for L in (0, 3, 5, 10):
    for t in range(35, 50):
        last = last_visible(t, L)
        future = ts > last                    # labels that must not be readable at time t
        y2, lab2 = y.copy(), lab.copy()
        y2[future] = 1 - y2[future]           # flip them
        lab2[future] = ~lab2[future]          # and change which ones are labelled
        r1, c1 = run(y, lab, t, L)
        r2, c2 = run(y2, lab2, t, L)
        assert np.array_equal(r1, r2) and np.array_equal(c1, c2), f"future label leaked: t={t} L={L}"
        checked += 1
print(f"OK: no future-label influence in {checked} (t, L) settings")