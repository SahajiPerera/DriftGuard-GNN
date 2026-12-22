import numpy as np

N_BINS = 10


def edge_sim(x, ei):
    """s = (cos + 1) / 2 in [0, 1]."""
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    cos = (xn[ei[0]] * xn[ei[1]]).sum(1)
    return np.clip((cos + 1) / 2, 0.0, 1.0)


def to_bin(sim, n_bins=N_BINS):
    return np.minimum((sim * n_bins).astype(int), n_bins - 1)


def last_visible(t, L):
    return t - max(int(L), 1)


def estimate_r(sim, edge_t, y_src, y_dst, lab_src, lab_dst, t, L,
               window=5, n_bins=N_BINS, n_min=30, prev=None):
    """Per-bin share of labelled edges whose endpoints share a label.

    Only edges with timestep in (t-L'-window, t-L'] and both endpoints labelled are used,
    where L' = max(L, 1). The mask is applied BEFORE labels are compared, so labels of
    later timesteps are never read. Returns (r, counts)."""
    r = np.full(n_bins, 0.5) if prev is None else np.asarray(prev, float).copy()
    last = last_visible(t, L)
    m = lab_src & lab_dst & (edge_t <= last) & (edge_t > last - window)
    b = to_bin(sim[m], n_bins)
    same = (y_src[m] == y_dst[m]).astype(float)
    cnt = np.bincount(b, minlength=n_bins)
    agree = np.bincount(b, weights=same, minlength=n_bins)
    ok = cnt >= n_min
    r[ok] = agree[ok] / cnt[ok]
    return r, cnt


def edge_weights(sim, r, n_bins=N_BINS):
    """w_uv = r_b(s_uv)."""
    return np.asarray(r)[to_bin(sim, n_bins)]