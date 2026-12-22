import numpy as np


def _np(a):
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def load_global(splits, feat="x"):
    xs, ys, labs, tss, eis, off = [], [], [], [], [], 0
    for name in ("fit", "val", "test"):
        sp = splits[name]
        xs.append(_np(sp[feat]).astype(np.float32))
        ys.append(_np(sp["y"]))
        labs.append(_np(sp["labelled"]).astype(bool))
        tss.append(_np(sp["timestep"]))
        eis.append(_np(sp["edge_index"]) + off)
        off += len(xs[-1])
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(labs),
            np.concatenate(tss), np.concatenate(eis, axis=1))