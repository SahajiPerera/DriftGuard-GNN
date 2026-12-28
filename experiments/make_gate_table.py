import os
import pandas as pd

G = "results/gates"
base = pd.read_csv(os.path.join(G, "gate_vs_oracle_retrain_L0_auprc_m0.05.csv"))
o = pd.read_csv(os.path.join(G, "oracle_retrain_L0_auprc_m0.05.csv")).set_index("timestep")
use, orc = o.usable.astype(bool), o.oracle.astype(bool)

rows = []
for L in (1, 3):
    g = pd.read_csv(os.path.join(G, f"gate_lagperf_rf_all_seed42_L{L}.csv")).set_index("timestep")["fired"].astype(bool)
    f = g.reindex(o.index).fillna(False)
    tp, fp, fn = int((f & orc & use).sum()), int((f & ~orc & use).sum()), int((~f & orc & use).sum())
    rows.append(dict(signal=f"lagperf_L{L}", fires_usable=int((f & use).sum()), oracle_fires=int(orc.sum()),
                     TP=tp, FP=fp, FN=fn, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1)))
out = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
print(out.round(2).to_string(index=False))
out.to_csv(os.path.join(G, "gate_table_final.csv"), index=False)
