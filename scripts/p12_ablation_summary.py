# -*- coding: utf-8 -*-
"""p12_ablation_summary.py -- four-version ablation of the learned value correction (P12), full precision.
Gain over ranking on announced plans per draw (test draws and local validation scenarios: listing draw 7;
main and observed metro field: six listing draws), each averaged over the five training seeds; mean over
draws, 95% t-interval, and number of draws above zero. Input: results_p12_paper/learn/formal_<version>_s*.csv.
Output: results_p12_paper/ablation_summary.csv. Usage: python scripts/p12_ablation_summary.py"""
import glob, os
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(HERE, "..", "results_p12_paper")
rows = []
for v in ["V0_current", "V1_wait", "V2_metro", "V3_both"]:
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(P, "learn", f"formal_{v}_s*.csv")))])
    for field in ["test", "main", "metro", "metro_local"]:
        d = L[L.kind == field]; key = "scen" if field in ("test", "metro_local") else "listing"
        x = d.pivot_table(index=[key, "seed"], columns="rule", values="ratio").groupby(level=0).mean()
        for rule in ["conservative_0.05", "learned"]:
            g = (x[rule] - x.rank_announced).values; m = g.mean(); h = stats.t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / np.sqrt(len(g))
            rows.append(dict(version=v, field=field, rule=rule, ratio=x[rule].mean(), rank=x.rank_announced.mean(), gain=m,
                             lo=m - h, hi=m + h, pos=int((g > 0).sum()), n=len(g), seeds=int(d.seed.nunique())))
pd.DataFrame(rows).to_csv(os.path.join(P, "ablation_summary.csv"), index=False)
print(pd.DataFrame(rows)[lambda z: z.rule == "conservative_0.05"].round(4).to_string(index=False))
