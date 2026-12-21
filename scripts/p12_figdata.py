# -*- coding: utf-8 -*-
"""p12_figdata.py -- data behind the regenerated figures under the balanced valuation (Plan B).
Main field, listing draw 7 (M = 20): the true expected-value table, the schedules of the rules,
best-year-first (full information), the reference schedule, and the learned value correction
(V3_both, conservative rollout tau = 0.05, training seed 0); unit attributes.
Also the target use of every unit under the policy conversion (Table 1).
Writes results_p12_paper/figdata/{ev_table_main.npy, schedules_main_ls7.json, unit_attrs.csv, unit_conversion.csv}.
Usage: PYTHONPATH=src python scripts/p12_figdata.py"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling
from p9_use_value import fields, now_only
from p10_plan_b import set_profile
from p10_diag_ranking import ranked, scores
from p12_learned_indicators import load_learned
from tpmorl.objectives.unit_value import unit_table

OUT = os.path.join(HERE, "..", "results_p12_paper", "figdata")


def main():
    set_profile("balanced"); quota = int(P.DEFAULTS["quota"])
    os.makedirs(OUT, exist_ok=True)
    T = unit_table(P.DATASET, "balanced")
    T[["uid", "ch", "target", "target_retained", "d_station", "n", "far"]].to_csv(os.path.join(OUT, "unit_conversion.csv"), index=False)
    print(T.groupby(["ch", "target"]).size().to_dict(), flush=True)
    L = load_learned(["V3_both"], "conservative_0.05")
    for name, ls, C, ann, efn in fields():
        if (name, ls) != ("main", 7):
            continue
        e = C["env_fn"](); EV, v = C["EV"], C["v_orc"]
        S = {}
        for tag, kind in (("persistence", "myopic"), ("trajectory", "forecast")):
            S[tag] = C["G"].run_policy(C["env_fn"](), EV, C["EVm"], kind, quota=quota, rng=np.random.default_rng(0))[0]
        S["rank_announced"] = run_rolling(C["env_fn"](), lambda t: now_only(ann[t], t), C["elig"])
        S["best_year_first"] = ranked(C["env_fn"](), scores(EV)["best_year_first"], quota)
        S["rh_full"] = run_rolling(C["env_fn"](), lambda t: EV, C["elig"])
        S["reference"] = dict(C["oplan"])
        S["learned"] = L[("V3_both", 0, "main", "main", 7)]
        os.makedirs(OUT, exist_ok=True)
        np.save(os.path.join(OUT, "ev_table_main.npy"), EV)
        json.dump(dict(field="main", listing=7, M=20, reference_value=float(v),
                       note="unit index (env row order) -> initiation year (0-based); learned: V3_both, conservative_0.05, seed 0",
                       schedules={k: dict(ratio=float(ev_value(EV, s) / v), init={str(int(u)): int(t) for u, t in s.items()})
                                  for k, s in S.items()}),
                  open(os.path.join(OUT, "schedules_main_ls7.json"), "w"), indent=1)
        pd.DataFrame({"unit": np.arange(e.n), "uid": e.U["uid"].values, "channel": e.ch, "ncell": e.ncell,
                      "farcap": e.farcap, "floor_area": e.farcap * e.ncell * 1e4}).to_csv(os.path.join(OUT, "unit_attrs.csv"), index=False)
        print({k: round(ev_value(EV, s) / v, 4) for k, s in S.items()}, flush=True)
        return


if __name__ == "__main__":
    main()
