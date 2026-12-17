# -*- coding: utf-8 -*-
"""p10_diag_ranking.py -- diagnostic: how far can year-by-year ranking go with perfect knowledge?
Ranks the listed units each year by a score computed from the true expected-value table EV
(full information), with no joint planning across units:
  trajectory     : EV[i, t] (value of starting now; trajectory-informed greedy, for reference)
  regret         : EV[i, t] - max(0, best later EV[i, t'] - EV[i, t])  (penalise starting before the unit's best year)
  best_year_first: units whose best remaining year is t first, then the rest by EV[i, t]
Compared with the full-information rolling horizon, which plans units and years jointly.
Usage: PYTHONPATH=src python scripts/p10_diag_ranking.py --setting equal|balanced"""
import argparse, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling
from p9_use_value import fields, set_use
from p10_plan_b import set_profile, OUT


def ranked(env, score, quota):
    init = {}
    for t in range(env.T):
        X, meta, cost, units = env.pairs()
        avail = [(i, m[0]) for i, m in enumerate(meta) if m[0] >= 0]
        order = sorted(avail, key=lambda p: -score[p[1], t])
        pick, used = [], set()
        for i, u in order:
            if len(pick) >= quota:
                break
            if u not in used:
                pick.append(i); used.add(u)
        acts = [meta[i] for i in pick]
        for a in acts:
            init.setdefault(int(a[0]), t)
        env.step(acts)
    return init


def scores(EV):
    n, T = EV.shape
    later = np.zeros_like(EV)
    for t in range(T - 1):
        later[:, t] = EV[:, t + 1:].max(1)
    regret = EV - np.maximum(0.0, later - EV)
    big = 10.0 * np.abs(EV).max() + 1.0
    best_first = EV + big * (EV >= later)
    return {"trajectory": EV, "regret": regret, "best_year_first": best_first}


def main(setting):
    if setting == "equal":
        set_use("W0")
    else:
        set_profile(setting)
    rows = []; t0 = time.time(); quota = int(P.DEFAULTS["quota"])
    for name, ls, C, ann, efn in fields():
        EV = C["EV"]
        for rule, sc in scores(EV).items():
            init = ranked(C["env_fn"](), sc, quota)
            rows.append(dict(setting=setting, eval_field=name, listing=ls, rule=rule, ratio=ev_value(EV, init) / C["v_orc"]))
        init = run_rolling(C["env_fn"](), lambda t: EV, C["elig"])
        rows.append(dict(setting=setting, eval_field=name, listing=ls, rule="rh_full", ratio=ev_value(EV, init) / C["v_orc"]))
        print(f"{setting} {name} ls{ls} " + " ".join(f"{r['rule']} {r['ratio']:.3f}" for r in rows[-4:]) + f" ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"diag_ranking_{setting}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--setting", required=True)
    main(ap.parse_args().setting)
