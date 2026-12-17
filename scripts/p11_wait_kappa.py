# -*- coding: utf-8 -*-
"""p11_wait_kappa.py -- step 1 of the P11 plan: choose kappa of the waiting target with full
information, on validation fields 201-210 only (Plan B balanced, listing option A).
Score = EV[i,t] - kappa * max(0, best later EV[i,t'] - EV[i,t]); kappa = 0 is trajectory-informed greedy.
Usage: PYTHONPATH=src python scripts/p11_wait_kappa.py   ->  results_p11_learnfix/kappa_validation.csv"""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling
from p9_use_value import now_only
from p10_plan_b import set_profile
from p10_diag_ranking import ranked
import p3_explore_rulefeat as E

OUT = os.path.join(HERE, "..", "results_p11_learnfix")
KAPPAS = (0.0, 1.0, 2.0, 4.0)


def wait_score(EV, kappa):
    later = np.zeros_like(EV)
    for t in range(EV.shape[1] - 1):
        later[:, t] = EV[:, t + 1:].max(1)
    return EV - kappa * np.maximum(0.0, later - EV)


def main():
    os.makedirs(OUT, exist_ok=True); set_profile("balanced")
    rows = []; t0 = time.time(); q = int(P.DEFAULTS["quota"])
    for k in range(201, 211):
        C, ann, efn = E.field_setup(k, 1); EV = C["EV"]
        for kap in KAPPAS:
            init = ranked(C["env_fn"](), wait_score(EV, kap), q)
            rows.append(dict(field=k, rule=f"kappa{kap:g}", ratio=ev_value(EV, init) / C["v_orc"]))
        init = run_rolling(C["env_fn"](), lambda t: now_only(ann[t], t), C["elig"])
        rows.append(dict(field=k, rule="rank_announced", ratio=ev_value(EV, init) / C["v_orc"]))
        init = run_rolling(C["env_fn"](), lambda t: EV, C["elig"])
        rows.append(dict(field=k, rule="rh_full", ratio=ev_value(EV, init) / C["v_orc"]))
        print(f"field {k}: " + " ".join(f"{r['rule']} {r['ratio']:.3f}" for r in rows[-6:]) + f" ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "kappa_validation.csv"), index=False)


if __name__ == "__main__":
    main()
