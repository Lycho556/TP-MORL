# -*- coding: utf-8 -*-
"""p10_plan_b.py -- Plan B test: multi-indicator value and policy-based target use.
Pre-registered in results_p10_planB/PREREGISTRATION.md.

Rules:        PYTHONPATH=src python scripts/p10_plan_b.py --rules --profile balanced
Learned:      PYTHONPATH=src python scripts/p10_plan_b.py --learned --profile balanced --seed S
Concentration PYTHONPATH=src python scripts/p10_plan_b.py --concentration
Output: results_p10_planB/rules_{profile}.csv, learned_{profile}_s{S}.csv, concentration.csv"""
import argparse, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from exp_fqi_local import make_trees
from tpmorl.rl import fqi
from tpmorl.rl import env_gym as EG
from tpmorl.env import opportunity as OPP
from tpmorl.objectives import unit_value as UV
import p3_explore_rulefeat as E
from p9_use_value import rules, fields

OUT = os.path.join(HERE, "..", "results_p10_planB")


def set_profile(profile):
    EG.USE_VALUE = None; EG.USE_TARGET = None; EG.PLAN_B = profile
    OPP.HISTORY = 1; OPP.INFRA_ANNOUNCE_LEAD = 4.0


def run_rules(profile):
    set_profile(profile); rows = []; t0 = time.time()
    for name, ls, C, ann, efn in fields():
        rr = rules(C, ann, name, ls)
        for r in rr:
            r.update(profile=profile)
        rows += rr
        d = {x["rule"]: x["ratio"] for x in rr}
        print(f"[{profile}] {name} ls{ls}: pers {d['persistence']:.4f} rank {d['rank_announced']:.4f} "
              f"traj {d['trajectory']:.4f} rhF {d['rh_full']:.4f} prop1 {rr[0]['prop1_identical']} "
              f"({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"rules_{profile}.csv"), index=False)


def train(seed):
    data = []
    for k in range(101, 121):
        C, ann, efn = E.field_setup(k, 1); EV = C["EV"]
        reward = (lambda Q: (lambda u, t: float(Q[u, min(t, Q.shape[1] - 1)])))(EV)
        data += fqi.collect(efn, reward, {"random": None, "myopic": C["EVm"], "temporal_greedy": EV},
                            n_ep_each=2, seed=seed * 10007 + k)
    qa, qb, _ = fqi.fit_double(data, P.BACKUP_GAMMA, lambda: E.ResidualModel(make_trees(seed=seed)()),
                               verbose=False, n_iter=1)
    return qa, qb


def run_learned(profile, seed):
    set_profile(profile); t0 = time.time()
    qa, qb = train(seed); print(f"[{profile} s{seed}] trained {time.time()-t0:.0f}s", flush=True)
    rows = []
    for name, ls, C, ann, efn in fields():
        init, _, _ = fqi.rollout(efn, qa, qb, None)
        rows.append(dict(profile=profile, seed=seed, eval=name, listing=ls,
                         learned=ev_value(C["EV"], init) / C["v_orc"]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"learned_{profile}_s{seed}.csv"), index=False)
    print(f"[{profile} s{seed}] done {time.time()-t0:.0f}s", flush=True)


def concentration():
    rows = []
    for prof in [None] + list(UV.PROFILES):
        set_profile(prof)
        G, env_fn, EV, EVm, elig, v, plan = P.setup(prescreen=20)
        e = env_fn(); ch = e.ch; best = EV.max(1); b = best[best > 0]
        s = np.sort(b)[::-1]; c = np.cumsum(s) / s.sum()
        ref = pd.Series([int(ch[u]) for u in plan]).value_counts()
        vs = pd.Series(best.clip(min=0)).groupby(ch).sum() / best.clip(min=0).sum()
        rows.append(dict(profile=prof or "equal", reference=float(v),
                         ref_P1=int(ref.get(1, 0)), ref_P2=int(ref.get(2, 0)), ref_P3=int(ref.get(3, 0)), ref_P5=int(ref.get(5, 0)),
                         val_P1=float(vs.get(1, 0)), val_P2=float(vs.get(2, 0)), val_P3=float(vs.get(3, 0)), val_P5=float(vs.get(5, 0)),
                         n_pos=int((best > 0).sum()), top75_share=float(c[74]), n_eff=float(b.sum() ** 2 / (b ** 2).sum())))
        print(rows[-1], flush=True)
    set_profile(None)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "concentration.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="store_true"); ap.add_argument("--learned", action="store_true")
    ap.add_argument("--profile", default="balanced", choices=list(UV.PROFILES)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concentration", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.rules:
        run_rules(a.profile)
    if a.learned:
        run_learned(a.profile, a.seed)
    if a.concentration:
        concentration()
