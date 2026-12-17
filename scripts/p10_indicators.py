# -*- coding: utf-8 -*-
"""p10_indicators.py -- Plan B (balanced): what each rule delivers, in planning terms.
Addendum of results_p10_planB/PREREGISTRATION.md.
Usage: PYTHONPATH=src python scripts/p10_indicators.py
Output: results_p10_planB/indicators_by_rule.csv"""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling
from p9_use_value import fields, now_only
from p10_plan_b import set_profile, OUT
from tpmorl.env import schedule as S
from tpmorl.eval import ev as EVM
from tpmorl.objectives import unit_value as UV

PROFILE = "balanced"


def static_rank(env, base, quota):
    """Rank once on time-invariant value; each year initiate the best listed units in that order."""
    init = {}
    for t in range(env.T):
        X, meta, cost, units = env.pairs()
        avail = [(i, m[0]) for i, m in enumerate(meta) if m[0] >= 0]
        order = sorted(avail, key=lambda p: -base[p[1]])
        pick, used = [], set()
        for i, u in order:
            if len(pick) >= quota:
                break
            if u not in used:
                pick.append(i); used.add(u)
        for i in pick:
            init[int(meta[i][0])] = t
        env.step([meta[i] for i in pick])
    return init


class InfraAtCompletion:
    """Wraps a field so that ev_matrix returns E[infrastructure level at completion] instead of value."""

    def __init__(self, o):
        self.o = o

    def admit_prob(self, t):
        return self.o.admit_prob(t)

    def hazard_mult(self, t):
        return self.o.hazard_mult(t)

    def value_mult(self, u, t_init, t_done):
        return float(self.o.infra[int(u), int(np.clip(t_done, 0, self.o.infra.shape[1] - 1))])


def quantities(ds):
    tb = UV.unit_table(ds, PROFILE)
    from tpmorl.objectives.run_reward_demo import load
    LU0, cls, road, water, inside, uid, U, *_ = load(ds)
    farm = np.array([int(((cls == 9) & (uid == u)).sum()) for u in U["uid"].values])          # A
    green = np.array([int((((cls == 10) | (cls == 11)) & (uid == u)).sum()) for u in U["uid"].values])  # E, G
    use = tb.target.str[0].values
    Q = {"floor_res_m2": np.where(use == "R", tb.FL, 0.0), "floor_com_m2": np.where(use == "C", tb.FL, 0.0),
         "floor_ind_m2": np.where(use == "I", tb.FL, 0.0), "floor_all_m2": tb.FL.values,
         "farmland_ha": farm.astype(float), "green_eco_ha": green.astype(float)}
    for k in UV.FLOOR_ROWS:
        Q[f"luo_{k}"] = tb[f"B_{k}"].values
    Q["luo_eco"] = tb.E_eco.values
    return Q


def main():
    set_profile(PROFILE); rows = []; t0 = time.time(); Q = None
    for name, ls, C, ann, efn in fields():
        e = C["env_fn"](); quota = int(P.DEFAULTS["quota"])
        if Q is None:
            Q = quantities(P.DATASET)
        by = np.array([S.BUILD_YEARS_BY_CHANNEL[int(c)] for c in e.ch], int)
        pi = EVM.ev_matrix(e.opp, np.ones(e.n), e.T, e.T_eval, by, S.HAZARD, int(S.TAU_VALID + S.TAU_EXT),
                           gamma=1.0, use_value_mult=False)        # Pr(delivered within the period | initiated in t)
        piI = EVM.ev_matrix(InfraAtCompletion(e.opp), np.ones(e.n), e.T, e.T_eval, by, S.HAZARD,
                            int(S.TAU_VALID + S.TAU_EXT), gamma=1.0)   # E[1(delivered) x I at completion]
        base = e.farcap * e.ncell
        sched = {}
        for s in range(5):
            iv, _ = C["G"].run_policy(C["env_fn"](), C["EV"], C["EVm"], "random", quota=quota, rng=np.random.default_rng(s))
            sched[("random", s)] = iv
        sched[("static_rank", -1)] = static_rank(C["env_fn"](), base, quota)
        for tag, kind in (("persistence", "myopic"), ("trajectory", "forecast")):
            iv, _ = C["G"].run_policy(C["env_fn"](), C["EV"], C["EVm"], kind, quota=quota, rng=np.random.default_rng(0))
            sched[(tag, -1)] = iv
        sched[("rank_announced", -1)] = run_rolling(C["env_fn"](), lambda t: now_only(ann[t], t), C["elig"])
        sched[("rh_full", -1)] = run_rolling(C["env_fn"](), lambda t: C["EV"], C["elig"])
        sched[("reference", -1)] = dict(C["oplan"])
        for (rule, s), init in sched.items():
            r = dict(field=name, listing=ls, rule=rule, seed=s, ratio=ev_value(C["EV"], init) / C["v_orc"], n_init=len(init))
            u = np.array(list(init.keys()), int); t = np.array(list(init.values()), int)
            p = pi[u, t] if len(u) else np.zeros(0)
            for q, a in Q.items():
                r[q] = float((p * a[u]).sum()) if len(u) else 0.0
            r["floor_x_infra"] = float((piI[u, t] * Q["floor_all_m2"][u]).sum()) if len(u) else 0.0
            for k in ("res", "com", "ind"):
                r[f"floor_{k}_x_infra"] = float((piI[u, t] * Q[f"floor_{k}_m2"][u]).sum()) if len(u) else 0.0
            rows.append(r)
        print(f"{name} ls{ls} done ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "indicators_by_rule.csv"), index=False)


def e_ds(e):
    return P.DS if hasattr(P, "DS") else "data/processed/gm_dataset_v1"


if __name__ == "__main__":
    main()
