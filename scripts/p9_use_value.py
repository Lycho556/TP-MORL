# -*- coding: utf-8 -*-
"""p9_use_value.py -- rev40: value of delivered floor area by target use.
Pre-registered in results_p9_usevalue/PREREGISTRATION.md (written before any run with weights on).

Rules (all fields):  PYTHONPATH=src python scripts/p9_use_value.py --rules --wset W1 [--variant none|p1station|p5res]
Learned correction:  PYTHONPATH=src python scripts/p9_use_value.py --learned --wset W1 --seed S
Concentration:       PYTHONPATH=src python scripts/p9_use_value.py --concentration
Summary:             PYTHONPATH=src python scripts/p9_summary.py
Output: results_p9_usevalue/rules_{wset}_{variant}.csv, learned_{wset}_s{S}.csv"""
import argparse, os, sys, time
import joblib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import greedy_rows, row, ev_value
from p1_rolling_horizon import run_rolling
from exp_fqi_local import make_trees
from tpmorl.rl import fqi
from tpmorl.rl import env_gym as EG
from tpmorl.env import opportunity as OPP
import p3_explore_rulefeat as E
from p3_metro_test import metro_setup

OUT = os.path.join(HERE, "..", "results_p9_usevalue")
LISTING = [7, 0, 1, 2, 3, 4]
# Shenzhen 2018 standard land price, citywide average floor-area price (yuan/m2), valuation date 2018-04-01:
# residential 25,757; commercial ground floor 30,527; office 19,059; industrial 1,132.
PRICE = dict(R=25757.0, C_office=19059.0, I=1132.0)
WSETS = {"W0": None,
         "W1": {"R": 1.0, "C": round(PRICE["C_office"] / PRICE["R"], 3), "I": round(PRICE["I"] / PRICE["R"], 3)},
         "W2": {"R": 1.0, "C": round(PRICE["C_office"] / PRICE["R"], 3), "I": 0.25}}
# E1 sweep of the industrial weight (residential 1, commercial at the office price), PREREGISTRATION_sweep.md
for _wi in (0.10, 0.50, 0.75, 1.00):
    WSETS[f"WI{int(round(_wi * 100)):03d}"] = {"R": 1.0, "C": WSETS["W1"]["C"], "I": _wi}
VARIANTS = {"none": None, "p1station": {"p1_station_m": 500}, "p5res": {"p5_use": "R"}}


def set_use(wset, variant="none"):
    EG.USE_VALUE = WSETS[wset]; EG.USE_TARGET = VARIANTS[variant]
    OPP.HISTORY = 1; OPP.INFRA_ANNOUNCE_LEAD = 4.0


def now_only(F, t):
    G = np.zeros_like(F); G[:, t] = F[:, t]; return G


def rules(C, ann, field, ls):
    rows = [r for r in greedy_rows(C, field, 0, with_random=False)]
    EV, elig = C["EV"], C["elig"]; inits = {}
    for rule, get in (("rank_announced", lambda t: now_only(ann[t], t)),
                      ("rh_announced", lambda t: ann[t]), ("rh_full", lambda t: EV)):
        init = run_rolling(C["env_fn"](), get, elig); inits[rule] = init
        rows.append(row(C, rule, init, ev_value(EV, init), field, -1, 0.0))
    same = inits["rank_announced"] == inits["rh_announced"]
    for r in rows:
        r.update(listing=ls, prop1_identical=bool(same))
    return rows


def fields():
    for ls in LISTING:
        yield ("main", ls) + metro_setup(ls, "cluster")
    for k in range(1, 11):
        yield (f"test{k}", 7) + E.field_setup(k, 1)
    for ls in LISTING:
        yield ("metro", ls) + metro_setup(ls, "metro")


def run_rules(wset, variant):
    set_use(wset, variant); rows = []; t0 = time.time()
    for name, ls, C, ann, efn in fields():
        rr = rules(C, ann, name, ls)
        for r in rr:
            r.update(wset=wset, variant=variant)
        rows += rr
        d = {x["rule"]: x["ratio"] for x in rr}
        print(f"[{wset}/{variant}] {name} ls{ls}: pers {d['persistence']:.4f} rank {d['rank_announced']:.4f} "
              f"traj {d['trajectory']:.4f} rhF {d['rh_full']:.4f} prop1 {rr[0]['prop1_identical']} "
              f"({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"rules_{wset}_{variant}.csv"), index=False)


def train(wset, seed):
    path = os.path.join(OUT, f"models_{wset}", f"s{seed}.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    data = []
    for k in range(101, 121):
        C, ann, efn = E.field_setup(k, 1); EV = C["EV"]
        reward = (lambda Q: (lambda u, t: float(Q[u, min(t, Q.shape[1] - 1)])))(EV)
        data += fqi.collect(efn, reward, {"random": None, "myopic": C["EVm"], "temporal_greedy": EV},
                            n_ep_each=2, seed=seed * 10007 + k)
    qa, qb, _ = fqi.fit_double(data, P.BACKUP_GAMMA, lambda: E.ResidualModel(make_trees(seed=seed)()),
                               verbose=False, n_iter=1)
    os.makedirs(os.path.dirname(path), exist_ok=True); joblib.dump((qa, qb), path)
    return qa, qb


def run_learned(wset, seed, only_test=False):
    set_use(wset); t0 = time.time()
    qa, qb = train(wset, seed); print(f"[{wset} s{seed}] trained {time.time()-t0:.0f}s", flush=True)
    rows = []
    for name, ls, C, ann, efn in fields():
        if only_test and not name.startswith("test"):
            continue
        init, _, _ = fqi.rollout(efn, qa, qb, None)
        rows.append(dict(wset=wset, seed=seed, eval=name, listing=ls,
                         learned=ev_value(C["EV"], init) / C["v_orc"]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"learned_{wset}_s{seed}.csv"), index=False)
    print(f"[{wset} s{seed}] done {time.time()-t0:.0f}s", flush=True)


def channel_table():
    """Main text Table A1: units, plot-ratio ceiling and share of planned floor area by channel (equal weights)."""
    from tpmorl.objectives.reward import CLASSES, FAR_CAP
    set_use("W0")
    G, env_fn, EV, EVm, elig, v, plan = P.setup(prescreen=20)
    e = env_fn(); FL = e.farcap * e.ncell
    tg = np.empty(len(e.ch), dtype=object); tg[np.asarray(e._pu_all)] = [CLASSES[int(t)] for t in e._pt_all]
    rows = [dict(channel=int(c), units=int((e.ch == c).sum()), far=FAR_CAP[int(c)],
                 floor_share=float(FL[e.ch == c].sum() / FL.sum()),
                 targets="/".join(f"{k}:{n}" for k, n in pd.Series(tg[e.ch == c]).value_counts().items()))
            for c in [1, 2, 3, 5]]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "channel_table.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


def concentration():
    """Reference slots by channel and how concentrated best-year value is, per weight set."""
    rows = []
    for w, var in [("W0", "none"), ("W1", "none"), ("W2", "none"), ("W1", "p1station"), ("W1", "p5res"),
                   ("WI010", "none"), ("WI050", "none"), ("WI075", "none"), ("WI100", "none")]:
        set_use(w, var)
        G, env_fn, EV, EVm, elig, v, plan = P.setup(prescreen=20)
        e = env_fn(); ch = e.ch; best = EV.max(1); s = np.sort(best)[::-1]; c = np.cumsum(s) / s.sum()
        b = best[best > 0]
        ref = pd.Series([int(ch[u]) for u in plan]).value_counts()
        rows.append(dict(wset=w, variant=var, w_industrial=float((WSETS[w] or {"I": 1.0})["I"]),
                         ref_P1=int(ref.get(1, 0)), ref_P2=int(ref.get(2, 0)), ref_P3=int(ref.get(3, 0)),
                         ref_P5=int(ref.get(5, 0)), top75_share=float(c[74]), units_for_90pct=int(np.searchsorted(c, 0.9) + 1),
                         n_eff=float(b.sum() ** 2 / (b ** 2).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "concentration.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="store_true"); ap.add_argument("--learned", action="store_true")
    ap.add_argument("--wset", default="W1", choices=list(WSETS)); ap.add_argument("--variant", default="none", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--only-test", action="store_true")
    ap.add_argument("--concentration", action="store_true"); ap.add_argument("--channel-table", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.rules:
        run_rules(a.wset, a.variant)
    if a.learned:
        run_learned(a.wset, a.seed, a.only_test)
    if a.concentration:
        concentration()
    if a.channel_table:
        channel_table()
