# -*- coding: utf-8 -*-
"""p12_spatial_holdout.py -- spatial hold-out of the registered P11 correction (V3_both: kappa 4,
20 local metro scenarios in training, conservative rollout tau = 0.05), under Plan B (balanced,
listing option A). Pre-registered in results_p10_planB/PREREGISTRATION.md, Addendum 6, step 4;
design as results_p8_spatial/PREREGISTRATION.md.

Folds by the two former subdistricts (p8_spatial_holdout.fold_of). The experience of V3_both is
collected exactly as p11_learnfix.train (same draws, seeds and order); for each fold the rows are
restricted to units outside it, and a unit is scored by the model that never saw its fold.
Sanity check in each job: the model fitted on all rows, in both slots, must reproduce the registered
conservative ratio on test draw 1 (results_p11_learnfix/formal_V3_both_s{S}.csv).
Usage: OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/p12_spatial_holdout.py --seed S [--out DIR]
Output: DIR/rows_s{S}.csv (one row per evaluation draw)."""
import argparse, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling
from tpmorl.rl import fqi
from tpmorl.env import opportunity as OPP
import p3_explore_rulefeat as E
from p3_metro_test import metro_setup
from p9_use_value import now_only
from p10_plan_b import set_profile
import p11_learnfix as L
from p8_spatial_holdout import fold_of, restrict, fit

KAPPA, TAU = 4.0, 0.05
LISTING = [7, 0, 1, 2, 3, 4]


def collect_v3(seed, n_train=20, n_metro=20):
    """The rows of p11_learnfix.train(seed, 4.0, True, 20, 20), before fitting."""
    data = []
    for k in range(101, 101 + n_train):
        C, ann, efn = E.field_setup(k, 1)
        data += L.collect_one(C, efn, KAPPA, seed * 10007 + k)
    for s, f in L.TRAIN_METRO[:n_metro]:
        C, ann, efn = L.metro_field(s, f)
        data += L.collect_one(C, efn, KAPPA, seed * 10007 + f)
    OPP.METRO_DIR = None
    return data


def crossfit_conservative(env_fn, models, fold, tau_rel):
    """p3_explore_rulefeat.conservative_rollout with per-unit model choice (unit in fold f -> models[f])."""
    env = env_fn(); q = int(env.quota); init = {}
    for t in range(env.T):
        X, meta, cost, units = env.pairs()
        keep = [i for i, m in enumerate(meta) if m[0] >= 0]
        if not keep:
            if env.step([])[2]:
                break
            continue
        Xt = fqi._append_global(np.asarray(X, np.float32)[keep], t, env, q)
        b = Xt[:, E.ResidualModel.F_NOW_COL].astype(float)
        us = np.array([meta[i][0] for i in keep], int)
        qv = np.empty(len(keep))
        for f in (0, 1):
            m = fold[us] == f
            if m.any():
                qa, qb = models[f]; qv[m] = 0.5 * (qa.predict(Xt[m]) + qb.predict(Xt[m]))
        k = min(q, len(keep))
        sel = list(np.argsort(-b)[:k])
        tau = tau_rel * float(b[sel].mean()) if np.isfinite(tau_rel) else np.inf
        rest = [j for j in np.argsort(-qv) if j not in sel]
        while rest:
            out = min(sel, key=lambda j: qv[j]); cand = rest[0]
            if qv[cand] - qv[out] > tau:
                sel[sel.index(out)] = cand; rest.pop(0)
            else:
                break
        act = [meta[keep[j]] for j in sel]
        for j in sel:
            init.setdefault(int(meta[keep[j]][0]), t)
        if env.step(act)[2]:
            break
    return init


def evaluate(name, C, ann, efn, models, fold, ls):
    EV, v = C["EV"], C["v_orc"]
    init = crossfit_conservative(efn, models, fold, TAU)
    rank = run_rolling(C["env_fn"](), lambda t: now_only(ann[t], t), C["elig"])
    return dict(eval=name, listing=ls, crossfit=ev_value(EV, init) / v, rank_announced=ev_value(EV, rank) / v)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results_p12_paper", "spatial_holdout"))
    ap.add_argument("--n-train", type=int, default=20); ap.add_argument("--n-metro", type=int, default=20)
    ap.add_argument("--test-fields", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--listings", type=int, nargs="+", default=LISTING)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); set_profile("balanced"); t0 = time.time()
    C0, _, _ = E.field_setup(None, 1); fold = fold_of(C0["env_fn"]())
    data = collect_v3(a.seed, a.n_train, a.n_metro)
    full = fit(data, a.seed)
    C, ann, efn = E.field_setup(1, 1)
    chk = evaluate("test1", C, ann, efn, (full, full), fold, 7)["crossfit"]
    reg = pd.read_csv(os.path.join(HERE, "..", "results_p11_learnfix", f"formal_V3_both_s{a.seed}.csv"))
    ref = reg[(reg.kind == "test") & (reg.scen.astype(str) == "1") & (reg.rule == "conservative_0.05")].ratio.iloc[0]
    print(f"[s{a.seed}] sanity: full model in both slots {chk:.12f}, registered {ref:.12f}, diff {chk - ref:.2e}", flush=True)
    models = {f: fit(restrict(data, fold != f), a.seed) for f in (0, 1)}   # models[f] never saw fold f
    print(f"[s{a.seed}] trained {time.time()-t0:.0f}s; fold sizes {np.bincount(fold).tolist()}", flush=True)
    rows = []
    for k in a.test_fields:
        C, ann, efn = E.field_setup(k, 1); rows.append(evaluate(f"test{k}", C, ann, efn, models, fold, 7))
    for ls in a.listings:
        OPP.METRO_DIR = None
        C, ann, efn = metro_setup(ls, "metro"); rows.append(evaluate("metro", C, ann, efn, models, fold, ls))
    pd.DataFrame(rows).assign(seed=a.seed, sanity_full=chk, sanity_registered=ref).to_csv(
        os.path.join(a.out, f"rows_s{a.seed}.csv"), index=False)
    print(f"[s{a.seed}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
