# -*- coding: utf-8 -*-
"""p12_learned_indicators.py -- planning quantities, loss decomposition and overlap of the learned
correction's schedules (results_p12_paper/learn/formal_*_schedules.json, saved by p11_learnfix
--save-sched), under Plan B (balanced, listing option A). Addendum 6, step 2.
Same quantities as p10_indicators.py (floor area by use, farmland, Luo indicators, expected
infrastructure level at completion), on the same fields: main (listing draws 7, 0-4), test 1-10
(listing draw 7), metro (listing draws 7, 0-4). The rule schedules are recomputed here (deterministic)
so that every rule is measured by the same code.
Usage: PYTHONPATH=src python scripts/p12_learned_indicators.py [--versions V3_both] [--rule conservative_0.05]
Output: results_p12_paper/indicators.csv, decomposition.csv, overlap.csv"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling
from p9_use_value import fields, now_only
from p10_plan_b import set_profile
from p10_indicators import static_rank, InfraAtCompletion, quantities
from tpmorl.env import schedule as S
from tpmorl.eval import ev as EVM
import exp_temporal_gate as G

OUT = os.path.join(HERE, "..", "results_p12_paper")


def load_learned(versions, rule):
    """{(version, seed, kind, scen, listing): init} for the requested rollout."""
    out = {}
    for v in versions:
        for f in sorted(glob.glob(os.path.join(OUT, "learn", f"formal_{v}_s*_schedules.json"))):
            seed = int(__import__("re").search(r"_s(\d+)_schedules\.json$", f).group(1))
            for r in json.load(open(f)):
                if r["rule"] == rule:
                    out[(v, seed, r["kind"], str(r["scen"]), int(r["listing"]))] = {int(u): int(t) for u, t in r["init"].items()}
    return out


def key_of(name):
    """p9 field name -> (kind, scen) of p11_learnfix."""
    if name.startswith("test"):
        return "test", name[4:]
    return name, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["V3_both"]); ap.add_argument("--rule", default="conservative_0.05")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(); set_profile("balanced"); t0 = time.time()
    L = load_learned(a.versions, a.rule)
    print(f"{len(L)} learned schedules loaded", flush=True)
    rows, dec, ov = [], [], []; Q = None; quota = int(P.DEFAULTS["quota"])
    for name, ls, C, ann, efn in fields():
        e = C["env_fn"](); EV, v = C["EV"], C["v_orc"]
        if Q is None:
            Q = quantities(P.DATASET)
        by = np.array([S.BUILD_YEARS_BY_CHANNEL[int(c)] for c in e.ch], int)
        tau = int(S.TAU_VALID + S.TAU_EXT)
        pi = EVM.ev_matrix(e.opp, np.ones(e.n), e.T, e.T_eval, by, S.HAZARD, tau, gamma=1.0, use_value_mult=False)
        piI = EVM.ev_matrix(InfraAtCompletion(e.opp), np.ones(e.n), e.T, e.T_eval, by, S.HAZARD, tau, gamma=1.0)
        sched = {("static_rank", "", -1): static_rank(C["env_fn"](), e.farcap * e.ncell, quota)}
        for s_ in range(5):
            sched[("random", "", s_)] = C["G"].run_policy(C["env_fn"](), EV, C["EVm"], "random", quota=quota,
                                                       rng=np.random.default_rng(s_))[0]
        for tag, kind in (("persistence", "myopic"), ("trajectory", "forecast")):
            sched[(tag, "", -1)] = C["G"].run_policy(C["env_fn"](), EV, C["EVm"], kind, quota=quota, rng=np.random.default_rng(0))[0]
        sched[("rank_announced", "", -1)] = run_rolling(C["env_fn"](), lambda t: now_only(ann[t], t), C["elig"])
        sched[("rh_full", "", -1)] = run_rolling(C["env_fn"](), lambda t: EV, C["elig"])
        sched[("reference", "", -1)] = dict(C["oplan"])
        kind, scen = key_of(name)
        for (ver, seed, k, s, l), init in L.items():
            if k == kind and s == scen and l == ls:
                sched[("learned", ver, seed)] = init
        for (rule, ver, seed), init in sched.items():
            u = np.array(sorted(init), int); t = np.array([init[x] for x in u], int)
            r = dict(field=name, listing=ls, rule=rule, version=ver, seed=seed, ratio=ev_value(EV, init) / v, n_init=len(u))
            p = pi[u, t] if len(u) else np.zeros(0)
            for q, arr in Q.items():
                r[q] = float((p * arr[u]).sum()) if len(u) else 0.0
            r["floor_x_infra"] = float((piI[u, t] * Q["floor_all_m2"][u]).sum()) if len(u) else 0.0
            for k2 in ("res", "com", "ind"):
                r[f"floor_{k2}_x_infra"] = float((piI[u, t] * Q[f"floor_{k2}_m2"][u]).sum()) if len(u) else 0.0
            best = EV[:, :e.T].argmax(1)
            r["best_year_share"] = float(np.mean([EV[x, init[x]] / EV[x, :e.T].max() for x in u if EV[x, :e.T].max() > 0])) if len(u) else np.nan
            r["late_gt5"] = float(np.mean(t - best[u] > 5)) if len(u) else np.nan
            r["early"] = float(np.mean(t - best[u] < 0)) if len(u) else np.nan
            r["best_year_hit"] = float(np.mean(t == best[u])) if len(u) else np.nan
            rows.append(r)
            if rule != "reference":
                d = G.decompose(EV, init, quota, C["elig"], v)
                dec.append(dict(field=name, listing=ls, rule=rule, version=ver, seed=seed,
                                loss_selection=d["loss_selection"], loss_timing=d["loss_timing"], reference=v))
        names = [k for k in sched if k[0] != "random"]
        for i, k1 in enumerate(names):
            for k2 in names[i + 1:]:
                s1, s2 = sched[k1], sched[k2]; com = set(s1) & set(s2)
                ov.append(dict(field=name, listing=ls, a=k1[0], a_version=k1[1], a_seed=k1[2], b=k2[0], b_version=k2[1], b_seed=k2[2],
                               common=len(com), same_year=sum(s1[x] == s2[x] for x in com)))
        print(f"{name} ls{ls} done ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "indicators.csv"), index=False)
    pd.DataFrame(dec).to_csv(os.path.join(a.out, "decomposition.csv"), index=False)
    pd.DataFrame(ov).to_csv(os.path.join(a.out, "overlap.csv"), index=False)


if __name__ == "__main__":
    main()
