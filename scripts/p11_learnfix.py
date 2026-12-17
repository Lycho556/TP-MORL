# -*- coding: utf-8 -*-
"""p11_learnfix.py -- P11: two minimal fixes of the learned value correction (Plan B, balanced,
listing option A). Plan and criteria: results_p10_planB/PREREGISTRATION.md, Addenda 4 and 5.

1. Waiting target (kappa > 0): the one-step FQI regresses
       y = EV[u,t] - kappa * max(0, max_{t'>t} EV[u,t'] - EV[u,t])
   instead of EV[u,t], and data collection adds a behaviour rule that ranks by y (so the data
   hold deferred initiations). Trees, features, residual on the announced forecast, n_iter = 1: unchanged.
2. Local metro scenarios (metro_mix): the real station layout of Guangming with random opening
   years per line (uniform over model years 0-20, all stations of a line together) and random
   announcement leads (2-6 years), read through opportunity.METRO_DIR. Training adds such
   scenarios to the cluster fields 101-120. The real schedule is never used in training.

Pilot (validation only):  python scripts/p11_learnfix.py --mode pilot  --version V --kappa K --metro-mix M --seed 0
Formal (registered):      python scripts/p11_learnfix.py --mode formal --version V --kappa K --metro-mix M --seed S
Output: results_p11_learnfix/{mode}_{version}_s{seed}.csv (one row per scenario and rule)."""
import argparse, json, os, shutil, sys, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import p1_common as P
from p1_fqi_job import ev_value
from p1_rolling_horizon import run_rolling, forecast_tables
from exp_fqi_local import make_trees
from tpmorl.rl import fqi
from tpmorl.env import opportunity as OPP
import p3_explore_rulefeat as E
from p3_metro_test import metro_setup
from p9_use_value import now_only
from p10_plan_b import set_profile
from p11_wait_kappa import wait_score

OUT = os.path.join(HERE, "..", "results_p11_learnfix")
REAL_METRO = os.path.join(P.DATASET, "metro")
SCEN_ROOT = os.path.join(os.environ.get("CS_WORKDIR", os.path.join(HERE, "..")), ".cache", "p11_metro_scenarios")
TRAIN_METRO = [(1001 + j, 501 + j) for j in range(20)]      # (schedule seed, field seed), training
VALID_METRO = [(2001 + j, 601 + j) for j in range(10)]      # local validation (gate)
TAUS = (0.05, 0.15)


def _atomic_write(path, write):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp"); os.close(fd)
    write(tmp); os.replace(tmp, path)


def metro_scenario(seed):
    """Folder with a stations.csv of random opening years and leads per line; distances copied."""
    d = os.path.join(SCEN_ROOT, f"s{seed}")
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, "unit_station_distance.csv")):
        _atomic_write(os.path.join(d, "unit_station_distance.csv"),
                      lambda p: shutil.copyfile(os.path.join(REAL_METRO, "unit_station_distance.csv"), p))
    if not os.path.exists(os.path.join(d, "stations.csv")):
        st = pd.read_csv(os.path.join(REAL_METRO, "stations.csv"))
        rng = np.random.default_rng(seed)
        lines = sorted(st.first_line.unique())
        t_open = dict(zip(lines, rng.uniform(0.0, 20.0, len(lines))))
        lead = dict(zip(lines, rng.uniform(2.0, 6.0, len(lines))))
        st["open"] = OPP.METRO_YEAR0 + st.first_line.map(t_open)
        st["announce"] = st["open"] - st.first_line.map(lead)
        _atomic_write(os.path.join(d, "stations.csv"), lambda p: st.to_csv(p, index=False))
    return d


def metro_field(sched_seed, field_seed):
    """One local metro scenario; METRO_DIR stays set until the caller is done with it."""
    OPP.METRO_DIR = metro_scenario(sched_seed)
    G, env_fn, EV, EVm, elig, v_orc, oplan = P.setup(prescreen=20, infra_mode="metro", field_seed=field_seed)
    C = dict(G=G, env_fn=env_fn, EV=EV, EVm=EVm, elig=elig, v_orc=v_orc, oplan=oplan)
    ann = forecast_tables(env_fn(), "announced", True)
    return C, ann, E.wrap_env_fn(env_fn, ann)


def collect_one(C, efn, kappa, seed):
    EV = C["EV"]; Y = wait_score(EV, kappa) if kappa > 0 else EV
    reward = (lambda Q: (lambda u, t: float(Q[u, min(t, Q.shape[1] - 1)])))(Y)
    beh = {"random": None, "myopic": C["EVm"], "temporal_greedy": EV}
    if kappa > 0:
        beh["waiting"] = Y
    return fqi.collect(efn, reward, beh, n_ep_each=2, seed=seed)


def train(seed, kappa, metro_mix, n_train, n_metro):
    data = []
    for k in range(101, 101 + n_train):
        C, ann, efn = E.field_setup(k, 1)
        data += collect_one(C, efn, kappa, seed * 10007 + k)
    if metro_mix:
        for s, f in TRAIN_METRO[:n_metro]:
            C, ann, efn = metro_field(s, f)
            data += collect_one(C, efn, kappa, seed * 10007 + f)
        OPP.METRO_DIR = None
    qa, qb, _ = fqi.fit_double(data, P.BACKUP_GAMMA, lambda: E.ResidualModel(make_trees(seed=seed)()),
                               verbose=False, n_iter=1)
    return qa, qb


def evaluate(C, ann, efn, qa, qb, with_traj, inits=None):
    EV, v = C["EV"], C["v_orc"]
    r = {"rank_announced": run_rolling(C["env_fn"](), lambda t: now_only(ann[t], t), C["elig"])}
    r["learned"] = fqi.rollout(efn, qa, qb, None)[0]
    for tau in TAUS:
        r[f"conservative_{tau:g}"] = E.conservative_rollout(efn, qa, qb, tau)[0]
    if with_traj:
        r["trajectory"] = C["G"].run_policy(C["env_fn"](), EV, C["EVm"], "forecast", quota=int(P.DEFAULTS["quota"]),
                                            rng=np.random.default_rng(0))[0]
    if inits is not None:                 # P12: keep the schedules ({unit: initiation year})
        inits.update({k: {int(u): int(t) for u, t in init.items()} for k, init in r.items()})
    return {k: ev_value(EV, init) / v for k, init in r.items()}


def eval_sets(mode, a):
    """(kind, scenario, listing, C, ann, efn), built one at a time (module settings follow each setup)."""
    if mode == "pilot":
        for k in a.val_fields:
            yield ("cluster", k, 7) + E.field_setup(k, 1)
    else:
        for ls in a.listings:
            OPP.METRO_DIR = None
            yield ("main", "main", ls) + metro_setup(ls, "cluster")
        for k in a.test_fields:
            yield ("test", k, 7) + E.field_setup(k, 1)
        for ls in a.listings:
            OPP.METRO_DIR = None
            yield ("metro", "metro", ls) + metro_setup(ls, "metro")
    for s, f in VALID_METRO[:a.n_val_metro]:
        yield ("metro_local", s, 7) + metro_field(s, f)
    OPP.METRO_DIR = None


def run(a):
    os.makedirs(a.out, exist_ok=True); set_profile("balanced"); t0 = time.time()
    qa, qb = train(a.seed, a.kappa, bool(a.metro_mix), a.n_train, a.n_metro)
    print(f"[{a.mode} {a.version} s{a.seed}] trained ({time.time()-t0:.0f}s)", flush=True)
    rows, sched = [], []
    for kind, scen, ls, C, ann, efn in eval_sets(a.mode, a):
        ini = {} if a.save_sched else None
        res = evaluate(C, ann, efn, qa, qb, with_traj=(a.mode == "formal"), inits=ini)
        if a.save_sched:
            sched += [dict(kind=kind, scen=str(scen), listing=int(ls), rule=k, init=v) for k, v in ini.items()]
        rows += [dict(mode=a.mode, version=a.version, kappa=a.kappa, metro_mix=a.metro_mix, seed=a.seed,
                      kind=kind, scen=scen, listing=ls, rule=k, ratio=v) for k, v in res.items()]
        print(f"  {kind} {scen} ls{ls}: " + " ".join(f"{k} {v:.3f}" for k, v in res.items()), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{a.mode}_{a.version}_s{a.seed}.csv"), index=False)
    if a.save_sched:
        with open(os.path.join(a.out, f"{a.mode}_{a.version}_s{a.seed}_schedules.json"), "w") as f:
            json.dump(sched, f)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"peak memory {rss / 2**20 if sys.platform == 'darwin' else rss / 1024:.0f} MB", flush=True)
    print(f"[{a.mode} {a.version} s{a.seed}] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "formal"], required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--kappa", type=float, default=0.0); ap.add_argument("--metro-mix", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=20); ap.add_argument("--n-metro", type=int, default=20)
    ap.add_argument("--val-fields", type=int, nargs="+", default=list(range(201, 211)))
    ap.add_argument("--n-val-metro", type=int, default=10)
    ap.add_argument("--test-fields", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--listings", type=int, nargs="+", default=[7, 0, 1, 2, 3, 4])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save-sched", action="store_true", help="P12: also write the schedules as JSON")
    run(ap.parse_args())
