# -*- coding: utf-8 -*-
"""p9_summary.py -- summaries of the P9 use-value test (rev40), by the criteria of
results_p9_usevalue/PREREGISTRATION.md.
Usage: PYTHONPATH=src python scripts/p9_summary.py
Reads results_p9_usevalue/rules_*.csv and learned_*_s*.csv; writes rules_summary.csv,
learned_summary.csv, learned_by_draw.csv, env_check.csv and concentration.csv."""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
R = os.path.join(HERE, "..", "results_p9_usevalue")
RUNS = [("W0", "none"), ("W1", "none"), ("W2", "none"), ("W1", "p1station"), ("W1", "p5res"),
        ("WI010", "none"), ("WI050", "none"), ("WI075", "none"), ("WI100", "none")]


def tci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def grp(f):
    return np.where(f.str.startswith("test"), "test", f)


def rules_summary():
    allr = pd.concat([pd.read_csv(os.path.join(R, f"rules_{w}_{v}.csv")) for w, v in RUNS])
    allr["grp"] = grp(allr.eval_field)
    out = []
    for (w, v), g in allr.groupby(["wset", "variant"], sort=False):
        rec = dict(wset=w, variant=v, prop1_all=bool(g.prop1_identical.all()),
                   reference_main=float(g[g.grp == "main"].reference.iloc[0]))
        for gname in ["main", "test", "metro"]:
            p = g[g.grp == gname].pivot_table(index="eval_field" if gname == "test" else "listing",
                                              columns="rule", values="ratio")
            info = p.trajectory - p.persistence; coord = p.rh_full - p.trajectory
            for r in ["persistence", "rank_announced", "trajectory", "rh_full"]:
                rec[f"{gname}_{r}"] = p[r].mean()
            rec[f"{gname}_info"] = info.mean(); rec[f"{gname}_coord"] = coord.mean()
            rec[f"{gname}_share"] = (((p.rank_announced - p.persistence) / (p.trajectory - p.persistence)).mean()
                                     if gname != "metro" else
                                     (p.rank_announced.mean() - p.persistence.mean()) / (p.trajectory.mean() - p.persistence.mean()))
            m, lo, hi = tci(coord - info)
            rec[f"{gname}_cmi"], rec[f"{gname}_cmi_lo"], rec[f"{gname}_cmi_hi"] = m, lo, hi
            rec[f"{gname}_n_coord_gt_info"] = int((coord > info).sum())
        if rec["main_info"] > rec["main_coord"] and rec["test_cmi_hi"] < 0:
            q1 = "HOLDS"
        elif rec["test_cmi_lo"] > 0 and rec["main_coord"] > rec["main_info"]:
            q1 = "REVERSED"
        else:
            q1 = "NOT RESOLVED"
        rec["Q1"] = q1; out.append(rec)
    S = pd.DataFrame(out); S.to_csv(os.path.join(R, "rules_summary.csv"), index=False)
    return allr, S


def learned_summary(allr):
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "learned_W1_s*.csv")))])
    rk = allr[(allr.wset == "W1") & (allr.variant == "none") & (allr.rule == "rank_announced")]
    rk = rk.rename(columns={"eval_field": "eval", "ratio": "rank"})[["eval", "listing", "rank"]]
    tr = allr[(allr.wset == "W1") & (allr.variant == "none") & (allr.rule == "trajectory")]
    tr = tr.rename(columns={"eval_field": "eval", "ratio": "traj"})[["eval", "listing", "traj"]]
    L = L.merge(rk, on=["eval", "listing"]).merge(tr, on=["eval", "listing"])
    L["diff"] = L.learned - L["rank"]; L["grp"] = grp(L["eval"])
    out, bydraw = [], []
    for gname in ["test", "main", "metro"]:
        g = L[L.grp == gname]
        unit = "eval" if gname == "test" else "listing"
        d = g.groupby(unit)[["learned", "rank", "traj", "diff"]].mean()
        m, lo, hi = tci(d["diff"])
        verdict = "SUPPORTED" if lo > 0 else ("WORSE" if hi < 0 else "NO GAIN")
        out.append(dict(field=gname, n_units=len(d), seeds=g.seed.nunique(), learned=d.learned.mean(), rank=d["rank"].mean(),
                        traj=d.traj.mean(), diff=m, lo=lo, hi=hi, runs_above=int((g["diff"] > 0).sum()), runs=len(g),
                        Q4=verdict if gname == "test" else "reported"))
        d = d.reset_index(); d["field"] = gname; bydraw.append(d)
    pd.concat(bydraw).to_csv(os.path.join(R, "learned_by_draw.csv"), index=False)
    S = pd.DataFrame(out); S.to_csv(os.path.join(R, "learned_summary.csv"), index=False)
    return S


def env_check():
    """W0 learned correction, seed 0, this environment, against the published seed-0 test run."""
    f = os.path.join(R, "learned_W0_s0.csv")
    if not os.path.exists(f):
        return None
    a = pd.read_csv(f); a["k"] = a["eval"].str.replace("test", "field")
    b = pd.read_csv(os.path.join(HERE, "..", "results_p3_formal", "test_s0.csv"))
    b = b[b.rule == "residual_one_step"][["eval_field", "ratio"]].rename(columns={"eval_field": "k", "ratio": "published"})
    m = a.merge(b, on="k"); m["diff"] = m.learned - m.published
    m.to_csv(os.path.join(R, "env_check.csv"), index=False)
    return m


def sweep_summary(S):
    """E1 (PREREGISTRATION_sweep.md): effective competition c = N_eff / (K T) and the balance."""
    C = pd.read_csv(os.path.join(R, "concentration.csv"))
    rows = []
    for _, c in C.iterrows():
        s = S[(S.wset == c.wset) & (S.variant == c.variant)].iloc[0]
        kind = "equal values" if c.wset == "W0" else ("use variant" if c.variant != "none" else "industrial weight")
        rows.append(dict(kind=kind, wset=c.wset, variant=c.variant, w_industrial=c.w_industrial, K=3,
                         n_eff=c.n_eff, c=c.n_eff / (3 * 25), info=s.main_info, coord=s.main_coord,
                         balance=s.main_coord - s.main_info, Q1=s.Q1))
    n0 = float(C[(C.wset == "W0") & (C.variant == "none")].n_eff.iloc[0])
    Q = pd.read_csv(os.path.join(HERE, "..", "results_p4", "quota_summary.csv"))
    for _, q in Q[Q.quota != 3].iterrows():
        rows.append(dict(kind="annual capacity", wset="W0", variant="none", w_industrial=1.0, K=int(q.quota),
                         n_eff=n0, c=n0 / (q.quota * 25), info=q["info"], coord=q.coord,
                         balance=q.coord - q["info"], Q1="main field only"))
    D = pd.DataFrame(rows).sort_values("c").reset_index(drop=True)
    rho, p = stats.spearmanr(D.c, D.balance)
    pos, neg = D[D.balance > 0].c, D[D.balance < 0].c
    sep = bool(pos.max() < neg.min())
    verdict = "SUPPORTED" if rho <= -0.7 else ("WEAK" if rho < -0.3 else "NOT SUPPORTED")
    D.to_csv(os.path.join(R, "sweep_competition.csv"), index=False)
    pd.DataFrame([dict(spearman=rho, p=p, n=len(D), S2=verdict, separable=sep,
                       c_max_coord_gt_info=pos.max(), c_min_info_gt_coord=neg.min())]).to_csv(
        os.path.join(R, "sweep_verdict.csv"), index=False)
    return D, rho, p, verdict, sep


if __name__ == "__main__":
    allr, S = rules_summary()
    print(S[["wset", "variant", "main_info", "main_coord", "test_cmi", "test_cmi_lo", "test_cmi_hi", "prop1_all", "Q1"]].round(3).to_string())
    if glob.glob(os.path.join(R, "learned_W1_s*.csv")):
        print(learned_summary(allr).round(4).to_string())
    if os.path.exists(os.path.join(R, "concentration.csv")) and "n_eff" in pd.read_csv(os.path.join(R, "concentration.csv")).columns:
        D, rho, p, verdict, sep = sweep_summary(S)
        print(D[["kind", "w_industrial", "K", "n_eff", "c", "info", "coord", "balance", "Q1"]].round(3).to_string())
        print(f"Spearman(c, balance) = {rho:.3f} (p = {p:.4f}, n = {len(D)}): {verdict}; single threshold separates: {sep}")
    m = env_check()
    if m is not None:
        print("environment check (W0, seed 0, test draws): mean |learned - published| =",
              round(float(m["diff"].abs().mean()), 4), "max", round(float(m["diff"].abs().max()), 4))
