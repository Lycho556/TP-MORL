# -*- coding: utf-8 -*-
"""p10_summary.py -- summaries of the Plan B test by the criteria of results_p10_planB/PREREGISTRATION.md.
Usage: PYTHONPATH=src python scripts/p10_summary.py
Reads rules_{profile}.csv and learned_{profile}_s*.csv; writes rules_summary.csv and learned_summary.csv."""
import glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from p9_summary import tci, grp
R = os.path.join(HERE, "..", "results_p10_planB")
PROFILES = ["balanced", "growth", "people_env"]


def rules_summary():
    allr = pd.concat([pd.read_csv(os.path.join(R, f"rules_{p}.csv")) for p in PROFILES
                      if os.path.exists(os.path.join(R, f"rules_{p}.csv"))])
    allr["grp"] = grp(allr.eval_field)
    out = []
    for prof, g in allr.groupby("profile", sort=False):
        rec = dict(profile=prof, prop1_all=bool(g.prop1_identical.all()))
        for gname in ["main", "test", "metro"]:
            p = g[g.grp == gname].pivot_table(index="eval_field" if gname == "test" else "listing",
                                              columns="rule", values="ratio")
            info = p.trajectory - p.persistence; coord = p.rh_full - p.trajectory
            for r in ["persistence", "rank_announced", "trajectory", "rh_full"]:
                rec[f"{gname}_{r}"] = p[r].mean()
            rec[f"{gname}_info"] = info.mean(); rec[f"{gname}_coord"] = coord.mean()
            m, lo, hi = tci(coord - info)
            rec[f"{gname}_cmi"], rec[f"{gname}_cmi_lo"], rec[f"{gname}_cmi_hi"] = m, lo, hi
            rec[f"{gname}_n_coord_gt_info"] = int((coord > info).sum())
        if rec["main_info"] > rec["main_coord"] and rec["test_cmi_hi"] < 0:
            q = "HOLDS"
        elif rec["test_cmi_lo"] > 0 and rec["main_coord"] > rec["main_info"]:
            q = "REVERSED"
        else:
            q = "NOT RESOLVED"
        rec["C2"] = q; out.append(rec)
    S = pd.DataFrame(out); S.to_csv(os.path.join(R, "rules_summary.csv"), index=False)
    return allr, S


def learned_summary(allr, profile="balanced"):
    fs = sorted(glob.glob(os.path.join(R, f"learned_{profile}_s*.csv")))
    if not fs:
        return None
    L = pd.concat([pd.read_csv(f) for f in fs])
    rk = allr[(allr.profile == profile) & (allr.rule == "rank_announced")]
    rk = rk.rename(columns={"eval_field": "eval", "ratio": "rank"})[["eval", "listing", "rank"]]
    rf = allr[(allr.profile == profile) & (allr.rule == "rh_full")]
    rf = rf.rename(columns={"eval_field": "eval", "ratio": "rhF"})[["eval", "listing", "rhF"]]
    M = L.merge(rk, on=["eval", "listing"]).merge(rf, on=["eval", "listing"])
    out = []
    for gname, g in M.assign(grp=grp(M["eval"])).groupby("grp"):
        d = g.groupby(["eval", "listing"]).agg(learned=("learned", "mean"), rank=("rank", "first"), rhF=("rhF", "first"))
        m, lo, hi = tci(d.learned - d["rank"])
        out.append(dict(profile=profile, eval=gname, n_seeds=int(L.seed.nunique()), n_draws=len(d),
                        learned=d.learned.mean(), rank=d["rank"].mean(), rh_full=d.rhF.mean(),
                        gain=m, gain_lo=lo, gain_hi=hi, room=(d.rhF - d["rank"]).mean(),
                        C3=("GAIN" if lo > 0 else "NO GAIN")))
    S = pd.DataFrame(out); S.to_csv(os.path.join(R, "learned_summary.csv"), index=False)
    return S


if __name__ == "__main__":
    allr, S = rules_summary()
    pd.set_option("display.width", 200)
    print(S[["profile", "prop1_all", "main_info", "main_coord", "test_info", "test_coord", "test_cmi", "test_cmi_lo",
             "test_cmi_hi", "test_n_coord_gt_info", "metro_info", "metro_coord", "C2"]].round(3).to_string())
    print(S[["profile", "main_persistence", "main_rank_announced", "main_trajectory", "main_rh_full",
             "test_persistence", "test_rank_announced", "test_trajectory", "test_rh_full"]].round(3).to_string())
    L = learned_summary(allr)
    if L is not None:
        print(L.round(3).to_string())
