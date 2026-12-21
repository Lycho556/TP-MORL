# -*- coding: utf-8 -*-
"""p12_numbers.py -- the core numbers of the revised manuscript (Plan B, balanced, listing option A),
written by code from the registered result files. Re-run after the P12 server results arrive.
Inputs : results_p10_planB/{rules_balanced.csv, indicators_by_rule.csv, diag_ranking_summary.csv}
         results_p12_paper/learn/formal_V3_both_s*.csv (P12 rerun of the registered test; checked equal to P11)
         results_p11_learnfix/{kappa_validation.csv, pilot_summary.csv, SELECTION.json} (selection stage)
Output : results_p12_paper/numbers_core.json, comparison_existing.csv, ladder.csv"""
import glob, json, os
import numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(R, "results_p12_paper"); os.makedirs(OUT, exist_ok=True)
RULE = "conservative_0.05"                     # registered rollout (Addendum 5)


def grp(name):
    return "test" if str(name).startswith("test") else str(name)


def unit(df, kind):                            # unit of comparison: test draw, or listing draw
    return df["scen"] if kind == "test" else df["listing"]


def tci(d):
    d = np.asarray(d, float); m = d.mean()
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=m, scale=d.std(ddof=1) / np.sqrt(len(d)))
    return dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(len(d)), pos=int((d > 0).sum()))


# ---- rules (P10, deterministic) and random/static (P10 indicators)
RB = pd.read_csv(os.path.join(R, "results_p10_planB/rules_balanced.csv"))
RB["grp"] = RB.eval_field.map(grp); RB["u"] = np.where(RB.grp == "test", RB.eval_field.str[4:], RB.listing.astype(str))
IND = pd.read_csv(os.path.join(R, "results_p10_planB/indicators_by_rule.csv"))
IND["grp"] = IND.field.map(grp); IND["u"] = np.where(IND.grp == "test", IND.field.str[4:], IND.listing.astype(str))
# ---- learned: P12 rerun of the registered test (same code and seeds as P11; checked equal ratio by ratio)
L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "results_p12_paper/learn/formal_V3_both_s*.csv")))])
_L11 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "results_p11_learnfix/formal_V3_both_s*.csv")))])
_m = L.merge(_L11, on=["seed", "kind", "scen", "listing", "rule"], suffixes=("", "_p11"))
assert len(_m) == len(L) == len(_L11) == 800 and (_m.ratio - _m.ratio_p11).abs().max() == 0
L["scen"] = L.scen.astype(str); L["u"] = np.where(L.kind == "test", L.scen, L.listing.astype(str))
DG = pd.read_csv(os.path.join(R, "results_p10_planB/diag_ranking_summary.csv")).set_index("grp")

num = {}; ladder = []; comp = []
for g in ["main", "test", "metro"]:
    rb = RB[RB.grp == g].pivot_table(index="u", columns="rule", values="ratio")
    ind = IND[IND.grp == g]
    rnd = ind[ind.rule == "random"].groupby("u").ratio.mean()
    sta = ind[ind.rule == "static_rank"].set_index("u").ratio
    lw = L[L.kind == g].pivot_table(index=["u", "seed"], columns="rule", values="ratio")
    lu = lw.groupby("u").mean()                                     # mean over seeds per unit
    # rules from P10 and the learned run must agree on the shared rules
    chk = float((lu["rank_announced"] - rb.loc[lu.index, "rank_announced"]).abs().max())
    chk2 = float((lu["trajectory"] - rb.loc[lu.index, "trajectory"]).abs().max())
    d = dict(random=float(rnd.mean()), persistence=float(rb.persistence.mean()), static_rank=float(sta.mean()),
             rank_announced=float(rb.rank_announced.mean()), trajectory=float(rb.trajectory.mean()),
             learned=float(lu[RULE].mean()), best_year_first=float(DG.loc[g, "best_year_first"]),
             rh_full=float(rb.rh_full.mean()), check_rank_p10_vs_p11=chk, check_traj_p10_vs_p11=chk2,
             n_units=int(len(rb)), n_learned_runs=int(len(lw)))
    d["learned_sd_runs"] = float(lw[RULE].std(ddof=1)) if len(lw) > 1 else float("nan")
    for r_ in ["persistence", "rank_announced", "trajectory", "rh_full"]:
        d[f"{r_}_sd"] = float(rb[r_].std(ddof=1))
    d["info"] = d["trajectory"] - d["persistence"]; d["coord"] = d["rh_full"] - d["trajectory"]
    d["ann_gain"] = d["rank_announced"] - d["persistence"]; d["ann_share_of_info"] = d["ann_gain"] / d["info"]
    d["coord_minus_info"] = tci((rb.rh_full - rb.trajectory) - (rb.trajectory - rb.persistence))
    d["learned_minus_rank"] = tci(lu[RULE] - lu["rank_announced"])
    d["learned_minus_traj"] = tci(lu[RULE] - lu["trajectory"])
    d["learned_gap_closed"] = (d["learned"] - d["rank_announced"]) / (d["rh_full"] - d["rank_announced"])
    d["waiting_captures"] = float(DG.loc[g, "waiting_captures"])
    d["prop1_identical_all"] = bool(RB[RB.grp == g].prop1_identical.all())
    for base in ["persistence", "static_rank"]:
        b = rb[base] if base != "static_rank" else sta
        for who, x in (("rank_announced", rb.rank_announced), ("learned", lu[RULE])):
            uu = x.index.intersection(b.index)
            comp.append(dict(field=g, method=who, against=base, method_mean=float(x.loc[uu].mean()),
                             against_mean=float(b.loc[uu].mean()), diff=tci(x.loc[uu] - b.loc[uu])["mean"],
                             lo=tci(x.loc[uu] - b.loc[uu])["lo"], hi=tci(x.loc[uu] - b.loc[uu])["hi"],
                             rel=float(x.loc[uu].mean() / b.loc[uu].mean() - 1)))
    num[g] = d
    for r_, lab in [("random", "Random"), ("persistence", "Persistence greedy"), ("static_rank", "Static ranking"),
                    ("rank_announced", "Ranking on announced plans"), ("learned", "TP-RL (this study)"),
                    ("trajectory", "Trajectory-informed greedy"), ("best_year_first", "Best year first (full information)"),
                    ("rh_full", "Rolling horizon, full")]:
        ladder.append(dict(field=g, rule=r_, label=lab, ratio=d[r_]))
# delivered quantities of ranking on announced plans against the existing approaches (P10)
q = IND[IND.rule.isin(["persistence", "static_rank", "rank_announced", "reference"])]
qq = q.groupby(["grp", "rule"])[["farmland_ha", "floor_all_m2", "floor_res_m2", "floor_x_infra"]].mean()
qq["infra_at_completion"] = qq.floor_x_infra / qq.floor_all_m2
num["quantities_rules"] = {f"{g}|{r}": {k: float(v) for k, v in row.items()} for (g, r), row in qq.iterrows()}
# selection of the correction
K = pd.read_csv(os.path.join(R, "results_p11_learnfix/kappa_validation.csv")).pivot_table(index="field", columns="rule", values="ratio").mean()
num["kappa_validation"] = {k: float(v) for k, v in K.items()}
num["selection"] = json.load(open(os.path.join(R, "results_p11_learnfix/SELECTION.json")))
json.dump(num, open(os.path.join(OUT, "numbers_core.json"), "w"), indent=1)
pd.DataFrame(comp).to_csv(os.path.join(OUT, "comparison_existing.csv"), index=False)
pd.DataFrame(ladder).to_csv(os.path.join(OUT, "ladder.csv"), index=False)
for g in ["main", "test", "metro"]:
    d = num[g]
    print(g, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if not isinstance(v, dict)})
    for k in ["coord_minus_info", "learned_minus_rank", "learned_minus_traj"]:
        print("   ", k, {a: round(b, 4) for a, b in d[k].items()})
print(pd.DataFrame(comp).round(4).to_string(index=False))
print(qq.round(3).to_string())
print({k: round(v, 3) for k, v in num["kappa_validation"].items()})
