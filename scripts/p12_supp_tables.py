# -*- coding: utf-8 -*-
"""p12_supp_tables.py -- supplementary tables under the balanced valuation (Plan B), written by code.
Reads the P12 reruns (results_p12_paper/{rules, rules_local, learn, spatial_holdout}) and writes
results_p12_paper/tex/supp_tables.json ({label: tabular}) and results_p12_paper/numbers_supp.json
(numbers quoted in the supplement text). Usage: python scripts/p12_supp_tables.py"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
P = os.path.join(ROOT, "results_p12_paper"); RR = os.path.join(P, "rules")
f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"


def sg(x, d=3):
    """signed number in math mode; exact zero as 0"""
    if abs(x) < 0.5 * 10 ** -d:
        return "$0$"
    return f"${'+' if x > 0 else '-'}{abs(x):.{d}f}$"


def tci(v):
    v = np.asarray(v, float); m = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def tab(spec, head, rows):
    return "\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}"


T, N = {}, {}
RULES4 = ["persistence", "rh_announced", "trajectory", "rh_full"]

# ---- prescreen, metro, field variants (rolling_results)
R = pd.read_csv(os.path.join(RR, "results_p1/rolling/rolling_results.csv"))
def piv(q):
    return R.query(q).pivot_table(index="listing_seed", columns="rule", values="ratio")
def row5(x):
    i, c = x.trajectory - x.persistence, x.rh_full - x.trajectory
    return [x[k].mean() for k in RULES4] + [i.mean(), c.mean()], float(min(i.min(), c.min()))
rows, mins = [], []
for lab, q in [("10", "infra_mode=='cluster' and conformity and variant=='base' and M==10"),
               ("20", "infra_mode=='cluster' and conformity and variant=='base' and M==20"),
               ("50", "infra_mode=='cluster' and conformity and variant=='base' and M==50"),
               ("All", "infra_mode=='cluster' and conformity and variant=='base' and M==0"),
               ("20, no gate", "infra_mode=='cluster' and not conformity and variant=='base' and M==20"),
               ("20, metro", "infra_mode=='metro' and conformity and variant=='base' and M==20")]:
    v, mn = row5(piv(q)); mins.append(mn)
    rows.append(("\\midrule\n" if lab == "20, no gate" else "") + lab + " & " + " & ".join(f3(a) for a in v) + " \\\\")
    N[f"prescreen|{lab}"] = dict(zip(RULES4 + ["info", "coord"], v))
N["prescreen_min_gain"] = min(mins)
T["prescreen"] = tab("@{}lcccccc@{}", " & Persistence & Announced & Trajectory- & Rolling, & & \\\\\n$M$ & greedy & plans & informed & full & Inform. & Coord. \\\\", rows)

L = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(P, "learn", "formal_V3_both_s*.csv"))])
LM = L[(L.kind == "metro") & (L.rule == "conservative_0.05")].ratio
rows = []
for lab, M in [("20", 20), ("All", 0)]:
    v, _ = row5(piv(f"infra_mode=='metro' and conformity and variant=='base' and M=={M}"))
    lc = f"${LM.mean():.3f} \\pm {LM.std(ddof=1):.3f}$" if M == 20 else "---"
    rows.append(f"{lab} & {f3(v[0])} & {f3(v[1])} & {lc} & {f3(v[2])} & {f3(v[3])} & {f3(v[4])} & {f3(v[5])} \\\\")
    N[f"metro|{lab}"] = dict(zip(RULES4 + ["info", "coord"], v))
N["metro_learned"] = dict(mean=float(LM.mean()), sd=float(LM.std(ddof=1)), n=int(len(LM)))
T["metro"] = tab("@{}lccccccc@{}", "  & Persistence & Announced & Learned value & Trajectory- & Rolling, & & \\\\\n$M$ & greedy & plans & correction$^{\\dagger}$ & informed & full & Inform. & Coord. \\\\", rows)

rows = []
for lab, var in [("Main configuration", "base"), ("Amplitude $\\times 0.5$", "amp_low"), ("Amplitude $\\times 1.5$", "amp_high"),
                 ("Window 2--4 yr", "win_narrow"), ("Window 6--10 yr", "win_broad"), ("Onset 0.05--0.35", "onset_early"),
                 ("Onset 0.40--0.75", "onset_late")]:
    x = piv(f"infra_mode=='cluster' and conformity and variant=='{var}' and M==20 and listing_seed==7")
    v, mn = row5(x); rows.append(lab + " & " + " & ".join(f3(a) for a in v) + " \\\\")
    N[f"fields|{var}"] = dict(zip(RULES4 + ["info", "coord"], v), min_gain=mn)
T["fields"] = tab("@{}lcccccc@{}", " & Persistence & Announced & Trajectory- & Rolling, & & \\\\\nField variant & greedy & plans & informed & full & Inform. & Coord. \\\\", rows)

# ---- Proposition 1 checks
S = pd.read_csv(os.path.join(RR, "results_p2/separability_check.csv")); E = pd.read_csv(os.path.join(RR, "results_p2/equivalence_check.csv"))
N["prop1"] = dict(max_rel_dev=float(S.max_rel_dev.max()), configs=int(len(E)), units_differ=int(E.units_differ.max()),
                  settings=int(E.groupby(["infra_mode", "conformity", "M"]).ngroups), listings=int(E.listing_seed.nunique()))

# ---- information ablation and announcement lead (ten test draws)
W = pd.read_csv(os.path.join(P, "rules_local/results_p2_diag/waiting_value.csv"))
A = pd.read_csv(os.path.join(P, "rules_local/results_p2_diag/announce_lead.csv"))
base = W[(W["info"] == "announced (rule in paper)") & (W.use == "rank")].set_index("field").ratio
assert np.allclose(base.sort_index(), A[(A.lead == 4) & ~A.pbc_true & (A.use == "rank")].set_index("field").ratio.sort_index())
def cell(s):
    d = (s - base.reindex(s.index)); return f"{s.mean():.3f} ({s.std(ddof=1):.3f})", d
rows = []
for lab, key in [("Announced (rule of Section~\\ref{sec:q2})", "announced (rule in paper)"), ("+ true $P$, $B$, $C$", "+ true P/B/C, announced infra"),
                 ("+ true infrastructure", "frozen P/B/C, + true infra"), ("All trajectories true", "true P/B/C and true infra")]:
    out = []
    for use in ("rank", "rolling"):
        s = W[(W["info"] == key) & (W.use == use)].set_index("field").ratio; c, d = cell(s)
        out += [c, "---" if (key.startswith("announced") and use == "rank") or (key.startswith("announced") and use == "rolling" and np.allclose(d, 0)) else f"{sg(d.mean())} ({int((d > 1e-9).sum())})"]
        N[f"ablation|{key}|{use}"] = float(s.mean())
    rows.append(lab + " & " + " & ".join(out) + " \\\\")
rows[-1] += "\n\\midrule"
for lead in (8, 12):
    for pbc in (False, True):
        out = []
        for use in ("rank", "rolling"):
            s = A[(A.lead == lead) & (A.pbc_true == pbc) & (A.use == use)].set_index("field").ratio; c, d = cell(s)
            out += [c, f"{sg(d.mean())} ({int((d > 1e-9).sum())})"]; N[f"lead|{lead}|{pbc}|{use}"] = float(s.mean())
        rows.append((f"Announced, {lead}-year lead" if not pbc else "\\quad + true $P$, $B$, $C$") + " & " + " & ".join(out) + " \\\\")
T["ablation"] = tab("@{}lcccc@{}", " & \\multicolumn{2}{c}{Ranking} & \\multicolumn{2}{c}{Coordination} \\\\\nForecast & Ratio & Difference & Ratio & Difference \\\\", rows)

# ---- capacity and discounting
Q = pd.read_csv(os.path.join(RR, "results_p4/quota_summary.csv")); G = pd.read_csv(os.path.join(RR, "results_p4/gamma_summary.csv"))
qcols = ["persistence", "rh_announced", "trajectory", "rh_full", "info", "coord"]
rows = [f"$K = {int(r.quota)}$ ($\\rho = {r.rho:.1f}$) & " + " & ".join(f3(r[c]) for c in qcols) + f" & {100 * r.ann_share_of_info:.0f} \\\\" for _, r in Q.iterrows()]
rows[-1] += "\n\\midrule"
rows += [f"$\\gamma = {r.gamma:.2f}$ & " + " & ".join(f3(r[c]) for c in qcols) + f" & {100 * r.ann_share_of_info:.0f} \\\\" for _, r in G.iterrows()]
N["quota"] = Q.to_dict("records"); N["gamma"] = G.to_dict("records")
N["quota_gamma_min_gain"] = float(min(Q.info_min.min(), Q.coord_min.min(), G.info_min.min(), G.coord_min.min()))
T["quota"] = tab("@{}lccccccc@{}", " & Persistence & Announced & Trajectory- & Rolling, & & & Ann./ \\\\\nSetting & greedy & plans & informed & full & Inform. & Coord. & Inform. (\\%) \\\\", rows)

# ---- metro catchment and premium shape
MS = pd.read_csv(os.path.join(RR, "results_p4/metro_start_now.csv"))
pf = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}"
PREM = {"declines after opening": "declines", "held after opening": "held at peak"}
rows = [f"{int(r.r_full)}/{int(r.r_zero)} & {PREM[r.premium]} & {int(r.catch_n_near)} & {100 * r.catch_near:.0f} & {100 * r.catch_far:.0f} & "
        f"{sg(r.catch_diff, 2)} & {sg(r.catch_lo, 2)} to {sg(r.catch_hi, 2)} & {pf(r.catch_p)} \\\\" for _, r in MS.iterrows()]
N["metroshape"] = MS.to_dict("records")
T["metroshape"] = tab("@{}llcccccc@{}", "Catchment (m) & Premium & Units near & Near (\\%) & Far (\\%) & Difference & 95\\% interval & $p$ \\\\", rows)

# ---- correlogram
CR = pd.read_csv(os.path.join(RR, "results_p4/correlogram_runs.csv"))
rows = []
for b, g in CR.groupby("band_km"):
    rows.append(f"{b:.1f} & {g.mean_neighbours.mean():.1f} & {g.isolates.mean():.1f} & ${g.I.min():.2f}$ to ${g.I.max():.2f}$ & {int((g.p < 0.05).sum())} \\\\")
    N[f"correlogram|{b}"] = dict(I_min=float(g.I.min()), I_max=float(g.I.max()), p_min=float(g.p.min()), n_sig=int((g.p < 0.05).sum()), runs=len(g))
N["correlogram_rules"] = sorted(CR.rule.unique()); N["correlogram_runs"] = int(CR.groupby("band_km").size().iloc[0])
T["correlogram"] = tab("@{}lcccc@{}", f"Band (km) & Neighbours & Isolates & Range of $I$ & Runs with $p < 0.05$ (of {N['correlogram_runs']}) \\\\", rows)

# ---- spatial extensions
E1 = pd.read_csv(os.path.join(RR, "results_p5_spatial/E1_subdistrict_capacity.csv"))
lab1 = [("persistence_greedy", "Persistence greedy"), ("rh_current", "Rolling horizon, current"), ("announced_greedy", "Ranking on announced plans"),
        ("rh_announced", "Rolling horizon, announced"), ("trajectory_greedy", "Trajectory-informed greedy"), ("rh_full", "Rolling horizon, full")]
rows = []
for k, lab in lab1:
    rows.append(lab + " & " + " & ".join(f"${E1[(E1['mode'] == m) & (E1.rule == k)].ratio.mean():.3f} \\pm {E1[(E1['mode'] == m) & (E1.rule == k)].ratio.std(ddof=1):.3f}$"
                                       for m in ("none", "cap1", "balanced")) + " \\\\")
N["E1_ref_share"] = {m: float((E1[E1['mode'] == m].ratio_unconstr / E1[E1['mode'] == m].ratio).mean()) for m in ("cap1", "balanced")}
T["E1"] = tab("@{}lccc@{}", "Rule & None & Per-year cap & Balanced quotas \\\\", rows)

F = os.path.join(RR, "results_p5_spatial/fields")
E2 = pd.read_csv(os.path.join(F, "main_d2_E2.csv")); LS = pd.read_csv(os.path.join(F, "main_d2_LS.csv")).set_index("beta")
betas = [0.0, 0.1, 0.25, 0.5]; rows = []
for k, lab in [("persistence_greedy", "Persistence greedy"), ("persistence_greedy_aware", "\\quad spillover-aware"),
               ("announced_greedy", "Ranking on announced plans"), ("announced_greedy_aware", "\\quad spillover-aware"),
               ("trajectory_greedy", "Trajectory-informed greedy"), ("trajectory_greedy_aware", "\\quad spillover-aware"),
               ("rh_full", "Rolling horizon, full (additive)")]:
    cs = []
    for b in betas:
        g = E2[(E2.beta == b) & (E2.rule == k)]
        cs.append("---" if len(g) == 0 else f"{g.ratio.mean():.3f} ({g.adjacent.mean():.1f})")
    rows.append(lab + " & " + " & ".join(cs) + " \\\\")
rows.append("\\midrule\nBest found & " + " & ".join(f"{LS.loc[b, 'best']:.0f} ({int(LS.loc[b, 'adjacent_best'])})" for b in betas) + " \\\\")
rows.append("Additive reference schedule & " + " & ".join(f"{LS.loc[b, 'additive_ref']:.0f}" for b in betas) + " \\\\")
N["E2_listings"] = int(E2.seed.nunique())
T["E2"] = tab("@{}lcccc@{}", "Rule & $\\beta = 0$ & $\\beta = 0.1$ & $\\beta = 0.25$ & $\\beta = 0.5$ \\\\", rows)

E3 = pd.read_csv(os.path.join(RR, "results_p5_spatial/E3_choice_set_benchmark.csv")); E3["M"] = E3.M.astype(str)
ms = ["10", "20", "50", "all"]; m3 = E3.groupby("M").mean(numeric_only=True)
rows = [lab + " & " + " & ".join(f3(m3.loc[m, c]) for m in ms) + " \\\\" for lab, c in
        [("Rolling horizon, full / reference", "rh_full_vs_ref"), ("Persistence greedy / benchmark", "persistence_greedy_vs_matched"),
         ("Ranking on announced plans / benchmark", "rh_announced_vs_matched"), ("Trajectory-informed greedy / benchmark", "trajectory_greedy_vs_matched")]]
T["E3"] = tab("@{}lcccc@{}", " & $M = 10$ & $M = 20$ & $M = 50$ & All \\\\", rows)

rows = []
for fld, lab in [("main", "Main field"), ("metro", "Metro field"), ("test", "Test draws 1--10")]:
    e = pd.read_csv(os.path.join(F, f"{fld}_d2_E1.csv"))
    for j, (m, ml) in enumerate([("none", "none"), ("cap1", "per-year cap"), ("balanced", "balanced quotas")]):
        x = e[e["mode"] == m].pivot_table(index=["field", "seed"], columns="rule", values="ratio")
        d = x.rh_announced - x.announced_greedy; n = len(x)
        rng = "$0$ to $0$" if np.allclose(d, 0) else f"{sg(d.min(), 4)} to {sg(d.max(), 4)}"
        rows.append((f"{lab} ({n} draws)" if j == 0 else "") + f" & {ml} & {f3((x.trajectory_greedy - x.persistence_greedy).mean())} & "
                    f"{f3((x.rh_full - x.trajectory_greedy).mean())} & {sg(d.mean(), 4)} & {rng} & {int((d > 1e-12).sum())} of {n} \\\\")
        N[f"E1fields|{fld}|{m}"] = dict(info=float((x.trajectory_greedy - x.persistence_greedy).mean()), coord=float((x.rh_full - x.trajectory_greedy).mean()),
                                        replan=float(d.mean()), replan_min=float(d.min()), replan_max=float(d.max()), pos=int((d > 1e-12).sum()), n=n)
T["E1fields"] = tab("@{}llccccc@{}", "Field & Limit & Information & Coordination & Re-plan $-$ rank & Range & Positive \\\\", rows)

rows = []
for fld, lab in [("main", "Main"), ("metro", "Metro"), ("test", "Test draws")]:
    l = pd.read_csv(os.path.join(F, f"{fld}_d2_LS.csv")); cs = []
    for b in (0.1, 0.25, 0.5):
        g = l[l.beta == b].spatial_coordination * 100
        cs.append(f"{g.mean():.1f}" if len(g) == 1 else f"{g.mean():.1f} ({g.min():.1f}--{g.max():.1f})")
    g5 = l[l.beta == 0.5]; spread = float(((g5.restart_max - g5.restart_min) / g5.best).max() * 100)
    rows.append(f"{lab}, $\\Delta = 2$ & " + " & ".join(cs) + f" & {spread:.1f} \\\\")
    N[f"E2fields|{fld}"] = dict(spread=spread)
T["E2fields"] = tab("@{}lcccc@{}", " & $\\beta = 0.1$ & $\\beta = 0.25$ & $\\beta = 0.5$ & Restart spread \\\\", rows)

# ---- planning records
X = os.path.join(RR, "results_p5_spatial/external")
OB = pd.read_csv(os.path.join(X, "observed_shares.csv")).set_index("category"); MC = pd.read_csv(os.path.join(X, "model_composition_mean.csv"))
TY = ["type:industrial (P1)", "type:old residential (P2)", "type:commercial (P3)", "type:agricultural (P5)"]
def mrow(lab, r):
    g, gu = r["old:Gongming (old)"], r["old:Guangming (old)"]
    return lab + " & " + " & ".join(f2(r[c]) for c in TY) + f" & {f2(g / (g + gu))} & {f2(gu / (g + gu))} \\\\"
obs = lambda c: f"{int(OB.loc[c, 'count'])} ({OB.loc[c, 'share']:.2f})"
rows = ["Announced plans ($n = 34$) & " + " & ".join([obs("industrial (P1)"), obs("old residential (P2)"), obs("commercial (P3)"), "0 (0.00)",
                                                       obs("Gongming (old)"), obs("Guangming (old)")]) + " \\\\",
        "\\quad exact 95\\% interval & " + " & ".join(f"{OB.loc[c, 'lo']:.2f}--{OB.loc[c, 'hi']:.2f}" for c in ["industrial (P1)", "old residential (P2)", "commercial (P3)"]) + " & 0.00--0.10 &  &  \\\\"]
pick = lambda rule, w: MC[(MC.rule == rule) & (MC.window == w)].iloc[0]
for lab, rule, w in [("Candidate inventory (717)", "candidate inventory", "-"), ("Reference schedule (75)", "reference schedule", "whole horizon"),
                     ("Rolling horizon, full (75)", "rolling horizon, full", "whole horizon"), ("Ranking on announced plans (75)", "ranking on announced plans", "whole horizon"),
                     ("Persistence greedy (75)", "persistence greedy", "whole horizon"), ("Rolling horizon, full, first 9 years", "rolling horizon, full", "first 9 years")]:
    r = pick(rule, w); rows.append(mrow(lab, r)); g, gu = r["old:Gongming (old)"], r["old:Guangming (old)"]
    N[f"external|{rule}|{w}"] = dict(P5=float(r["type:agricultural (P5)"]), P1=float(r["type:industrial (P1)"]), gong=float(g / (g + gu)), guang=float(gu / (g + gu)))
T["external"] = tab("@{}lcccccc@{}", " & P1 & P2 & P3 & P5 & Gongming & Guangming \\\\\n & & & & & (former) & (former) \\\\", rows)
NP = pd.read_csv(os.path.join(X, "no_P5_rules.csv")); assert np.allclose(NP.announced, NP.rh_announced)
T["noP5"] = tab("@{}lccccc@{}", " & Persistence & Ranking on & Rolling horizon, & Trajectory- & Rolling \\\\\n & greedy & announced plans & announced & informed greedy & horizon, full \\\\",
                ["Ratio & " + " & ".join(f3(NP[c].mean()) for c in ["persistence", "announced", "rh_announced", "trajectory", "rh_full"]) + " \\\\"])
N["noP5"] = dict(info=float((NP.trajectory - NP.persistence).mean()), coord=float((NP.rh_full - NP.trajectory).mean()),
                 share=float((NP.announced - NP.persistence).mean() / (NP.trajectory - NP.persistence).mean()))

# ---- construction duration and delineation (unit by unit fields)
def design_row(g):
    i = g.trajectory - g.persistence; c = g.rh_full - g.trajectory; assert np.allclose(g.announced, g.rh_announced)
    sh = (g.announced.mean() - g.persistence.mean()) / (g.trajectory.mean() - g.persistence.mean())
    return [f3(g[k].mean()) for k in ["persistence", "announced", "trajectory", "rh_full"]] + \
           [f"{i.mean():.3f} ({i.min():.3f}--{i.max():.3f})", f"{c.mean():.3f} ({c.min():.3f}--{c.max():.3f})", f2(sh)], dict(info=float(i.mean()), coord=float(c.mean()), share=float(sh))
BY = pd.read_csv(os.path.join(RR, "results_p5_spatial/build_years.csv")); rows = []
for b, g in BY.groupby("build_years"):
    cs, d = design_row(g); rows.append(f"{b} & {int(g.T_eval.iloc[0])} & " + " & ".join(cs) + " \\\\"); N[f"buildyears|{b}"] = d
T["buildyears"] = tab("@{}lcccccccc@{}", "$b$ & $T_{\\mathrm{eval}}$ & Persistence & Ranking on & Trajectory- & Rolling & Value of & Value of & Share \\\\\n"
                      " & & greedy & announced & informed & horizon, full & information & coordination & recovered \\\\", rows)
UD = pd.read_csv(os.path.join(RR, "results_p5_spatial/unit_delineation.csv")); rows = []
for t, g in UD.groupby("target"):
    cs, d = design_row(g); rows.append(f"{t}{' (paper)' if t == 12 else ''} & {int(g.n_units.iloc[0])} & {g.rho.iloc[0]:.2f} & " + " & ".join(cs) + " \\\\"); N[f"delineation|{t}"] = d
T["delineation"] = tab("@{}lccccccccc@{}", "Target & Units & $\\rho$ & Persistence & Ranking on & Trajectory- & Rolling & Value of & Value of & Share \\\\\n"
                       "cells & & & greedy & announced & informed & horizon, full & information & coordination & recovered \\\\", rows)
DS = pd.read_csv(os.path.join(RR, "results_p8_delineation/summary.csv")); DF = pd.read_csv(os.path.join(RR, "results_p8_delineation/per_field.csv")); rows = []
for _, r in DS.iterrows():
    g = DF[DF.target == r.target]
    rows.append(f"{int(r.target)}{' (paper)' if r.target == 12 else ''} & {f3(g.persistence.mean())} & {r.info_mean:.3f} ({r.info_min:.3f}--{r.info_max:.3f}) & "
                f"{r.coord_mean:.3f} ({r.coord_min:.3f}--{r.coord_max:.3f}) & {int(r.coord_gt_info)} of {int(r.fields)} & {sg(r.diff_mean)} ({sg(r.diff_lo)} to {sg(r.diff_hi)}) \\\\")
    N[f"delinfields|{int(r.target)}"] = dict(diff=float(r.diff_mean), lo=float(r.diff_lo), hi=float(r.diff_hi), gt=int(r.coord_gt_info))
T["delinfields"] = tab("@{}lccccc@{}", "Target & Persistence & Value of & Value of & Coordination & Coordination minus \\\\\n"
                       "cells & greedy & information & coordination & exceeds information & information \\\\", rows)

# ---- announcement errors
AE = pd.read_csv(os.path.join(RR, "results_p8_annerr/summary.csv")); rows = []
lab = {"none": "No error", "sym": "Symmetric, $\\pm e$ years", "delay": "Delays only, $0$ to $e$ years"}
for kind in ("none", "sym", "delay"):
    for j, (_, r) in enumerate(AE[AE.kind == kind].sort_values("e").iterrows()):
        rows.append(f"{lab[kind] if j == 0 else ''} & {'--' if kind == 'none' else int(r.e)} & {f3(r.rank_mean)} & {r.share_mean:.2f} ({r.share_lo:.2f}--{r.share_hi:.2f}) & {r.share_min:.2f} & {r.main_share:.2f} \\\\")
        N[f"annerr|{kind}|{int(r.e)}"] = dict(share=float(r.share_mean), main=float(r.main_share), lo=float(r.share_lo), hi=float(r.share_hi))
T["annerr"] = tab("@{}llcccc@{}", "Error & $e$ & Ratio & Share recovered & Minimum & Main field \\\\", rows)

# ---- delineation with a common future
CS = pd.read_csv(os.path.join(RR, "results_p8_delineation/cell_summary.csv")); CP = pd.read_csv(os.path.join(RR, "results_p8_delineation/cell_paired.csv")); rows = []
for mi, (mode, ml) in enumerate([("rep", "Representative cell"), ("mean", "Mean over cells")]):
    for j, t in enumerate((8, 12, 18)):
        r = CS[(CS["mode"] == mode) & (CS.target == t)].iloc[0]
        if t == 12:
            pd_ = "--"
        else:
            q = CP[(CP["mode"] == mode) & (CP.contrast == f"{t} - 12") & (CP.quantity == "cmi")].iloc[0]
            pd_ = f"{sg(q['mean'])} ({sg(q.lo)} to {sg(q.hi)})"
        rows.append(("\\midrule\n" if mi == 1 and j == 0 else "") + f"{ml if j == 0 else ''} & {t} & {f3(r.persistence)} & {f3(r['info'])} & {f3(r.coord)} & "
                    f"{int(r.coord_gt_info)} of {int(r.fields)} & {sg(r.cmi)} ({sg(r.cmi_lo)} to {sg(r.cmi_hi)}) & {pd_} \\\\")
        N[f"delincell|{mode}|{t}"] = dict(info=float(r["info"]), coord=float(r.coord), gt=int(r.coord_gt_info), cmi=float(r.cmi), lo=float(r.cmi_lo), hi=float(r.cmi_hi))
for _, q in CP.iterrows():
    N[f"delincell_paired|{q['mode']}|{q.contrast}|{q.quantity}"] = dict(mean=float(q["mean"]), lo=float(q.lo), hi=float(q.hi))
T["delincell"] = tab("@{}llcccccc@{}", "Assignment & Target & Persistence & Value of & Value of & Coordination & Coordination minus & Paired difference \\\\\n"
                     " & cells & greedy & information & coordination & exceeds information & information (95\\% interval) & from 12 cells \\\\", rows)

# ---- weights of the five indicators
rows = []
for prof, pl in [("growth", "Growth"), ("people_env", "People and environment")]:
    d = pd.read_csv(os.path.join(RR, f"results_p10_planB/rules_{prof}.csv")); assert d.prop1_identical.all()
    d["grp"] = np.where(d.eval_field.str.startswith("test"), "test", d.eval_field)
    for j, (g, gl) in enumerate([("main", "main field"), ("test", "test draws"), ("metro", "metro field")]):
        x = d[d.grp == g].pivot_table(index=["eval_field", "listing"], columns="rule", values="ratio")
        i, c = (x.trajectory - x.persistence).mean(), (x.rh_full - x.trajectory).mean()
        rows.append(f"{pl if j == 0 else ''} & {gl} & " + " & ".join(f3(x[k].mean()) for k in ["persistence", "rank_announced", "trajectory", "rh_full"]) + f" & {f3(i)} & {f3(c)} \\\\")
        N[f"weights|{prof}|{g}"] = dict(info=float(i), coord=float(c))
    if prof == "growth":
        rows[-1] += "\n\\midrule"
T["weights"] = tab("@{}llcccccc@{}", "Profile & Field & Persistence & Ranking on & Trajectory- & Rolling & Inform. & Coord. \\\\\n"
                   " & & greedy & announced & informed & horizon, full & & \\\\", rows)

# ---- spatial hold-out
H = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(P, "spatial_holdout", "rows_s*.csv"))])
H["grp"] = np.where(H["eval"].str.startswith("test"), "test", "metro"); rows = []
for g, gl, kind in [("test", "Test draws", "test"), ("metro", "Metro field", "metro")]:
    h = H[H.grp == g]; full = L[(L.kind == kind) & (L.rule == "conservative_0.05")].ratio.mean()
    per = (h.crossfit - h.rank_announced).groupby(h["eval"] if g == "test" else h["listing"]).mean()
    m, lo, hi = tci(per.values); above = int(((h.crossfit - h.rank_announced) > 0).sum())
    rows.append(f"{gl} & {f3(h.rank_announced.mean())} & {f3(full)} & {f3(h.crossfit.mean())} & {sg(m)} ({sg(lo)} to {sg(hi)}) & {above} of {len(h)} \\\\")
    N[f"holdout|{g}"] = dict(rank=float(h.rank_announced.mean()), full=float(full), cross=float(h.crossfit.mean()), gain=float(m), lo=float(lo), hi=float(hi), above=above, n=int(len(h)))
T["holdout"] = tab("@{}lccccc@{}", " & Ranking on & Correction, & Cross-fitted & Gain over ranking & Runs above \\\\\n"
                   " & announced plans & all units & correction & (95\\% $t$-interval) & ranking \\\\", rows)

# ---- rerun check and run times
P11 = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results_p11_learnfix", "formal_V3_both_s*.csv"))])
key = ["seed", "kind", "scen", "listing", "rule"]
mm = L.astype({"scen": str}).merge(P11.astype({"scen": str}), on=key, suffixes=("", "_p11"))
N["rerun"] = dict(n=int(len(mm)), max_abs_diff=float((mm.ratio - mm.ratio_p11).abs().max()))
secs = [int(re.search(r"done in (\d+)s", open(f).read()).group(1)) for f in glob.glob(os.path.join(P, "learn", "log_formal_*_s*.txt"))]
N["job_minutes"] = dict(min=min(secs) / 60, max=max(secs) / 60, n=len(secs))

os.makedirs(os.path.join(P, "tex"), exist_ok=True)
json.dump(T, open(os.path.join(P, "tex", "supp_tables.json"), "w"), indent=1)
json.dump(N, open(os.path.join(P, "numbers_supp.json"), "w"), indent=1, default=float)
print(len(T), "tables;", json.dumps({k: N[k] for k in ["prop1", "rerun", "job_minutes", "prescreen_min_gain", "quota_gamma_min_gain", "noP5", "E1_ref_share"]}, default=float))
