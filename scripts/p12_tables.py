# -*- coding: utf-8 -*-
"""p12_tables.py -- LaTeX rows of the revised manuscript's results tables, written by code.
Inputs : results_p12_paper/numbers_core.json (p12_numbers.py), indicators.csv and decomposition.csv
         (p12_learned_indicators.py; --ind DIR, default results_p12_paper), results_p11_learnfix/formal_V3_both_s*.csv
Output : results_p12_paper/tex/{tab_main,tab_infolearn,tab_planning}.tex, numbers_tables.json
A cell whose input does not exist yet is written as \\tbc{...}; then p12_fill_tex.py puts the files
between the markers '% P12-AUTO-BEGIN <name>' and '% P12-AUTO-END <name>' of the manuscript."""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
P12 = os.path.join(R, "results_p12_paper"); TEX = os.path.join(P12, "tex"); os.makedirs(TEX, exist_ok=True)
RULE = "conservative_0.05"
ap = argparse.ArgumentParser(); ap.add_argument("--ind", default=P12); a = ap.parse_args()
IND = pd.read_csv(os.path.join(a.ind, "indicators.csv")); DEC = pd.read_csv(os.path.join(a.ind, "decomposition.csv"))
grp = lambda f: "test" if str(f).startswith("test") else str(f)
IND["grp"] = IND.field.map(grp); DEC["grp"] = DEC.field.map(grp)
L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "results_p11_learnfix/formal_V3_both_s*.csv")))])
L["scen"] = L.scen.astype(str)
TBC = lambda k: "\\tbc{" + k + "}"
pm = lambda m, s: f"${m:.3f} \\pm {s:.3f}$"
learned_ind = IND[(IND.rule == "learned") & (IND.version == "V3_both")] if "version" in IND else IND.iloc[0:0]
out = {}

# ---------------- Table main (main field)
mi, md = IND[IND.grp == "main"], DEC[DEC.grp == "main"]
spec = [("random", "Random", "none", "no"),
        ("persistence", "Persistence greedy", "none; current levels persist", "no"),
        ("static_rank", "Static ranking", "none; units ranked once by planning value", "no"),
        ("rank_announced", "Ranking on announced plans", "current levels; infrastructure announced four years ahead", "no"),
        ("learned", "Learned value correction$^{\\dagger}$", "announced plans; correction learned in simulation", "no"),
        ("trajectory", "Trajectory-informed greedy", "true trajectories", "no"),
        ("rh_full", "Rolling horizon, full", "true trajectories", "by re-planning")]
rows, T = [], {}
for key, lab, info, coord in spec:
    if key == "learned":
        r = L[(L.kind == "main") & (L.rule == RULE)].ratio
        d = md[(md.rule == "learned") & (md.version == "V3_both")] if "version" in md else md.iloc[0:0]
    else:
        r = mi[mi.rule == key].ratio; d = md[md.rule == key]
    ls_ = f"{d.loss_selection.mean():.1f}" if len(d) else TBC("Lsel learned")
    lt_ = f"{d.loss_timing.mean():.1f}" if len(d) else TBC("Ltim learned")
    T[key] = dict(ratio=float(r.mean()), sd=float(r.std(ddof=1)), n=int(len(r)),
                  lsel=float(d.loss_selection.mean()) if len(d) else None, ltim=float(d.loss_timing.mean()) if len(d) else None)
    rows.append(f"{lab} & {info} & {coord} & {pm(r.mean(), r.std(ddof=1))} & {ls_} & {lt_} & {len(r)} \\\\")
rows.append("Reference schedule & true trajectories; all 717 units, no listing draws & exact & $1.000$ & 0 & 0 & --- \\\\")
open(os.path.join(TEX, "tab_main.tex"), "w").write("\n".join(rows) + "\n")
out["main_table"] = T; out["reference"] = float(md.reference.iloc[0])

# ---------------- Table infolearn
cols = ["test", "main", "metro"]
U = {}
for k in cols:
    x = L[L.kind == k].copy(); x["u"] = np.where(k == "test", x.scen, x.listing.astype(str))
    U[k] = x.pivot_table(index=["u", "seed"], columns="rule", values="ratio")
lev = {k: {r: float(IND[(IND.grp == k) & (IND.rule == r)].ratio.mean())
           for r in ["persistence", "static_rank", "rank_announced", "trajectory", "rh_full"]} for k in cols}
for k in cols:
    lev[k]["learned"] = float(U[k].groupby(level=0)[RULE].mean().mean())
lines = []
for r, lab, inf in [("persistence", "Persistence greedy", "current conditions"), ("static_rank", "Static ranking", "planning value, once"),
                    ("rank_announced", "Ranking on announced plans", "announced plans"),
                    ("learned", "Learned value correction$^{\\dagger}$", "announced plans + correction"),
                    ("trajectory", "Trajectory-informed greedy", "true trajectories"),
                    ("rh_full", "Rolling horizon, full", "true trajectories + re-planning")]:
    lines.append(f"{lab} & {inf} & " + " & ".join(f"{lev[k][r]:.3f}" for k in cols) + " \\\\")
lines.append("\\midrule")
st = {}
def ci(d):
    return stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
for k in cols:
    u = U[k].groupby(level=0).mean(); d1 = u[RULE] - u["rank_announced"]; d2 = u[RULE] - u["trajectory"]
    (l1, h1), (l2, h2) = ci(d1), ci(d2)
    st[k] = dict(d_rank=float(d1.mean()), lo_rank=float(l1), hi_rank=float(h1), d_traj=float(d2.mean()), lo_traj=float(l2),
                 hi_traj=float(h2), runs=int(len(U[k])), above=int((U[k][RULE] > U[k]["rank_announced"]).sum()),
                 above_traj=int((U[k][RULE] > U[k]["trajectory"]).sum()), n=int(len(d1)),
                 p_t=float(stats.ttest_1samp(d1, 0).pvalue), p_w=float(stats.wilcoxon(d1).pvalue),
                 gap_closed=float((lev[k]["learned"] - lev[k]["rank_announced"]) / (lev[k]["rh_full"] - lev[k]["rank_announced"])))
sg = lambda x: f"$+{x:.3f}$" if x >= 0 else f"$-{abs(x):.3f}$"
rg = lambda lo, hi: f"{lo:.3f}--{hi:.3f}" if lo >= 0 else f"${lo:.3f}$ to ${hi:.3f}$"
lines += ["\\multicolumn{2}{@{}l}{Learned value correction minus ranking on announced plans} & " + " & ".join(sg(st[k]["d_rank"]) for k in cols) + " \\\\",
          "\\multicolumn{2}{@{}l}{\\quad 95\\% $t$-interval ($n = 10$; $n = 6$; $n = 6$)} & " + " & ".join(rg(st[k]["lo_rank"], st[k]["hi_rank"]) for k in cols) + " \\\\",
          "\\multicolumn{2}{@{}l}{Learned value correction minus trajectory-informed greedy} & " + " & ".join(sg(st[k]["d_traj"]) for k in cols) + " \\\\",
          "\\multicolumn{2}{@{}l}{\\quad 95\\% $t$-interval} & " + " & ".join(rg(st[k]["lo_traj"], st[k]["hi_traj"]) for k in cols) + " \\\\",
          "\\multicolumn{2}{@{}l}{Runs above ranking on announced plans} & " + " & ".join(f"{st[k]['above']} of {st[k]['runs']}" for k in cols) + " \\\\"]
open(os.path.join(TEX, "tab_infolearn.tex"), "w").write("\n".join(lines) + "\n")
out["levels"], out["learn_stats"] = lev, st

# ---------------- Table planning (main field): what each approach delivers
def q(rule, col, g="main"):
    x = learned_ind[learned_ind.grp == g] if rule == "learned" else IND[(IND.grp == g) & (IND.rule == rule)]
    if not len(x):
        return None
    if col == "infra":
        return float((x.floor_x_infra / x.floor_all_m2).mean())
    return float(x[col].mean())
rules = ["persistence", "static_rank", "rank_announced", "learned", "reference"]
def cell(v, fmt):
    return TBC("learned") if v is None else fmt(v)
items = [("Planning value, ratio to the reference schedule", "ratio", lambda v: f"{v:.3f}"),
         ("Floor area delivered within the horizon ($10^4$\\,m$^2$)", "floor_all_m2", lambda v: f"{v / 1e4:,.0f}".replace(",", "{,}")),
         ("\\quad of which housing ($10^4$\\,m$^2$)", "floor_res_m2", lambda v: f"{v / 1e4:,.0f}".replace(",", "{,}")),
         ("Mean infrastructure level at completion", "infra", lambda v: f"{v:.3f}"),
         ("Farmland converted (ha)", "farmland_ha", lambda v: f"{v:.0f}"),
         ("Housing indicator", "luo_res", lambda v: f"{v:.0f}"),
         ("Employment indicator", "luo_emp", lambda v: f"{v:.0f}"),
         ("Economic output indicator", "luo_gdp", lambda v: f"{v:.0f}"),
         ("Ecology indicator", "luo_eco", lambda v: f"{v:.0f}".replace("-", "$-$"))]
pl, PL = [], {}
for lab, col, fmt in items:
    vals = [q(r, col) for r in rules]; PL[col] = dict(zip(rules, vals))
    pl.append(lab + " & " + " & ".join(cell(v, fmt) for v in vals) + " \\\\")
open(os.path.join(TEX, "tab_planning.tex"), "w").write("\n".join(pl) + "\n")
out["planning"] = PL
json.dump(out, open(os.path.join(P12, "numbers_tables.json"), "w"), indent=1)
print(open(os.path.join(TEX, "tab_planning.tex")).read())
