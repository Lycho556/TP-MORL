# -*- coding: utf-8 -*-
"""p12_fill_supp.py -- put the code-written Plan B tables and numbers into paper_ijgis/IJGIS_supplementary.tex.
Inputs: results_p12_paper/tex/supp_tables.json, numbers_supp.json (scripts/p12_supp_tables.py).
Each table body (\\begin{tabular} ... \\end{tabular} after its \\label) is replaced; text edits are exact
string replacements that must match once. Usage: python scripts/p12_fill_supp.py"""
import json, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
P = os.path.join(ROOT, "results_p12_paper"); RR = os.path.join(P, "rules")
TEX = os.path.join(ROOT, "paper_ijgis", "IJGIS_supplementary.tex")
T = json.load(open(os.path.join(P, "tex", "supp_tables.json"))); N = json.load(open(os.path.join(P, "numbers_supp.json")))
f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"; pc = lambda x: f"{100 * x:.0f}"
def sg(x, d=3):
    return "$0$" if abs(x) < 0.5 * 10 ** -d else f"${'+' if x > 0 else '-'}{abs(x):.{d}f}$"
s = open(TEX, encoding="utf-8").read()


def put_table(label, body):
    global s
    i = s.index("\\label{tab:" + label + "}"); a = s.index("\\begin{tabular}", i); b = s.index("\\end{tabular}", a) + len("\\end{tabular}")
    assert s.index("\\end{table}", i) >= b, label
    s = s[:a] + body + s[b:]


def rep(old, new):
    global s
    assert s.count(old) == 1, ("not found once", old[:80], s.count(old)); s = s.replace(old, new)


for lab in ["prescreen", "metro", "fields", "ablation", "quota", "metroshape", "correlogram", "E1", "E2", "E3", "E1fields", "E2fields",
            "external", "noP5", "buildyears", "delineation", "delinfields", "annerr", "delincell"]:
    put_table(lab, T[lab])

# ---- observed metro field
m = N["metro|20"]; ml = N["metro_learned"]
rep(s[s.index("The learned value correction, trained on the scenario fields,\nreaches"):s.index("This variant was run after the first metro\nresult had been seen and is not used in the paper.") + len("This variant was run after the first metro\nresult had been seen and is not used in the paper.")],
    f"""The learned value correction of the paper, trained on the scenario fields
and on twenty local metro scenarios (Section~\\ref{{sec:localmetro}}), reaches
{f3(ml['mean'])} in this field ({ml['n']} runs), {f3(ml['mean'] - m['rh_announced'])} above ranking on announced
plans, which here comes within {f3(m['trajectory'] - m['rh_announced'])} of trajectory-informed greedy.""")
rep("""Learned value
correction: the policy of the paper, trained on twenty scenario draws, five
training seeds $\\times$ six listing draws. Inform. and Coord. as in
Table~\\ref{tab:prescreen}. $^{\\dagger}$~One-step fitted Q iteration on the residual of the announced forecast.}""",
    """Inform. and Coord. as in Table~\\ref{tab:prescreen}. $^{\\dagger}$~The
policy of the paper: one step of fitted Q iteration on the waiting target,
trained on twenty scenario draws and twenty local metro scenarios,
conservative deployment with $\\tau = 0.05$; mean $\\pm$ standard deviation
over five training seeds $\\times$ six listing draws.}""")

# ---- Proposition 1 check
rep("""$F_t(i, t)\\,\\gamma^{\\,y-t}$ is zero, and greedy ranking""",
    f"""$F_t(i, t)\\,\\gamma^{{\\,y-t}}$ is below $10^{{-15}}$, and greedy ranking""")
assert N["prop1"]["units_differ"] == 0 and N["prop1"]["configs"] == 84

# ---- capacity
Q = {int(r["quota"]): r for r in N["quota"]}
q2 = [Q[k] for k in (2, 3, 5, 8)]
rep("""row and every listing draw. The value of information is largest at
$K = 2$ and falls as capacity grows, because with more slots a rule that
assumes current conditions persist also reaches the valuable units.""",
    f"""row and every listing draw. With one initiation a year the value of
information is smallest ({f3(Q[1]['info'])}) and ranking on announced plans recovers only
{pc(Q[1]['ann_share_of_info'])}\\% of it; from two initiations a year on, the value of information lies
between {f3(min(r['info'] for r in q2))} and {f3(max(r['info'] for r in q2))}, and ranking recovers {pc(min(r['ann_share_of_info'] for r in q2))}\\% to {pc(max(r['ann_share_of_info'] for r in q2))}\\% of it.""")
assert N["quota_gamma_min_gain"] > 0 and N["prescreen_min_gain"] > 0

# ---- spatial extensions
rep("""correction rank the listed units and skip a unit whose subdistrict limit
is reached.""", """rank the listed units and skip a unit whose subdistrict limit is reached.""")
rep("""(scipy.optimize.milp, relative gap 0); greedy rules and the learned value
""", """(scipy.optimize.milp, relative gap 0); greedy rules
""")
rep("""The best-found schedule is the best of several local-search runs from the
additive reference schedule (five in the main field, three in the metro
field and with $\\Delta = 1, 3$, two on each test draw), each of 80{,}000
moves""", """The best-found schedule is the best of three local-search runs from the
additive reference schedule in each field and test draw, each of 80{,}000
moves""")
rep(s[s.index("\\emph{Learned value correction.} The five ensembles were refitted"):s.index("as in\nTable~\\ref{tab:main}.", s.index("\\emph{Learned value correction.} The five ensembles")) + len("as in\nTable~\\ref{tab:main}.")],
    """\\emph{Learned value correction.} The correction was not retrained with
subdistrict limits or spillovers, so these tables report the rules only.""")
rep("""mean $\\pm$ standard deviation over six listing draws (learned value correction: five training seeds $\\times$ six listing draws), $M = 20$. The reference schedule under the per-year cap and the balanced quotas is 0.9953 and 0.9937 of the unconstrained one.}""",
    f"""mean $\\pm$ standard deviation over six listing draws, $M = 20$. The reference schedule under the per-year cap and the balanced quotas is {N['E1_ref_share']['cap1']:.4f} and {N['E1_ref_share']['balanced']:.4f} of the unconstrained one.}}""")
rep("""means over six listing draws (learned value correction: 30 runs), $M = 20$; in parentheses, adjacent pairs initiated within two years.""",
    """means over six listing draws, $M = 20$; in parentheses, adjacent pairs initiated within two years.""")
rep("""across fields and spillover windows; test draws""", """across fields ($\\Delta = 2$); test draws""")

# ---- planning records
X = lambda k: N["external|" + k]
rk, rf, inv = X("ranking on announced plans|whole horizon"), X("reference schedule|whole horizon"), X("candidate inventory|-")
nb = N["noP5"]
a = s.index("The split between the former subdistricts is close to the record:"); b = s.index("schedules as ranking on them.", a) + len("schedules as ranking on them.")
rep(s[a:b], f"""The split between the former subdistricts is close to the record: ranking
on announced plans initiates {f2(rk['gong'])} and {f2(rk['guang'])} of its units outside Xinhu in the two
areas, and the reference schedule {f2(rf['gong'])} and {f2(rf['guang'])}, against 0.56 and 0.44 of the
announced plans. Under the balanced valuation, converting agricultural land
to industry removes farmland and ecological value, so few
agricultural-conversion units (P5) are selected: {f2(rk['P5'])} of the selections of
ranking on announced plans and {f2(rf['P5'])} of those of the reference schedule,
against {f2(inv['P5'])} of the candidate inventory. None of the announced plans that
can be classified concerns agricultural land (at most one, a cattle farm,
may). Industrial units come first in the model, as in the record. Without
the P5 channel (422 candidates, $\\rho = 5.63$) the value of information is
{f3(nb['info'])} and that of coordination {f3(nb['coord'])}, ranking on announced plans recovers
{f2(nb['share'])} of the value of information, and re-planning on announced plans gives
the same schedules as ranking on them (Table~\\ref{{tab:noP5}}).""")

# ---- construction duration and delineation
B3, B7 = N["buildyears|3"], N["buildyears|7"]
a = s.index("With three years of construction the share recovered exceeds one:"); b = s.index("Information outweighs coordination in all three settings.", a) + len("Information outweighs coordination in all three settings.")
rep(s[a:b], f"""With three years of construction the share recovered exceeds one
({f2(B3['share'])}): ranking on announced plans is better than trajectory-informed
greedy, which knows the true trajectories but does not wait. With seven
years the announced lead covers a smaller part of the delivery lag and
the share falls to {f2(B7['share'])}. Information and coordination are equal with three
years ({f3(B3['info'])} and {f3(B3['coord'])}); information is the larger with five and seven.""")
D12 = N["delinfields|12"]
rep("""Across the main field and ten scenario draws (Table~\\ref{tab:delinfields}) the mean of
coordination minus information is negative for every delineation.""",
    f"""Across the main field and ten scenario draws (Table~\\ref{{tab:delinfields}}) the mean of
coordination minus information is negative for every delineation, but its 95\\% $t$-interval
excludes zero only at 12 cells ({sg(D12['diff'])}, {sg(D12['lo'])} to {sg(D12['hi'])}).""")

# ---- announcement errors
AE = lambda k, e: N[f"annerr|{k}|{e}"]
a = s.index("With no error, ranking on announced plans recovers"); b = s.index("The likely reason", a)
rep(s[a:b], f"""With no error, ranking on announced plans recovers {f2(AE('none', 0)['share'])} of the value of information on average over the eleven fields ({f2(AE('none', 0)['main'])} on the main field). Symmetric errors of up to one, two, and three years give {f2(AE('sym', 1)['share'])}, {f2(AE('sym', 2)['share'])}, and {f2(AE('sym', 3)['share'])}, above the recorded threshold of 0.50. Delays raise it, to {f2(AE('delay', 1)['share'])} with delays of up to one year and {f2(AE('delay', 3)['share'])} with up to three. """)

# ---- delineation with a common future
pf = pd.read_csv(os.path.join(RR, "results_p8_delineation/per_field.csv")).pivot_table(index="field", columns="target", values="info")
cf = pd.read_csv(os.path.join(RR, "results_p8_delineation/cell_per_field.csv"))
cr = cf[cf["mode"] == "rep"].pivot_table(index="field", columns="target", values="info")
C = lambda m, t: N[f"delincell|{m}|{t}"]; PD = lambda m, c, q: N[f"delincell_paired|{m}|{c}|{q}"]
rep("""information at 12 and at 18 cells correlates at 0.20.""", f"""information at 12 and at 18 cells correlates at {f2(pf[12].corr(pf[18]))}.""")
a = s.index("With\nthe representative cell the value of information at 12 and 18 cells correlates at"); b = s.index("industrial 0.31, 0.34, and 0.33).", a) + len("industrial 0.31, 0.34, and 0.33).")
r18, r8 = PD("rep", "18 - 12", "cmi"), PD("rep", "8 - 12", "cmi")
gts = [C("rep", t)["gt"] for t in (8, 12, 18)] + [C("mean", t)["gt"] for t in (8, 12, 18)]
rep(s[a:b], f"""With
the representative cell the value of information at 12 and 18 cells correlates at
{f2(cr[12].corr(cr[18]))} across fields. Coordination exceeds information in {min(gts)} to {max(gts)} of the eleven
fields, and for no delineation and assignment does the 95\\% $t$-interval of coordination
minus information exclude zero (Table~\\ref{{tab:delincell}}). Paired over the same fields,
coarsening from 12 to 18 cells changes coordination minus information by {sg(r18['mean'])}
({sg(r18['lo'])} to {sg(r18['hi'])}), and refining to 8 cells by {sg(r8['mean'])} ({sg(r8['lo'])} to
{sg(r8['hi'])}). The fields of this check differ from those of the paper, so its 12-cell row
differs from Table~\\ref{{tab:delineation}}.""")
assert all(C(m, t)["lo"] < 0 < C(m, t)["hi"] for m in ("rep", "mean") for t in (8, 12, 18))
rep("""fields in which coordination exceeds information, the mean of coordination minus information, and its paired difference""",
    """fields in which coordination exceeds information, the mean of coordination minus information with its 95\\% $t$-interval, and its paired difference""")

# ---- weights
W = lambda p, f: N[f"weights|{p}|{f}"]
rep("""\\tbc{rules under the growth (employment and output weighted 2) and people-and-environment (housing, ecology, amenity weighted 2) profiles: information, coordination, Proposition 1}""",
    f"""The balanced profile weights the five indicators equally. Two further profiles
double some weights: \\emph{{growth}} weights employment and output twice, and
\\emph{{people and environment}} weights housing, ecology, and amenity twice. The
rules were rerun on the main field, the ten test draws, and the observed metro
field; the learned value correction was not retrained
(Table~\\ref{{tab:weights}}). Under the growth profile information outweighs
coordination in all three ({f3(W('growth', 'main')['info'])} against {f3(W('growth', 'main')['coord'])} on the main field); under the
people-and-environment profile coordination outweighs information in all
three ({f3(W('people_env', 'main')['coord'])} against {f3(W('people_env', 'main')['info'])}). Re-planning on announced plans gives the same
schedules as ranking on them in every run.

\\begin{{table}}[H]
\\centering
\\caption{{Weights of the five indicators: rules under two further profiles,
$M = 20$; ratios to the reference schedule of each profile, means over six
listing draws (main and metro field) or ten test draws. Inform. and Coord.
as in Table~\\ref{{tab:prescreen}}.}}
\\label{{tab:weights}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3pt}}
{T['weights']}
\\end{{table}}""")

# ---- spatial hold-out
H, HM = N["holdout|test"], N["holdout|metro"]
rep("""\\tbc{cross-fitted correction by former subdistrict (P12 spatial hold-out): test draws and observed metro network, criterion of Addendum 6}""",
    f"""The learned value correction sees every candidate unit in training, on
other scenario draws. To test whether its gain depends on having seen the
units, the units were split by the two former subdistricts (Gongming and
Guangming before 2018; Xinhu units follow the former subdistrict of their
centroid). For each training seed, one correction was trained with the
experience of one half only and used to score the units of the other half,
and the two halves were combined into one cross-fitted correction; all
other settings are those of the paper. The criteria were recorded before
the run: strong support if the mean gain over ranking on announced plans
on the test draws is at least 0.068, partial support if it is at least
0.0425. The cross-fitted correction reaches {f3(H['cross'])} on the test draws, against
{f3(H['full'])} for the correction trained on all units, a gain of {f3(H['gain'])} ({f3(H['lo'])} to
{f3(H['hi'])}; {H['above']} of {H['n']} runs above ranking): strong support. On the observed
metro network it gains {f3(HM['gain'])} ({f3(HM['lo'])} to {f3(HM['hi'])}; {HM['above']} of {HM['n']} runs above ranking;
Table~\\ref{{tab:holdout}}).

\\begin{{table}}[H]
\\centering
\\caption{{Spatial hold-out of the learned value correction, listing draw 7
(test draws) and six listing draws (metro field), $M = 20$, five training
seeds. Correction, all units: the policy of the paper. Cross-fitted
correction: each former subdistrict scored by a correction trained on the
other. Gain: mean over draws (test) or listing draws (metro) of the
cross-fitted correction minus ranking on announced plans.}}
\\label{{tab:holdout}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3pt}}
{T['holdout']}
\\end{{table}}""")

# ---- environment, run times, settings
rr = N["rerun"]; jm = N["job_minutes"]
assert rr["max_abs_diff"] < 1e-12
rep("""with the same code and seeds reproduced every ratio \\tbc{check of the P12 rerun}.""",
    f"""with the same code and seeds reproduced every ratio of the selected version
({rr['n']} ratios, largest difference 0).""")
a = s.index("Learned value correction, simulated experience (20 draws)"); b = s.index("Learned value correction, 25-year run", a); b = s.index("\\\\", b) + 2
rep(s[a:b], f"""Learned value correction, simulated experience (40 draws), fitting, and
evaluation on 160 configurations, one training seed & {jm['min']:.0f}--{jm['max']:.0f}\\,min & server \\\\""")
rep("""\\caption{Computation time per step, single-threaded, macOS arm64,
scikit-learn 1.9.1. Ranges are over training seeds.}""",
    """\\caption{Computation time per step, single-threaded. Local: macOS arm64,
scikit-learn 1.9.1; server: Linux x86-64, scikit-learn 1.7.2. Ranges are
over training seeds and versions.}""")
rep("""training draws 101--120, two episodes per behaviour rule and draw (3{,}000 recorded years); extremely randomized trees, 200 trees, minimum leaf size 2; one fitting step on $r - F_t(u, t)$; training seeds 0--4; validation draws 201--210; test draws 1--10 \\\\""",
    """training draws 101--120 and twenty local metro scenarios, two episodes per behaviour rule and draw (6{,}000 recorded years); extremely randomized trees, 200 trees, minimum leaf size 2; one fitting step on the waiting target ($\\kappa = 4$) relative to $F_t(u, t)$; conservative deployment, $\\tau = 0.05$; training seeds 0--4; validation draws 201--210 and ten local metro scenarios; test draws 1--10 \\\\""")

open(TEX, "w", encoding="utf-8").write(s)
print("left tbc:", re.findall(r"\\tbc\{[^}]{0,60}", s))
