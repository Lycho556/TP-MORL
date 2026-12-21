# Figure 5 — where the value of timing comes from.
# (a) ratio to the reference schedule per information level, six listing draws (M = 20);
# (b) selection- and timing-related loss of the same rules (Equation decomp);
# (b) initiation year relative to each unit's best year, listing draw 7 (as in Figure 4).
# Data (balanced valuation): results_p12_paper/indicators.csv, results_p10_planB/diag_ranking_balanced.csv,
#       results_p12_paper/figdata/{schedules_main_ls7.json, ev_table_main.npy}.
# Drawn at the 34 pc text width (5.65 in): font sizes are final printed sizes.
import json
import os as _os
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")) + "/"
R = _ROOT
OUT = R + "paper_ijgis/figures/"
FS, FSS = 7, 6.5
mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "legend.fontsize": FSS, "xtick.labelsize": FSS, "ytick.labelsize": FSS,
    "axes.linewidth": 0.7, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# balanced valuation (Plan B), main field, six listing draws: rules and the learned value correction
# (V3_both, conservative rollout, mean of five training seeds; scripts/p12_learned_indicators.py), and
# best year first with full information (scripts/p10_diag_ranking.py)
_I = pd.read_csv(R + "results_p12_paper/indicators.csv"); _I = _I[_I.field == "main"]
rh = _I[_I.rule.isin(["persistence", "rank_announced", "trajectory", "rh_full"])].pivot_table(
    index="listing", columns="rule", values="ratio")
rh["rl"] = _I[(_I.rule == "learned") & (_I.version == "V3_both")].groupby("listing").ratio.mean()
_D = pd.read_csv(R + "results_p10_planB/diag_ranking_balanced.csv")
rh["bestfirst"] = _D[(_D.eval_field == "main") & (_D.rule == "best_year_first")].set_index("listing").ratio
assert len(rh) == 6 and rh.notna().all().all()

LEV = [  # key, label, what the rule knows, colour
    ("persistence", "Persistence greedy", "current conditions only", "#E69F00"),
    ("rank_announced", "Ranking on announced plans", "infrastructure 4 years ahead", "#F0A875"),
    ("rl", "TP-RL (this study)", "announced plans + learned correction", "#2E7EC1"),
    ("trajectory", "Trajectory-informed greedy", "true trajectories", "#0072B2"),
    ("bestfirst", "Best year first", "true trajectories + waiting", "#7B5EA7"),
    ("rh_full", "Rolling horizon, full", "true trajectories + coordination", "#D55E00"),
]
fig = plt.figure(figsize=(5.65, 5.9))
axa = fig.add_axes([0.335, 0.545, 0.63, 0.40])
axc = fig.add_axes([0.335, 0.065, 0.63, 0.285])
blend = lambda ax: mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
for y, (k, lab, info, c) in enumerate(LEV):
    v = rh[k].values
    axa.plot([v.min(), v.max()], [y, y], color=c, lw=2.4, solid_capstyle="round", zorder=2)
    axa.plot(v.mean(), y, "o", ms=6, color=c, mec="black", mew=0.5, zorder=3)
    axa.text(v.max() + 0.006, y, f"{v.mean():.3f}", ha="left", va="center", fontsize=FSS)
    axa.text(-0.03, y + 0.14, lab, transform=blend(axa), ha="right", va="center", fontsize=FS,
             fontweight=("bold" if k == "rl" else "normal"), color=("#2E7EC1" if k == "rl" else "black"))
    axa.text(-0.03, y - 0.24, info, transform=blend(axa), ha="right", va="center", fontsize=FSS, color="#555555")
yr = len(LEV)
axa.plot(1.0, yr, "D", ms=5, color="black", zorder=3)
axa.text(0.990, yr, "1.000", ha="right", va="center", fontsize=FSS)
axa.text(-0.03, yr + 0.14, "Reference schedule", transform=blend(axa), ha="right", va="center", fontsize=FS)
axa.text(-0.03, yr - 0.24, "exact maximum of the table", transform=blend(axa), ha="right", va="center",
         fontsize=FSS, color="#555555")
m = {k: rh[k].mean() for k, *_ in LEV}
steps = [(0, 1, m["rank_announced"] - m["persistence"], "announced"),
         (1, 3, m["trajectory"] - m["rank_announced"], "full trajectories\n(ranking to trajectory-informed)"),
         (3, 5, m["rh_full"] - m["trajectory"], "coordination")]
xm = 0.708
for y0, y1, d, txt in steps:
    axa.annotate("", xy=(xm, y1 - 0.14), xytext=(xm, y0 + 0.14),
                 arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.2))
    axa.text(xm + 0.005, (y0 + y1) / 2 + (0.5 if y1 - y0 > 1 else 0), f"+{d:.3f} {txt}", ha="left", va="center", fontsize=FS + 0.5, color="#222222", linespacing=1.0,
             fontweight="bold")
_yrl = [k for k, *_ in LEV].index("rl")
axa.text(0.775, _yrl - 0.42, f"+{m['rl'] - m['rank_announced']:.3f} over announced plans",
         ha="left", va="center", fontsize=FSS, color="#2E7EC1", fontweight="bold")
_ybf = [k for k, *_ in LEV].index("bestfirst")
axa.text(0.775, _ybf - 0.42, f"{(m['bestfirst'] - m['trajectory']) / (m['rh_full'] - m['trajectory']):.0%} of coordination by waiting",
         ha="left", va="center", fontsize=FSS, color="#7B5EA7", fontweight="bold")
axa.set_xlim(0.70, 1.02); axa.set_ylim(-0.6, len(LEV) + 0.6)
axa.set_xticks([0.7, 0.8, 0.9, 1.0]); axa.set_yticks([])
axa.spines["left"].set_visible(False)
axa.set_xlabel("Ratio to the reference schedule")
fig.text(0.005, 0.975, "a", fontsize=9, fontweight="bold", va="center")
fig.text(0.04, 0.975, "Value of timing rises with what the rule knows", fontsize=FS, fontweight="bold", va="center")

# (former panel b, loss decomposition, removed: the values are in Table 3)

# (b) initiation year relative to each unit's best year, listing draw 7
FD = R + "results_p12_paper/figdata/"   # scripts/p12_figdata.py; learned: training seed 0
EVT = np.load(FD + "ev_table_main.npy"); bidx = EVT[:, :25].argmax(1)
_S = json.load(open(FD + "schedules_main_ls7.json"))["schedules"]
_MAP = {"persistence": "persistence", "rank_announced": "rank_announced", "rl": "learned", "trajectory": "trajectory",
        "bestfirst": "best_year_first", "rh_full": "rh_full", "optimum": "reference"}
SCH = {k: {int(u): int(t) for u, t in _S[v]["init"].items()} for k, v in _MAP.items()}
ROWS = [(k, lab) for k, lab, *_ in LEV] + [("optimum", "Reference schedule")]
CAT = [("early", lambda e: e < 0, "#A9B8C9"), ("best year", lambda e: e == 0, "#1B365D"),
       ("1\u20132 yr late", lambda e: (e >= 1) & (e <= 2), "#F3C79A"),
       ("3\u20135 yr late", lambda e: (e >= 3) & (e <= 5), "#E58C4A"),
       ("> 5 yr late", lambda e: e > 5, "#C8735C")]
shares = {}
for i, (k, lab) in enumerate(ROWS):
    u = np.array(list(SCH[k].keys())); t = np.array(list(SCH[k].values()))
    e = t - bidx[u]; assert len(e) == 75
    y = len(ROWS) - 1 - i; left = 0.0
    shares[k] = [float(f(e).mean()) for _, f, _ in CAT]
    for (name, f, col), sh in zip(CAT, shares[k]):
        axc.barh(y, sh * 100, left=left, color=col, height=0.62, ec="white", lw=0.6)
        if sh >= 0.035:
            axc.text(left + sh * 50, y, f"{sh * 100:.0f}", ha="center", va="center", fontsize=(FSS if sh >= 0.08 else FSS - 1.2),
                     color=("white" if col in ("#1B365D", "#C8735C", "#E58C4A") else "#1A1A1A"))
        left += sh * 100
    axc.text(-0.03, y, lab, transform=blend(axc), ha="right", va="center", fontsize=FS,
             fontweight=("bold" if k == "rl" else "normal"), color=("#2E7EC1" if k == "rl" else "black"))
axc.set_xlim(0, 100); axc.set_ylim(-0.6, len(ROWS) - 0.4)
axc.set_yticks([]); axc.spines["left"].set_visible(False)
axc.set_xticks([0, 25, 50, 75, 100]); axc.set_xlabel("Share of the 75 selected units (%)")
for j, (name, _, col) in enumerate(CAT):
    xx = 0.0 + j * 0.205
    axc.add_patch(mpl.patches.Rectangle((xx, 1.06), 0.022, 0.07, transform=axc.transAxes, fc=col, ec="none",
                                        clip_on=False))
    axc.text(xx + 0.03, 1.095, name, transform=axc.transAxes, fontsize=FSS, va="center", ha="left")
fig.text(0.005, 0.41, "b", fontsize=9, fontweight="bold", va="center")
fig.text(0.04, 0.41, "Initiation year relative to each unit's best year (listing draw 7)", fontsize=FS,
         fontweight="bold", va="center")
json.dump({k: dict(zip([c[0] for c in CAT], v)) for k, v in shares.items()},
          open(FD + "fig5_start_offsets_ls7.json", "w"), indent=1)
fig.savefig(OUT + "fig5_ladder.pdf")
fig.savefig(OUT + "fig5_ladder.png", dpi=300)
