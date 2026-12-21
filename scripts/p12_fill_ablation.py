# -*- coding: utf-8 -*-
"""p12_fill_ablation.py -- four-version ablation of the learned value correction (Plan B) into the supplement.
Input: results_p12_paper/ablation_summary.csv (conservative deployment, tau = 0.05). Inserts the subsection
'Ablation of the two elements' (tab:ablation5) before 'Local metro scenarios'. Usage: python scripts/p12_fill_ablation.py"""
import os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
TEX = os.path.join(ROOT, "paper_ijgis", "IJGIS_supplementary.tex")
A = pd.read_csv(os.path.join(ROOT, "results_p12_paper", "ablation_summary.csv")); A = A[A.rule == "conservative_0.05"].set_index(["version", "field"])
def sg(x):
    return "$0$" if abs(x) < 5e-4 else f"${'+' if x > 0 else '-'}{abs(x):.3f}$"
V = [("V0_current", "One-step target"), ("V1_wait", "Waiting target"), ("V2_metro", "Local scenarios"), ("V3_both", "Both (the paper)")]
FL = [("test", "Test draws"), ("main", "Main field"), ("metro", "Observed metro"), ("metro_local", "Local validation")]
rows = []
for v, lab in V:
    rows.append(lab + " & " + " & ".join(sg(A.loc[(v, f), "gain"]) for f, _ in FL) + " \\\\")
    rows.append(" & " + " & ".join(f"{sg(A.loc[(v, f), 'lo'])} to {sg(A.loc[(v, f), 'hi'])}" for f, _ in FL) + " \\\\[2pt]")
body = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nVersion & " + " & ".join(l for _, l in FL) + " \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}")
g = lambda v, f: A.loc[(v, f), "gain"]
block = f"""\\subsection*{{Ablation of the two elements}}
\\label{{sec:ablation5}}
Table~\\ref{{tab:ablation5}} removes the waiting target, the local metro
scenarios, or both, with all else as in the paper and five training seeds
per version. It was recorded before the run as a description of the two
elements, not as a second selection. The waiting target gives most of the
gain on the scenario fields ({sg(g('V1_wait', 'test'))} on the test draws, against {sg(g('V0_current', 'test'))} for
the one-step target). On the observed metro network only the version with
both elements is above ranking on announced plans ({sg(g('V3_both', 'metro'))}).

\\begin{{table}}[H]
\\centering
\\caption{{Ablation of the learned value correction, conservative deployment
($\\tau = 0.05$), $M = 20$: gain over ranking on announced plans, mean over
draws of the five-seed mean, with its 95\\% $t$-interval. Test draws 1--10
and local validation scenarios: listing draw 7; main and observed metro
field: six listing draws. One-step target: the earlier target, trained on
the scenario fields only; waiting target: Equation~\\eqref{{eq:waittarget}}
on the scenario fields; local scenarios: one-step target with the local
metro scenarios added to training.}}
\\label{{tab:ablation5}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3pt}}
{body}
\\end{{table}}

"""
s = open(TEX, encoding="utf-8").read()
if "\\label{sec:ablation5}" in s:
    a = s.index("\\subsection*{Ablation of the two elements}"); b = s.index("\\subsection*{Local metro scenarios}")
    s = s[:a] + s[b:]
anchor = "\\subsection*{Local metro scenarios}"
assert s.count(anchor) == 1
s = s.replace(anchor, block + anchor)
open(TEX, "w", encoding="utf-8").write(s); print("ok")
