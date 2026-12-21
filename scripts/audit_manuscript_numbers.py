# -*- coding: utf-8 -*-
"""audit_manuscript_numbers.py -- number audit of the manuscript and supplement under the balanced
valuation (Plan B, P12). The equal-value audit of earlier revisions is audit_manuscript_numbers_equalvalue.py.

(a) Tables written by code must appear verbatim: the P12-AUTO blocks (results_p12_paper/tex/<name>.tex),
    the supplementary tables (results_p12_paper/tex/supp_tables.json), and the ablation table.
(b) Every decimal number in the prose and captions, and every whole percentage, must be traceable to a
    result file: a stored value, 100 times it, one minus it, or the difference of two values stored
    together, at the printed precision. Literature and design constants are listed in CONST.
Pass: no table missing and no untraced number. Usage: python scripts/audit_manuscript_numbers.py"""
import glob, json, os, re, sys, itertools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); P = os.path.join(ROOT, "results_p12_paper")
TEX = {k: open(os.path.join(ROOT, "paper_ijgis", f), encoding="utf-8").read()
       for k, f in [("main", "IJGIS_manuscript_EN.tex"), ("supp", "IJGIS_supplementary.tex")]}
norm = lambda x: " ".join(x.split())
missing = []

# ---- (a) tables
for f in sorted(glob.glob(os.path.join(P, "tex", "*.tex"))):
    name = os.path.basename(f)[:-4]; body = open(f, encoding="utf-8").read()
    hits = [k for k, t in TEX.items() if f"% P12-AUTO-BEGIN {name}" in t]
    for k in hits:
        m = re.search(r"% P12-AUTO-BEGIN " + re.escape(name) + r"\n(.*?)% P12-AUTO-END " + re.escape(name), TEX[k], re.S)
        if norm(m.group(1)) != norm(body):
            missing.append(f"table {name} ({k}) differs from results_p12_paper/tex/{name}.tex")
for lab, body in json.load(open(os.path.join(P, "tex", "supp_tables.json"))).items():
    if norm(body) not in norm(TEX["supp"]):
        missing.append(f"supplementary table {lab}")
n_tab = len(glob.glob(os.path.join(P, "tex", "*.tex"))) + len(json.load(open(os.path.join(P, "tex", "supp_tables.json"))))

# ---- (b) pool of traceable values
groups = []
def walk(x, acc):
    if isinstance(x, dict):
        leaf = [float(v) for v in x.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if leaf:
            acc.append(leaf)
        for v in x.values():
            if isinstance(v, (dict, list)):
                walk(v, acc)
    elif isinstance(x, list):
        leaf = [float(v) for v in x if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if leaf:
            acc.append(leaf)
        for v in x:
            if isinstance(v, (dict, list)):
                walk(v, acc)
for f in glob.glob(os.path.join(P, "*.json")) + glob.glob(os.path.join(P, "figdata", "*.json")) + glob.glob(os.path.join(ROOT, "results_p11_learnfix", "*.json")):
    j = json.load(open(f))
    if isinstance(j, dict) and "schedules" in j:
        j = {k: v["ratio"] for k, v in j["schedules"].items()}
    walk(j, groups)
jgroups = list(groups)
CSV = (glob.glob(os.path.join(P, "*.csv")) + glob.glob(os.path.join(P, "local_rules", "*.csv")) + glob.glob(os.path.join(P, "rules", "results_p4", "*summary*.csv"))
       + glob.glob(os.path.join(P, "rules", "results_p4", "metro_start_now.csv")) + glob.glob(os.path.join(P, "rules", "results_p5_spatial", "external", "*.csv"))
       + glob.glob(os.path.join(P, "rules", "results_p8_*", "*summary*.csv")) + glob.glob(os.path.join(P, "rules", "results_p8_delineation", "cell_paired.csv"))
       + glob.glob(os.path.join(ROOT, "results_p10_planB", "*summary*.csv")) + glob.glob(os.path.join(ROOT, "results_p11_learnfix", "*.csv")))
for f in CSV:
    if os.path.basename(f) in ("indicators.csv", "decomposition.csv", "overlap.csv") or re.search(r"_s\d\.csv$", f):
        continue
    d = pd.read_csv(f).select_dtypes("number")
    for _, r in d.iterrows():
        groups.append([float(v) for v in r.values if np.isfinite(v)])
pool = set()
def add(v):
    for k in (0, 1, 2, 3, 4):
        pool.add((k, round(v, k)))
for g in groups:
    for v in g:
        add(v); add(abs(v)); add(100 * v); add(abs(100 * v)); add(1 - v)
for g in jgroups:
    if len(g) <= 12:
        for a, b in itertools.combinations(g, 2):
            add(abs(a - b)); add(100 * abs(a - b))
# literature, data, and design constants stated in the paper (not results)
CONST = {"6.98", "6.82", "7.45", "8.37", "1.8", "2.4", "0.9", "1.0", "0.95", "0.05", "0.15", "0.5", "0.25", "0.1", "0.90", "0.98", "1.5", "2.5",
         "0.40", "0.75", "0.35", "0.068", "0.0425", "0.50", "6.36", "8.02", "9.56", "5.63", "0.706", "0.750", "0.52", "0.91", "0.294",
         "1.669", "1.647", "0.023", "0.087", "0.042", "0.174", "0.175", "0.156", "0.137", "0.064", "0.168", "0.228", "0.201", "0.147",
         "0.111", "0.063", "0.083", "0.030", "0.022", "0.115", "0.2", "13.4", "7.1", "13.44", "7.11", "28.7", "3.6", "156.1", "0.212", "0.239", "0.277", "0.179",
         "60.8", "30.5", "8.7", "0.36", "39.0"}

def strip_tables(t):
    return re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", t, flags=re.S)
untraced = []
for k, t in TEX.items():
    body = t[t.index("\\begin{document}"):]
    if k == "supp":   # the equal-value sensitivity of the earlier valuation is reported as it was (results of the earlier version)
        a = body.find("\\subsection*{The earlier valuation"); b = body.find("\\subsection*{Weights of the five indicators}")
        c = body.find("\\section{Value of floor area by target use}")
        body = body[:a] + body[b:c] if a > 0 and c > 0 else body
    body = strip_tables(body)
    body = re.sub(r"(?<!\\)%.*", " ", body)
    body = re.sub(r"\\(ref|eqref|label|cite[pt]?|citep|includegraphics|url|href)\{[^}]*\}", " ", body)
    for m in re.finditer(r"(?<![\w.\-])(\d+\.\d+)(?![\w.])", body):
        s = m.group(1); k_ = len(s.split(".")[1])
        if s in CONST or (k_, round(float(s), k_)) in pool:
            continue
        ctx = norm(body[max(0, m.start() - 60):m.end() + 30])
        untraced.append((k, s, ctx))
    for m in re.finditer(r"(?<![\w.])(\d{1,3})\\%", body):
        s = m.group(1)
        if (0, float(s)) in pool:
            continue
        untraced.append((k, s + "%", norm(body[max(0, m.start() - 60):m.end() + 20])))

OLD = {"main": open(os.path.join(ROOT, "paper_ijgis", "_backup_ms_pre_rev41.tex"), encoding="utf-8").read(),
       "supp": open(os.path.join(ROOT, "paper_ijgis", "_backup_supp_pre_rev41.tex"), encoding="utf-8").read()}
carried = []
for k, t in TEX.items():
    old = norm(OLD[k]); body = strip_tables(t[t.index("\\begin{document}"):])
    for m in re.finditer(r"(?<![\w.\-])(\d+\.\d+)(?![\w.])", body):
        if m.group(1) in CONST:
            continue
        ctx = norm(body[max(0, m.start() - 40):m.end() + 40])
        if len(ctx) > 50 and ctx in old:
            carried.append((k, m.group(1), ctx))

print(f"(a) tables checked: {n_tab}; missing or different: {len(missing)}")
for x in missing:
    print("   ", x)
cov = np.mean([(3, round(x, 3)) in pool for x in np.arange(0, 0.2, 0.001)])
print(f"(b) share of 3-decimal values in [0, 0.2) that the pool covers (chance-match rate): {cov:.2f}")
print(f"(b) untraced numbers: {len(untraced)}")
for k, s, c in untraced:
    print(f"    [{k}] {s}: ...{c}...")
print(f"(c) numbers in sentences unchanged from the equal-value version (to confirm they do not depend on the valuation): {len(carried)}")
for k, x, c in carried:
    print(f"    [{k}] {x}: ...{c}...")
ok = not missing and not untraced
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
