# -*- coding: utf-8 -*-
"""p12_fill_tex.py -- put results_p12_paper/tex/<name>.tex between '% P12-AUTO-BEGIN <name>' and
'% P12-AUTO-END <name>' in the manuscript and the supplement (all occurrences)."""
import glob, os, re
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for doc in ("paper_ijgis/IJGIS_manuscript_EN.tex", "paper_ijgis/IJGIS_supplementary.tex"):
    p = os.path.join(R, doc); s = open(p, encoding="utf-8").read(); n = 0
    for f in sorted(glob.glob(os.path.join(R, "results_p12_paper", "tex", "*.tex"))):
        name = os.path.splitext(os.path.basename(f))[0]; body = open(f, encoding="utf-8").read()
        pat = re.compile(r"(% P12-AUTO-BEGIN " + re.escape(name) + r"\n)(.*?)(% P12-AUTO-END " + re.escape(name) + r"\n)", re.S)
        s, k = pat.subn(lambda m: m.group(1) + body + m.group(3), s); n += k
    open(p, "w", encoding="utf-8").write(s); print(doc, n, "blocks filled")
