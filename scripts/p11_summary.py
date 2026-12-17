# -*- coding: utf-8 -*-
"""p11_summary.py -- P11 selection after the pilot and the final summary, by the rules fixed in
results_p10_planB/PREREGISTRATION.md, Addendum 5 (written before any pilot result existed).

--select DIR : reads DIR/pilot_*.csv; for every version and rollout (learned, conservative_0.05,
               conservative_0.15) the gain over ranking on announced plans is averaged over the
               cluster validation fields (g_c) and over the local metro validation scenarios (g_m);
               score = (g_c + g_m) / 2; the highest score wins; ties go to the earlier version
               (V0, V1, V2, V3) and the plainer rollout (learned, then 0.05, then 0.15).
               Writes DIR/SELECTION.json and DIR/pilot_summary.csv.
--final DIR  : reads DIR/formal_*.csv for the selected version; gain of the selected rollout over
               ranking on announced plans, mean over seeds per draw, 95% t-interval over draws, for
               test fields (C3), main, metro and the local validation scenarios. Gate: the
               correction is used on the real metro field only if the local-validation interval
               lies above 0. Writes DIR/formal_summary.csv and DIR/SUMMARY.md."""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import stats

VERSIONS = ["V0_current", "V1_wait", "V2_metro", "V3_both"]
ROLLOUTS = ["learned", "conservative_0.05", "conservative_0.15"]


def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def gains(D, rule):
    W = D.pivot_table(index=["kind", "scen", "listing"], columns="rule", values="ratio", aggfunc="mean")
    return (W[rule] - W["rank_announced"]).rename("gain").reset_index()


def select(d):
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "pilot_*.csv")))])
    rows = []
    for v in [x for x in VERSIONS if x in set(D.version)]:
        Dv = D[D.version == v]
        for r in ROLLOUTS:
            g = gains(Dv, r); gc = g[g.kind == "cluster"].gain; gm = g[g.kind == "metro_local"].gain
            rows.append(dict(version=v, kappa=float(Dv.kappa.iloc[0]), metro_mix=int(Dv.metro_mix.iloc[0]), rule=r,
                             g_cluster=gc.mean(), g_metro_local=gm.mean(), score=(gc.mean() + gm.mean()) / 2,
                             n_cluster=len(gc), n_metro_local=len(gm)))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(d, "pilot_summary.csv"), index=False)
    best = S.loc[S.score.idxmax()].to_dict()       # idxmax keeps the first maximum: the tie rule
    sel = dict(version=best["version"], kappa=best["kappa"], metro_mix=int(best["metro_mix"]), rule=best["rule"],
               score=best["score"], g_cluster=best["g_cluster"], g_metro_local=best["g_metro_local"])
    json.dump(sel, open(os.path.join(d, "SELECTION.json"), "w"), indent=1)
    print(S.round(4).to_string()); print("SELECTED:", sel)
    return sel


def final(d):
    sel = json.load(open(os.path.join(d, "SELECTION.json")))
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, f"formal_{sel['version']}_s*.csv")))])
    W = D.pivot_table(index=["kind", "scen", "listing"], columns="rule", values="ratio", aggfunc="mean").reset_index()
    out = []
    for kind in ["test", "main", "metro", "metro_local"]:
        w = W[W.kind == kind]
        if w.empty:
            continue
        m, lo, hi = tci(w[sel["rule"]] - w.rank_announced)
        rec = dict(kind=kind, n_draws=len(w), seeds=int(D.seed.nunique()), rank_announced=w.rank_announced.mean(),
                   selected=w[sel["rule"]].mean(), gain=m, gain_lo=lo, gain_hi=hi)
        if "trajectory" in w:
            rec["info_room"] = (w.trajectory - w.rank_announced).mean()
        out.append(rec)
    F = pd.DataFrame(out); F.to_csv(os.path.join(d, "formal_summary.csv"), index=False)
    f = F.set_index("kind")
    gate = bool("metro_local" in f.index and f.loc["metro_local", "gain_lo"] > 0)
    c3 = "GAIN" if f.loc["test", "gain_lo"] > 0 else "NO GAIN"
    metro_used = f.loc["metro", "gain"] if gate else 0.0
    L = ["# P11 learned-correction fixes: registered test\n",
         f"Selected in the pilot by the rule of Addendum 5: {sel['version']} (kappa {sel['kappa']:g}, local metro "
         f"scenarios in training: {'yes' if sel['metro_mix'] else 'no'}), rollout {sel['rule']}.\n",
         "| field | draws | announced ranking | selected | gain (95% CI) | info room |", "|---|---|---|---|---|---|"]
    for k, r in f.iterrows():
        L.append(f"| {k} | {int(r.n_draws)} | {r.rank_announced:.3f} | {r.selected:.3f} | {r.gain:+.3f} ({r.gain_lo:+.3f} to "
                 f"{r.gain_hi:+.3f}) | {r.get('info_room', float('nan')):.3f} |")
    L += [f"\nC3 (test fields): {c3}.",
          f"Local validation gate for the real metro field: {'OPEN (correction used)' if gate else 'CLOSED (announced ranking used)'}; "
          f"gain on the real metro field as deployed: {metro_used:+.3f}.\n"]
    open(os.path.join(d, "SUMMARY.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--select"); ap.add_argument("--final")
    a = ap.parse_args()
    if a.select:
        select(a.select)
    if a.final:
        final(a.final)
