# -*- coding: utf-8 -*-
"""p12_robust_numbers.py -- robustness and diagnostic numbers of the revised manuscript under Plan B,
written by code from the P12 server results (results_p12_paper/rules, learn, spatial_holdout) and the
local diagnostics (results_p12_paper/rules_local, indicators.csv, overlap.csv).
Output: results_p12_paper/numbers_robust.json"""
import glob, json, os
import numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
P12 = os.path.join(R, "results_p12_paper"); RR = os.path.join(P12, "rules")
rd = lambda f: pd.read_csv(os.path.join(RR, f))
def tci(d):
    d = np.asarray(d, float); lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), pos=int((d > 0).sum()), n=int(len(d)))
N = {}
RO = rd("results_p1/rolling/rolling_results.csv")
def ic(sel):
    x = RO[sel].pivot_table(index="listing_seed", columns="rule", values="ratio")
    return dict(info=float((x.trajectory - x.persistence).mean()), coord=float((x.rh_full - x.trajectory).mean()),
                info_min=float((x.trajectory - x.persistence).min()), coord_min=float((x.rh_full - x.trajectory).min()),
                persistence=float(x.persistence.mean()), rank=float(x.rh_announced.mean()), trajectory=float(x.trajectory.mean()), rh_full=float(x.rh_full.mean()))
c = (RO.infra_mode == "cluster")
N["prescreen"] = {str(M): ic(c & RO.conformity & (RO.variant == "base") & (RO.M == M)) for M in (10, 20, 50, 0)}
N["noconf"] = ic(c & ~RO.conformity & (RO.variant == "base") & (RO.M == 20))
N["fields"] = {v: ic(c & RO.conformity & (RO.variant == v) & (RO.M == 20)) for v in sorted(RO.variant.unique()) if v != "base"}
N["metro_rules"] = {str(M): ic((RO.infra_mode == "metro") & RO.conformity & (RO.variant == "base") & (RO.M == M)) for M in (10, 20, 50, 0)}
q = rd("results_p4/quota_summary.csv"); g = rd("results_p4/gamma_summary.csv")
N["quota"] = q.to_dict("records"); N["gamma"] = g.to_dict("records")
qr = rd("results_p4/quota_runs.csv"); N["quota_runs_cols"] = list(qr.columns)
npf = rd("results_p5_spatial/external/no_P5_rules.csv")
N["noP5"] = dict(info=float((npf.trajectory - npf.persistence).mean()), coord=float((npf.rh_full - npf.trajectory).mean()),
                 ann_share=float(((npf.announced - npf.persistence) / (npf.trajectory - npf.persistence)).mean()),
                 persistence=float(npf.persistence.mean()), rank=float(npf.announced.mean()))
by = rd("results_p5_spatial/build_years.csv"); bb = {}
for b, x in by.groupby("build_years"):
    bb[str(b)] = dict(persistence=float(x.persistence.mean()), rank=float(x.announced.mean()), trajectory=float(x.trajectory.mean()),
                      rh_full=float(x.rh_full.mean()), info=float((x.trajectory - x.persistence).mean()), coord=float((x.rh_full - x.trajectory).mean()),
                      ann_share=float(((x.announced - x.persistence) / (x.trajectory - x.persistence)).mean()),
                      prop1=float((x.rh_announced - x.announced).abs().max()), coord_minus_info=tci((x.rh_full - x.trajectory) - (x.trajectory - x.persistence)))
N["build_years"] = bb
cs = rd("results_p8_delineation/cell_summary.csv"); cp = rd("results_p8_delineation/cell_paired.csv")
N["delin_cell"] = cs.to_dict("records"); N["delin_paired"] = cp.to_dict("records")
an = rd("results_p8_annerr/summary.csv"); N["annerr"] = an.to_dict("records")
e3 = rd("results_p5_spatial/E3_choice_set_benchmark.csv")
N["E3"] = {str(M): dict(rh_full_vs_ref=float(x.rh_full_vs_ref.mean()), rank_vs_matched=float(x.rh_announced_vs_matched.mean()),
                         traj_vs_matched=float(x.trajectory_greedy_vs_matched.mean())) for M, x in e3.groupby("M")}
ms = rd("results_p4/metro_start_now.csv"); N["metro_start_now"] = ms.to_dict("records")
ts = rd("results_p2/timing_stake_by_distance.csv"); N["timing_stake"] = ts.to_dict("records")
cg = rd("results_p4/correlogram_summary.csv"); N["correlogram"] = cg.to_dict("records")
# weight profiles
W = {}
for prof in ("growth", "people_env"):
    w = rd(f"results_p10_planB/rules_{prof}.csv"); w["grp"] = np.where(w.eval_field.str.startswith("test"), "test", w.eval_field)
    for grp_, x in w.groupby("grp"):
        p = x.pivot_table(index=["eval_field", "listing"], columns="rule", values="ratio")
        W[f"{prof}|{grp_}"] = dict(info=float((p.trajectory - p.persistence).mean()), coord=float((p.rh_full - p.trajectory).mean()),
                                   cmi=tci((p.rh_full - p.trajectory) - (p.trajectory - p.persistence)), prop1=bool(x.prop1_identical.all()),
                                   rank=float(p.rank_announced.mean()), persistence=float(p.persistence.mean()))
N["weights"] = W
# external comparison
mc = rd("results_p5_spatial/external/model_composition_mean.csv"); ob = rd("results_p5_spatial/external/observed_shares.csv")
N["external_model"] = mc.to_dict("records"); N["external_observed"] = ob.to_dict("records")
# equivalence (Proposition 1)
eq = rd("results_p2/equivalence_check.csv"); N["prop1_configs"] = int(len(eq)); N["prop1_units_differ_max"] = int(eq.units_differ.max())
# announcement lead (local diagnostic, test draws 1-10)
al = pd.read_csv(os.path.join(P12, "rules_local", "results_p2_diag", "announce_lead.csv"))
N["announce_lead"] = {f"{L}|{u}": float(al[(al.lead == L) & (~al.pbc_true) & (al.use == u)].ratio.mean()) for L in (4, 8, 12) for u in ("rank", "rolling")}
# learned: ablation, hold-out, schedules
N["ablation"] = pd.read_csv(os.path.join(P12, "ablation_summary.csv")).to_dict("records")
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(P12, "spatial_holdout", "rows_s*.csv")))])
H["grp"] = np.where(H["eval"].str.startswith("test"), "test", "metro")
t = H[H.grp == "test"].groupby("eval")[["crossfit", "rank_announced"]].mean(); m = H[H.grp == "metro"].groupby("listing")[["crossfit", "rank_announced"]].mean()
N["holdout"] = dict(sanity_max=float((H.sanity_full - H.sanity_registered).abs().max()), test=tci(t.crossfit - t.rank_announced),
                    test_crossfit=float(t.crossfit.mean()), metro=tci(m.crossfit - m.rank_announced), metro_crossfit=float(m.crossfit.mean()),
                    test_runs_above=int((H[H.grp == "test"].crossfit > H[H.grp == "test"].rank_announced).sum()), test_runs=int((H.grp == "test").sum()),
                    metro_runs_above=int((H[H.grp == "metro"].crossfit > H[H.grp == "metro"].rank_announced).sum()), metro_runs=int((H.grp == "metro").sum()))
I = pd.read_csv(os.path.join(P12, "indicators.csv")); I["grp"] = np.where(I.field.str.startswith("test"), "test", I.field)
sel = (I.rule != "learned") | (I.version == "V3_both")
N["best_year"] = {f"{g_}|{r}": dict(share=float(x.best_year_share.mean()), hit=float(x.best_year_hit.mean()), late5=float(x.late_gt5.mean()), early=float(x.early.mean()))
                  for (g_, r), x in I[sel].groupby(["grp", "rule"])}
O = pd.read_csv(os.path.join(P12, "overlap.csv"))
o = O[(O.field == "main") & (O.listing == 7) & (O.a == "trajectory") & (O.b == "learned") & (O.b_version == "V3_both") & (O.b_seed == 0)]
N["learned_vs_traj_ls7_s0"] = dict(common=int(o.common.iloc[0]), same_year=int(o.same_year.iloc[0]))
# share of units best initiated now, within vs beyond 1.5 km of a station, for the scenario infrastructure field
U = rd("results_p2/timing_stake_units.csv"); x = U[U.field == "cluster"]
now = (x.best_year == 0).to_numpy(float); near = (x.d_nearest <= 1500).to_numpy()
rng = np.random.default_rng(0); diff = now[near].mean() - now[~near].mean()
perm = np.array([(lambda z: z[:near.sum()].mean() - z[near.sum():].mean())(rng.permutation(now)) for _ in range(9999)])
N["scenario_start_now"] = dict(near=float(now[near].mean()), far=float(now[~near].mean()), diff=float(diff),
                               p=float((np.sum(np.abs(perm) >= abs(diff)) + 1) / (len(perm) + 1)), n_near=int(near.sum()))
json.dump(N, open(os.path.join(P12, "numbers_robust.json"), "w"), indent=1, default=float)
print("ok")
