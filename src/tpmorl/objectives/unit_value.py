# -*- coding: utf-8 -*-
"""unit_value.py -- Plan B test (P10): multi-indicator value of renewing a unit.

Default off. The published model values a unit by its floor area, FL_i = FAR_i x n_i x 1 ha,
whatever the target use. Plan B values it by the utilities of Luo's land-use model
(pSO utility matrix UUM, rows res, emp, gdp, eco, liv), each row divided by its largest
absolute entry, so the best use scores 1 on every indicator.

    floor-area terms, k in {res, emp, gdp, liv}:
        B_k,i = u_k(t_i) * (FAR_i / FAR_REF) * n_i            gross, as FL in the paper
    land-cover term (ecology):
        E_i   = sum_f c_i,f * (u_eco(t_i) - u_eco(f))         change from current to target use
    value at completion, with infrastructure I in [0, 1]:
        V_i(I) = B_i * (1 + A_INFRA * I) + E_i,   B_i = sum_k w_k B_k,i,   E_i = w_eco E_i

So one renewed hectare at the reference plot ratio counts as one hectare of the target use
in Luo's model; the infrastructure premium applies to floor area only, not to land cover.
The environment reads V_i through base_i = B_i + E_i (env.farcap * env.ncell) and the
per-unit premium share s_i = B_i / base_i (OpportunityField.infra_share), which gives
base_i * (1 + A_INFRA * s_i * I) = V_i(I) exactly.

Target use (existing data only; no new GIS layer):
    P1 industrial  -> I1, or R2 within STATION_M of a metro station (Shenzhen rule 2019 No. 4, art. 15)
    P2 residential -> R1/R2, the lowest-cost residential target the code already retains
    P3 commercial  -> C
    P5 farmland    -> I1, the retained target; the loss of farmland and ecology enters E_i
Profiles weight the five indicators (PROFILES). Values are rescaled so that their total
equals the total of FAR x cells (the units of farcap x ncell); this fixes units, not ratios.
"""
import os
import numpy as np, pandas as pd

ROWS = ("res", "emp", "gdp", "eco", "liv")          # UUM row order (reward.py)
FLOOR_ROWS = ("res", "emp", "gdp", "liv")
PROFILES = {"balanced":   dict(res=1.0, emp=1.0, gdp=1.0, eco=1.0, liv=1.0),
            "growth":     dict(res=1.0, emp=2.0, gdp=2.0, eco=1.0, liv=1.0),
            "people_env": dict(res=2.0, emp=1.0, gdp=1.0, eco=2.0, liv=2.0)}
FAR_REF = 6.98       # citywide median plot ratio of approved plans (P5 value in FAR_CAP)
STATION_M = 500.0
_CACHE = {}


def station_distance(ds, uid_grid, U):
    """Distance (m) from each unit to its nearest metro station, keyed by uid.
    The 12-cell inventory reads metro/unit_station_distance.csv as before. Another delineation
    (gm_dataset_v1_units8/18, whose metro/ folder links to the 12-cell one) gets the same rule
    computed from its own cells: minimum over the unit's 100 m cell centres of the distance to a
    station (this rule reproduces the 12-cell table to within 5e-10 m)."""
    t = pd.read_csv(os.path.join(ds, "metro", "unit_station_distance.csv")).set_index("uid")
    g = np.asarray(uid_grid).reshape(-1)
    n_ds = np.array([int((g == u).sum()) for u in U["uid"].values])
    if set(U["uid"].values) <= set(t.index) and np.array_equal(t.loc[U["uid"].values, "ncell"].to_numpy(int), n_ds):
        return t["d_nearest"]
    xy = np.load(os.path.join(ds, "grid_100m", "cell_centre_xy.npy")).reshape(-1, 2)
    st = pd.read_csv(os.path.join(ds, "metro", "stations.csv"))[["x", "y"]].to_numpy(float)
    out = {}
    for u in U["uid"].values:
        c = xy[g == u]
        out[u] = float(np.sqrt(((c[:, None, :] - st[None]) ** 2).sum(2)).min())
    return pd.Series(out)


def unit_table(ds, profile, station_m=STATION_M):
    """One row per candidate unit, in candidate_units.csv order."""
    key = (os.path.abspath(ds), profile, float(station_m))
    if key in _CACHE:
        return _CACHE[key].copy()
    from tpmorl.objectives.run_reward_demo import load, ALLOWED
    from tpmorl.objectives.reward import FAR_CAP, CLASSES, CELL_AREA
    LU0, cls, road, water, inside, uid, U, UUM, CM, CCM = load(ds)
    w = PROFILES[profile]
    Un = np.asarray(UUM, float) / np.abs(np.asarray(UUM, float)).max(1, keepdims=True)
    ix = {r: k for k, r in enumerate(ROWS)}
    d = station_distance(ds, uid, U)
    rows = []
    for _, r in U.iterrows():
        cells = uid == r["uid"]
        c = np.array([int((LU0[..., k][cells] > 0).sum()) for k in range(12)])
        ch = int(r["ch_code"]); n = int(cells.sum())
        al = ALLOWED[ch]
        cost = [float((c * np.asarray(CCM, float)[:12, t]).sum()) for t in al]
        t_ret = al[int(np.argmin(cost))]               # first minimum, as fix_one_target_per_unit
        dist = float(d.get(r["uid"], np.inf))
        t = 1 if (ch == 1 and dist <= station_m) else t_ret
        far = FAR_CAP.get(ch, FAR_CAP[5])
        Bk = {k: Un[ix[k], t] * far / FAR_REF * n for k in FLOOR_ROWS}
        E = float((c * (Un[ix["eco"], t] - Un[ix["eco"], :12])).sum())
        B = sum(w[k] * Bk[k] for k in FLOOR_ROWS)
        rows.append(dict(uid=r["uid"], ch=ch, n=n, far=far, d_station=dist, target_retained=CLASSES[t_ret],
                         target=CLASSES[t], FL=far * n * CELL_AREA,
                         **{f"B_{k}": Bk[k] for k in FLOOR_ROWS}, E_eco=E, B=B, E=w["eco"] * E))
    T = pd.DataFrame(rows)
    raw = T.B + T.E
    if raw.sum() <= 0:
        raise ValueError(f"profile {profile}: total value is not positive")
    scale = (T.far * T.n).sum() / raw.sum()           # same units as farcap x ncell
    T["base"] = raw * scale
    T["B_scaled"] = T.B * scale
    T["share"] = np.where(np.abs(raw) > 1e-12, T.B / raw.where(np.abs(raw) > 1e-12, 1.0), 0.0)
    T["profile"] = profile
    _CACHE[key] = T
    return T.copy()
