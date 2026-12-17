# P10 Plan B test: pre-registration (written before any run with PLAN_B on)

Date: 2026-12-16. Same data as all earlier runs; no new data layer.

## What changes
Value of a unit = multi-indicator value of objectives/unit_value.py (Luo's five utility rows,
each divided by its largest absolute entry; floor-area terms res, emp, gdp, liv scaled by
FAR_i / 6.98 x cells; ecology as the land-cover change from current to target use).
The infrastructure premium (A_INFRA = 1.8) applies to the floor-area terms only.
Target use: P1 -> I1, or R2 within 500 m of a metro station; P2 -> retained R1/R2; P3 -> C;
P5 -> I1 (farmland loss counted in the ecology term).
Profiles: balanced (all weights 1), growth (emp, gdp x2), people_env (res, eco, liv x2).
Everything else (fields, listing draws, capacity, hazard, rules, reference) as in P9.

## Runs
Rules: main field (listing draws 7, 0-4), test fields 1-10, metro field (draws 7, 0-4), each profile.
Learned correction: balanced profile only, frozen FQI protocol of P9 (training fields 101-120,
seeds 0-4), evaluated on the same fields. Models are not saved (disk).

## Criteria (fixed now)
- C1 Proposition 1: ranking on announced plans and the announced rolling horizon select the
  same units in the same years in every run.
- C2 Information vs coordination (rule of P9): HOLDS if main info > coord and the test-field
  95% CI of (coord - info) lies below 0; REVERSED if that CI lies above 0 and main coord > info;
  otherwise NOT RESOLVED. Reported per profile.
- C3 Learned correction (balanced): learned - rank_announced on the 10 test fields, mean over
  5 seeds per field, t 95% CI; GAIN if the CI lies above 0, otherwise NO GAIN.
- "Completely overturned" means: C2 REVERSED in all three profiles and C3 GAIN.
  Any other pattern is reported as partial, with each criterion as found.

## Checks
- With PLAN_B = None the code path is the published one (switch is a no-op by construction).
- With opp.infra_share set to ones, EV equals the default EV exactly.

## Addendum (2026-12-17, before the run): what the method adds over existing approaches
Balanced profile only (the user's choice: one balanced objective, no preference comparison).
Descriptive comparison, no new test. Same fields as the rules (main, test 1-10, metro).
- Existing approaches: random order (no priority, like approval in order of application; 5 seeds),
  static spatial ranking (orders units once by their time-invariant value and initiates them in
  that order, the scheduling analogue of a static allocation such as Luo et al.), and
  persistence greedy (re-ranks yearly on current conditions).
- This paper's practical rule: ranking on announced plans (= rolling horizon with announced
  information, Proposition 1), and the learned correction (ratio only; models not saved).
- Bounds: trajectory-informed greedy, full-information rolling horizon, reference schedule.
- Reported per rule: ratio to the reference (objective), and expected quantities delivered
  within the evaluation period, undiscounted and without the infrastructure premium:
  floor area by target use (residential, commercial, industrial), farmland and green/ecological
  land converted (ha), and Luo's five indicators (res, emp, gdp, liv, eco change).
- Added before the second run (2026-12-17): floor area weighted by the infrastructure level at
  completion (floor_x_infra), so that the mean infrastructure level at completion of the
  delivered floor area can be compared across rules.

## Addendum 2 (2026-12-17, before the re-run): corrections to the Plan B wiring
A check of the learner under Plan B (reward, features, listed pool) found three mismatches:
1. Target-use feature: the 56 P1 units within 500 m of a station kept target I1 in the env's
   pair table while their value was computed for R2. Fixed: the pair table takes the Plan B target.
2. Listed pool: the annual prescreen ranked units by the Plan B value, so farmland (P5) units,
   whose value is negative before infrastructure arrives, could never be listed. Listing stands
   for applications, which follow floor area; it now uses the published floor-area basis
   (env.farcap_listing). The planner's choice among listed units uses the Plan B value.
3. Learner input: no feature carried the floor-area share of value, on which the infrastructure
   premium acts. Added as one column (floor-area value per cell) in the learner's rows.
The equal-value and P9 code paths are unchanged (each correction is active only with PLAN_B set).
Criteria unchanged. Balanced profile only (the user's choice). Results before the fix are kept in
v1_before_fix/.

## Addendum 3 (2026-12-17, before the re-run): listing rule, the user's choice (option A)
Each year the M = 20 listed units are those with the highest listing score. Renewal units
(P1 industrial, P2 village/old residential, P3 commercial) score by floor area x opportunity
index, as in the published model (owners and developers apply). Farmland units (P5), converted
through government-led land consolidation, score by their Plan B value at the current
infrastructure level x opportunity index, and are listed only when that value is positive.
Implemented as env_gym.PLAN_B_LISTING = "split" (the default with PLAN_B set); "floor" and
"value" reproduce v2_list_by_floor_area/ and v1_before_fix/. Balanced profile only.
Criteria C1-C3 and the addendum comparison unchanged.
Correction to Addendum 3, before any run of it: a check on main draw 7 showed that one shared list
compares farmland by value with renewal units by floor area, two different scales; farmland then
filled up to 20 of the 20 places a year once infrastructure arrived, which contradicts option A
(land consolidation does not compete with applications). Implemented instead: the M = 20 renewal
units with the highest floor area x opportunity (applications), plus a separate list of every
farmland unit whose planning value at current infrastructure is positive (and opportunity > 0).
The annual capacity K is shared.
Second correction, before any full run: with no cap, 91-127 farmland units were on the government
list each year against 20 applications, which gives farmland easier access than renewal. The
government list is capped at the same M = 20 (highest planning value at current infrastructure x
opportunity, positive only). No new parameter.

## Addendum 4 (2026-12-17): P11 fixes for the learned correction, pilot then registered test
Plan approved by the user. Two minimal changes, both default off, in scripts only:
1. Waiting target: the one-step FQI regresses y = EV[u,t] - kappa * max(0, max_{t'>t} EV[u,t'] - EV[u,t])
   instead of EV[u,t]; a waiting-aware behaviour rule is added to data collection. kappa in {1, 2, 4}
   is chosen with full information on validation fields 201-210 (never test fields 1-10).
2. Local metro scenarios: the real station layout with random opening years per line (uniform over
   model years 0-20, one year per line) and random announcement leads (2-6 years), read through
   opportunity.METRO_DIR; training mixes the 20 cluster fields 101-120 with 20 such scenarios; the
   real schedule is never used in training. Ten further scenarios serve as local validation: the
   correction is used on the real metro field only if its mean gain over announced ranking on these
   ten is positive with the 95% t-interval above zero; otherwise announced ranking is used there.
   Evaluation may use the existing conservative_rollout, its margin tau chosen on validation.
Pilot: one seed, four versions (current, target only, metro scenarios only, both), on validation
fields 201-210 and the ten local validation scenarios only. The chosen version, kappa, tau and the
gate rule are then registered here before the 5-seed test on test fields 1-10, main and metro (C3).

## Addendum 5 (2026-12-17, before any pilot result): runs move to the server; selection rule
The user asked that long training runs go to the lab server: code is committed to the branch
v20-fqi-dev and started there with `bash 启动实验_P11服务器.sh` (pilot, selection, registered test,
summary, each job pushing its own results). The local pilot was stopped before any result existed
(the first attempt was killed for lack of memory, the second was cancelled after 8 minutes).
Selection rule, fixed now: for each pilot version (V0_current kappa 0; V1_wait kappa 4; V2_metro
kappa 0 with 20 local metro scenarios in training; V3_both kappa 4 with them) and each rollout
(learned; conservative tau = 0.05; conservative tau = 0.15), g_c = mean gain over announced ranking on
validation fields 201-210 and g_m = mean gain on the 10 local metro validation scenarios;
score = (g_c + g_m) / 2; the highest score is selected; ties go to the earlier version and the
plainer rollout. The selected version and rollout are then tested once with seeds 0-4 on test
fields 1-10 (C3), the main field and the observed metro field (listing draws 7, 0-4). Gate: the
correction is used on the observed metro field only if its gain on the 10 local validation
scenarios, mean over seeds per scenario, has a 95% t-interval above 0; otherwise announced ranking.
Kappa = 4 from step 1 (results_p11_learnfix/kappa_validation.csv).
Smoke run (2026-12-17, before the commit): `SMOKE=1 bash 启动实验_P11服务器.sh` on the local VM
(2 training fields, 2 validation fields, 2 local scenarios, test fields 1-2, one listing draw,
seeds 0-1) to test the pipeline. Its numbers carry no information on the registered test and are
not used; its folder results_p11_learnfix_smoke/ is not committed.

## Addendum 6 (2026-12-17, after the P11 registered test, before any P12 run): the manuscript under Plan B
Plan approved by the user (Claude Doc "论文改为方案乙主模型并加入新学习修正的修改方案"). The manuscript's main
specification becomes Plan B (balanced profile, listing option A) with the P11 correction as registered in
Addendum 5 (V3_both, kappa 4, conservative rollout tau = 0.05, gate on the local validation scenarios). The
published equal-value specification is kept as a robustness check with its numbers unchanged. No parameter,
field, seed, listing draw or rule changes; every number of the revised manuscript is written by code.
Runs (启动实验_P12服务器.sh, outputs under results_p12_paper/):
1. Rule-based results under Plan B. The switch TPMORL_PLAN_B=balanced (environment variable read by env_gym;
   unset = published model, which must still reproduce the reference 6876.246) is set for the existing
   scripts, run in a scratch copy of the repository so that no published result folder is overwritten:
   p1_rolling_horizon (all jobs), p2_announced_greedy, p2_equivalence_check, p2_timing_space,
   p3_timing_space_metro, p4_robustness (quota, gamma, metro, spatial), p5_spatial_ext, p5_spatial_fields
   (main, metro, test), p5_build_years, p5_unit_delineation, p8_delineation_fields (8, 12, 18),
   p8_cellfield_delineation (8, 12, 18; rep, mean), p5_external_check, p5_no_p5, p8_announce_error (main,
   1-10), and p10_plan_b --rules for the growth and people_env profiles (weight sensitivity, rules only).
   Their result folders are copied to results_p12_paper/rules/. For the 8- and 18-cell inventories the
   distance of a unit to the nearest station is computed from its cell centres, the rule that gives the
   12-cell table (checked: maximum difference 5e-10 m); the 12-cell table itself is read as before.
   Checks that compare with a published equal-value file are skipped under the switch, nothing else.
2. P11 correction rerun: V3_both, seeds 0-4, the code of Addendum 5 with the schedules saved
   (--save-sched). Check: every ratio equals results_p11_learnfix/formal_V3_both_s*.csv; if not, the
   registered numbers stand and the difference is reported. From the schedules: delivered quantities
   (floor area by use, farmland, Luo indicators, infrastructure at completion), the selection/timing
   decomposition, and overlap with the rule schedules. The difference to trajectory-informed greedy is
   reported with its 95% t-interval over the C3 units of comparison (test draws; listing draws).
3. Ablation (descriptive, not a selection): V0_current, V1_wait and V2_metro with seeds 0-4 and the formal
   evaluation sets. Reported for the registered rollout (conservative, tau = 0.05) and for the plain rollout.
   The selection of Addendum 5 is not revisited whatever the ablation shows.
4. Spatial hold-out of the registered correction (as results_p8_spatial/PREREGISTRATION.md): folds G
   (Guangming, Fenghuang, Xinhu) and M (Gongming, Yutang, Matian); training data of V3_both restricted to
   units outside the fold; each unit scored by the model that never saw its fold, in the conservative
   rollout (tau = 0.05); seeds 0-4; test draws 1-10 (listing draw 7) and the observed metro field (listing
   draws 7, 0-4). Sanity check in each job: the full model in both slots must reproduce the registered
   conservative ratio on test draw 1. Primary metric: test draws, mean over draws of (cross-fitted - ranking
   on announced plans), each draw averaged over seeds, 95% t-interval over draws. Full-model gain +0.085.
   Transfer strongly supported: mean >= +0.068 (0.8 x full gain) and interval above 0; supported:
   mean >= +0.0425 (half) and interval above 0; not supported: interval contains 0 or mean <= 0;
   otherwise partly supported. The metro difference is reported whatever the outcome.
Reporting: every outcome as it comes. The information-versus-coordination verdict is the C2 rule of
Addendum 2 applied to the recomputed numbers.
