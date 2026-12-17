# P9 (rev40): value of delivered floor area by target use — pre-registration

Written 2026-12-16, before any run with the switch on. The switch (`env_gym.USE_VALUE`,
`env_gym.USE_TARGET`) was tested only for its mechanics (off: reference 6876.246 and EV table
bit-identical; on: EV = weight x EV exactly). No rule or learned result under the weights was
looked at before this file was written.

## Why
The published model values a unit by FAR ceiling x area, whatever it becomes. In reality a square
metre of housing, office or factory floor is worth very different amounts. This test asks whether the
conclusions hold when delivered floor area is valued by its target use.

## Target use of each unit (unchanged from the published runs)
The code keeps one admissible target per unit, the lowest-conversion-cost option of its channel
(`RenewalEnv.fix_one_target_per_unit`). In the inventory this is redevelopment in kind:
P1 -> industrial I1 (217 units), P2 -> residential R1/R2 (122), P3 -> commercial C (83),
P5 -> industrial I1 (295). The use of a unit is therefore R, C or I by channel.

## Weights (value per m2 of floor area, residential = 1)
Source: Shenzhen 2018 standard land price (标定地价), citywide average floor-area land price,
valuation date 2018-04-01, published by the Shenzhen Planning and Natural Resources Bureau
(reported by 读特/Shenzhen Special Zone Daily, 2019-10-21): residential 25,757; commercial
(ground floor) 30,527; office 19,059; industrial (non-transferable) 1,132 yuan/m2.
No district-level values for Guangming were found.
- W0 equal weights (published model; control)
- W1 land price (main test): R 1.000, C 0.740 (office price; the ground-floor commercial price
  applies to one floor only), I 0.044
- W2 intermediate (my pick, scenario): R 1.000, C 0.740, I 0.25 — industrial land is priced low by
  policy, and its fiscal and employment returns are not in the land price.

Variants, W1 only, rule-based rules only:
- V1 `p1station`: P1 units within 500 m of a metro station take residential use (2019 rule No. 4,
  art. 15 allows old industrial areas near stations to be rebuilt as affordable housing).
- V2 `p5res`: P5 units take residential use.

## Design (as the published tests)
Fields: main field, listing draws 7, 0, 1, 2, 3, 4; test field draws 1-10, listing draw 7;
observed metro field, listing draws 7, 0, 1, 2, 3, 4. M = 20, K = 3, T = 25, gamma = 0.95,
announcement lead 4 years. Every ratio is to the reference schedule computed under the same weights.
Rules: persistence greedy, ranking on announced plans, rolling horizon with announced information,
trajectory-informed greedy, rolling horizon with full information.
Learned value correction (W1 only): the frozen method of p3_formal_test.py (draws 101-120, two
episodes per behaviour rule, one-step target, history 1, lead 4), trained under W1, seeds 0-4.

## Questions and decision rules (W1)
Q1 Information vs coordination. Information = trajectory-informed greedy - persistence greedy;
   coordination = rolling horizon full - trajectory-informed greedy.
   HOLDS if information > coordination on the main field (mean of six listing draws) AND the 95%
   t-interval of (coordination - information) over the ten test draws lies below 0;
   REVERSED if that interval lies above 0 and coordination > information on the main field;
   otherwise NOT RESOLVED.
Q2 Proposition 1. Ranking on announced plans and the rolling horizon with announced information give
   the same initiation year for every unit in every run. Expected to hold (a unit-specific constant
   weight keeps the forecast separable). Any exception is reported.
Q3 Share of the value of information recovered by announced plans,
   (ranking - persistence) / (trajectory - persistence), main field and test mean. Descriptive;
   compared with the published 0.69 (main field).
Q4 Learned correction minus ranking on announced plans, per test draw averaged over seeds;
   SUPPORTED if the 95% t-interval over the ten draws lies above 0; NO GAIN if it contains 0;
   WORSE if it lies below 0. Main field and metro field reported, not decided.
W2, V1 and V2: Q1-Q3 reported descriptively.

## Checks (not decisions)
- Switch off: rules reproduce the published ratios (Table 3: persistence 0.770, ranking 0.861,
  trajectory 0.901, rolling horizon full 0.968; Table 4 test means 0.871 / 0.900 / 0.963; metro
  0.941 / 0.949 / 0.979) to three decimals.
- This VM runs Python 3.10 with scikit-learn 1.7.2 (the published local runs used 1.9.1); torch is
  replaced by an import-time stand-in, because the paths used never call it. A W0 learned run, seed 0,
  is compared with results_p3_formal/test_s0.csv to show how far the environment alone moves the
  learned result; the W1 comparison is within this environment.
- Everything is reported, whatever the outcome.
