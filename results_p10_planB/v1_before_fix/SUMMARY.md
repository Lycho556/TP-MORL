# P10 Plan B test: results (rules)

Criteria fixed in PREREGISTRATION.md before the runs. Same data as all earlier runs. Numbers written by code from rules_summary.csv and concentration.csv.

## C1 Proposition 1

Identical selections in every run: balanced True, growth True, people_env True.

## C2 Information vs coordination

| profile | main info | main coord | test coord-info (95% CI) | draws coord>info | metro info | metro coord | C2 |
|---|---|---|---|---|---|---|---|
| balanced | 0.058 | 0.123 | +0.040 (+0.007 to +0.072) | 9 of 10 | 0.025 | 0.077 | REVERSED |
| growth | 0.106 | 0.101 | -0.018 (-0.047 to +0.010) | 4 of 10 | 0.030 | 0.071 | NOT RESOLVED |
| people_env | 0.038 | 0.148 | +0.100 (+0.072 to +0.127) | 10 of 10 | 0.030 | 0.101 | REVERSED |

## Rules, main field and test fields (share of reference)

| profile | persistence | rank announced | trajectory | rolling horizon (full) | test persistence | test rank announced | test trajectory | test rolling horizon |
|---|---|---|---|---|---|---|---|---|
| balanced | 0.779 | 0.821 | 0.838 | 0.960 | 0.768 | 0.838 | 0.852 | 0.976 |
| growth | 0.727 | 0.808 | 0.833 | 0.934 | 0.752 | 0.825 | 0.856 | 0.941 |
| people_env | 0.804 | 0.831 | 0.842 | 0.991 | 0.809 | 0.846 | 0.850 | 0.991 |

## Where the value sits (main field)

| profile | reference slots P1/P2/P3/P5 | best-year value share P1/P2/P3/P5 | effective units N_eff | N_eff per slot |
|---|---|---|---|---|
| equal | 22/15/4/34 | 0.34/0.17/0.04/0.45 | 333.3 | 4.44 |
| balanced | 38/21/13/3 | 0.40/0.19/0.16/0.25 | 256.6 | 3.42 |
| growth | 42/5/11/17 | 0.36/0.10/0.12/0.41 | 298.1 | 3.97 |
| people_env | 28/33/14/0 | 0.42/0.33/0.20/0.05 | 166.0 | 2.21 |

With the 13 settings of E1 (capacity and land-price sweeps), Spearman correlation of N_eff per slot with main coord-info over all 16 settings: see competition_balance_all.csv and fig_competition_balance.png.

## C3 Learned correction (balanced)

| field | learned | rank announced | full rolling horizon | learned - rank (95% CI) | C3 |
|---|---|---|---|---|---|
| main | 0.838 | 0.821 | 0.960 | +0.017 (+0.011 to +0.023) | GAIN |
| metro | 0.874 | 0.911 | 0.986 | -0.037 (-0.046 to -0.027) | NO GAIN |
| test | 0.844 | 0.838 | 0.976 | +0.006 (-0.016 to +0.028) | NO GAIN |

Pre-registered verdict (test fields): NO GAIN. Not completely overturned: C2 is REVERSED in two of three profiles and C3 shows no gain.

## Addendum: ranking on announced plans against existing approaches (balanced)

Paired over listing draws (main, metro) or test fields; rel = ratio of means minus 1. infra_at_completion = mean infrastructure level at completion of the delivered floor area.

| field | against | objective (share of reference) | rel | infrastructure at completion | rel | floor area, 10^4 m2 | rel |
|---|---|---|---|---|---|---|---|
| main | random | +0.087 (+0.079 to +0.095) | +11.9% | +0.063 (+0.056 to +0.070) | +16.3% | +199 (+80 to +318) | +3.1% |
| main | static_rank | +0.050 (+0.038 to +0.062) | +6.5% | +0.075 (+0.068 to +0.082) | +20.2% | +213 (+64 to +362) | +3.3% |
| main | persistence | +0.042 (+0.029 to +0.055) | +5.4% | +0.084 (+0.081 to +0.088) | +23.2% | +171 (-2 to +345) | +2.6% |
| test | random | +0.135 (+0.115 to +0.156) | +19.3% | +0.048 (+0.027 to +0.069) | +13.5% | +287 (+183 to +391) | +4.6% |
| test | static_rank | +0.060 (+0.042 to +0.078) | +7.8% | +0.064 (+0.045 to +0.083) | +18.8% | +136 (+48 to +223) | +2.1% |
| test | persistence | +0.070 (+0.058 to +0.083) | +9.2% | +0.087 (+0.070 to +0.105) | +27.4% | +65 (-76 to +205) | +1.0% |
| metro | random | +0.133 (+0.128 to +0.138) | +17.1% | +0.030 (+0.030 to +0.031) | +15.9% | +219 (+150 to +287) | +3.4% |
| metro | static_rank | +0.036 (+0.023 to +0.049) | +4.1% | +0.015 (+0.014 to +0.017) | +7.5% | +233 (+98 to +367) | +3.6% |
| metro | persistence | +0.027 (+0.018 to +0.036) | +3.1% | +0.017 (+0.017 to +0.017) | +8.3% | +120 (+89 to +152) | +1.8% |

Under the balanced objective no practical rule converts farmland (farmland units have negative current value and never enter the listed pool); the reference schedule converts 66 ha on the main field.
