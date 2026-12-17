# P9 (rev40): value of delivered floor area by target use — outcome

Criteria: PREREGISTRATION.md (written before any run with the weights on). Files: rules_summary.csv,
learned_summary.csv, learned_by_draw.csv, concentration.csv, channel_table.csv, env_check.csv
(all written by scripts/p9_use_value.py and scripts/p9_summary.py).

Checks
- Switch off (W0): every rule ratio reproduces Tables 3 and 4 to three decimals; reference 6876.246.
- Proposition 1: ranking on announced plans = rolling horizon with announced information, unit by unit,
  in every run of every weight set and variant.
- Environment: W0 learned correction, seed 0, differs from the published seed-0 test run by 0.002 on
  average (max 0.010) and is above ranking on all ten test draws (+0.025).

Q1 information vs coordination (main field info / coord; test: coordination - information, 95% t)
- W0 equal values:              0.131 / 0.066; -0.069 (-0.100 to -0.039)  HOLDS
- W1 land price:                0.041 / 0.134; +0.076 (+0.052 to +0.101)  REVERSED (10 of 10 draws)
- W2 industrial 0.25:           0.046 / 0.138; +0.089 (+0.062 to +0.116)  REVERSED
- W1, P1 near stations -> R:    0.069 / 0.104; +0.045 (+0.017 to +0.072)  REVERSED
- W1, P5 -> R:                  0.128 / 0.076; -0.067 (-0.090 to -0.045)  HOLDS
Concentration (W1): the reference schedule initiates only P2 (56) and P3 (19) units; the 75 most
valuable units hold 0.771 of best-year value (W0 0.333, W2 0.476).

Q3 share recovered by announced plans, main field: W0 0.69, W1 0.47.

Q4 learned correction minus ranking on announced plans (W1, five seeds)
- test draws: -0.010 (-0.033 to +0.013), 22 of 50 runs above  -> NO GAIN
- main field: +0.009 (-0.009 to +0.028); metro field: -0.014 (-0.034 to +0.007)
- room on the test draws (trajectory-informed - ranking): 0.002 (0.030 with equal values)
