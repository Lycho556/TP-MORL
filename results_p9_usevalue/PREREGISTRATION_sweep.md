# E1 (rev40b): industrial-weight sweep and effective competition — pre-registration

Written 2026-12-16, before the four new weights were run. Already seen before this file: the five
settings of PREREGISTRATION.md (W0, W1, W2, P1-near-station, P5-residential), their balance of
information and coordination, and their effective number of valuable units (333, 89, 207, 110, 228),
computed while planning this test. New here: industrial weights 0.10, 0.50, 0.75, 1.00, and the
pairing with the annual-capacity sweep of Supplementary Table S8.

## Design
Weights relative to residential floor area: residential 1, commercial 0.740 (office land price),
industrial w_I in {0.044 (W1, run), 0.10, 0.25 (W2, run), 0.50, 0.75, 1.00}. Target uses as in P9
(P1 and P5 industrial, P2 residential, P3 commercial). Rules and fields as in P9 (main field six
listing draws; test draws 1-10, listing draw 7; metro field six listing draws). No learned correction.

Effective competition. b_i = max_t EV_{i,t} (best-year expected value; main field, listing draw 7,
units with b_i > 0); effective number of valuable units N_eff = (sum b_i)^2 / sum b_i^2; effective
competitors per slot c = N_eff / (K T) with T = 25. Balance = coordination - information on the
main field (mean of six listing draws).

Pooled settings (13): the six weights, the two use variants, equal values (W0, K = 3), and the
capacity sweep with equal values, K = 1, 2, 5, 8 (results_p4/quota_summary.csv, main field).

## Questions and decision rules
S1 Switch along w_I: report, for each weight, the Q1 decision of PREREGISTRATION.md (main field and
   test-draw interval) and the smallest w_I at which information exceeds coordination on the main
   field. Descriptive.
S2 Effective competition orders the balance: Spearman rank correlation between c and the balance
   over the 13 settings. SUPPORTED if rho_s <= -0.7; WEAK if -0.7 < rho_s < -0.3; NOT SUPPORTED
   otherwise. Also report whether one threshold c* separates the settings in which information
   exceeds coordination from those in which coordination exceeds information without error.
Reported whatever the outcome.
