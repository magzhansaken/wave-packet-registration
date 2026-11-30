# Evaluation protocol and its amendments

The metric, the unit of analysis, the tests and the coverage threshold were fixed before the experiments
(2 November 2026). Every later change was written down, with its date and reason, before the run it affected.
Code hashes are SHA-256 (first 16 characters).

## Fixed before the experiments

| Item | Decision |
|---|---|
| Main metric | relative L2 error of the predicted signal outside the calibration range, on the analysis window 80 µs – 1 ms |
| Secondary metrics | coverage of nominal 95 % bands (share of signal samples inside the band); mean half-width relative to the RMS of the test signal |
| Unit of analysis | split × frequency × path; the metric is averaged over the test signals of the unit |
| Test | two-sided Wilcoxon signed-rank test over units; Holm correction within each family of claims; α = 0.05 |
| Effect | median of (e_base − e_ours)/e_base; 95 % bootstrap CI over units (10 000 resamples) and over whole splits (2 000) |
| Claim criterion | p_Holm < 0.05 and the unit CI entirely above zero |
| Coverage threshold | ≥ 0.90 in every extrapolation block (split; averaged over frequencies and paths) |
| Seeds | neural models: spread of the model only, never a p-value |
| Tuning | every method: at most 12 configurations, chosen by the median validation error on 12 fixed paths; validation block = outer quarter of the training block; inner part ends 2.5 °C before it |
| Splits (temperature) | train ≤ 30/35/40 °C → test ≥ 35/40/45 °C; train ≥ 40/45/50 °C → test ≤ 35/40/45 °C (5 °C gap) |
| Splits (fatigue) | train on the first half of the cycle levels of a coupon, skip one level, test on the rest |

## Amendments

| No. | Date | What was fixed before the run | Outcome |
|---|---|---|---|
| 1–3 | 2 Nov | use of every second of the 322 intact measurements (main half), the other half kept unopened (reserve half); the wavefield data set dropped (file size) | — |
| 4 | 3 Nov | validation gap 2.5 °C; tuning per split and frequency on 12 fixed paths; zero-mean GP residual for all residual models; window labels by the last direct arrival | — |
| 5 | 3 Nov | neural baselines on a reduced set of units | — |
| 6 | 3 Nov | tracked stretch added as a stronger stretch baseline; the strongest stretch baseline = the better of the two on validation | — |
| 7 | 3 Nov | confirmation pass on the six frequencies not used in development (80, 120, 160, 200, 240, 260 kHz); ablations on 12 paths | — |
| 8 | 3 Nov | leak in the validation step found (pooled slopes and stiffness factor from the whole training block); all fits evaluated on validation now use the inner part only; registration rerun | rerun replaces the earlier rows |
| 9 | 3 Nov | neural baselines: 36 units (2 fixed paths × 6 splits × 40, 100, 180 kHz) | — |
| 10 | 3 Nov | solver-only rule for "registration or stretch", criteria S1/S2 on the reserve half | not met (ρ = 0.13 against 0.42 for the index from training data) |
| 11 | 4 Nov | clean test on dam_D16 before the data were opened: band claim (60–100 kHz) and criteria; frozen code `surrogates/core.py` cd9d0f0887ce7e36, `experiments/e2_run.py` 5c123927f0997477 | band claim confirmed |
| 12 | 4 Nov | hypothesis H15: ray windows beat uniform windows in the band, on the reserve half and dam_D16; `experiments/e8c_confirm.py` 61b8ae44452792ea | confirmed on both sets |
| 13 | 4 Nov | (13.1) AUC of damage detection on dam_D16 after compensation; (13.2) windowed shift-and-stretch baseline; (13.3) nexCP and ACI intervals; (13.4) MF-B-NO at 60 and 80 kHz; frozen `experiments/e13_run.py` 3c4376703e281cfc, `experiments/e13_auc.py` (after the fix of the configuration file list) | windowed stretch, conformal methods and MF-B-NO: claims met in the band on all sets; AUC: not better than the stretch (both at chance). Comparisons reported on the 216 band units per set; the runs outside the band were stopped |
| 14.1 | 29 Nov | after the review reports, when all three sets had already been analysed: two further baselines requested by a reviewer, `experiments/e14_run.py` (SHA-256 prefix recorded in the run log). **lsc**: location-specific correction after Mariani et al. (2020), adapted to prediction (global stretch law, then a polynomial in temperature at every time sample, extrapolated); 8 configurations. **dtwl**: warping delay law (DTW of the edge record onto every training record, optionally after the tracked stretch; per-sample delays smoothed and regressed linearly in temperature); 12 configurations. Same splits, validation block and tuning rule as E2. Units: 66 paths x 6 splits x 60, 80, 100 kHz on the three sets (1188 per set); the nine other frequencies afterwards and reported separately. Test: two-sided Wilcoxon over units, Holm over the three sets for each baseline; effect and intervals as before, with the split-level summaries of `experiments/r1_rows_eval.py`. Criterion for "the registration is more accurate in the band": p_Holm < 0.05 and unit CI above zero on each set. The outcome is reported whatever it is; if a baseline is more accurate than the registration in the band, the abstract and the conclusions say so. No part of the registration is changed. | criterion met on the three sets (registration more accurate than both baselines in the band); see `results/e14_eval.json` |
| 14.2 | 29 Nov | written before the three remaining cycles of the plate (dam_D04, dam_D12, dam_D24; OGW #1, CC0, never downloaded before) were opened. **Rule for the band**: on each new set, the mode-mixing index e_mix (Equation 14; `experiments/e4b_mixing.py`, training blocks only, all 6 splits and 66 paths) is computed for all 12 frequencies; the band B of that set is every frequency whose median index is at least 0.30 (on both halves of the intact plate the band frequencies have 0.415-0.710 and all others at most 0.178). Expected: B = {60, 80, 100} kHz. **Claims on B, each set** (unit = split x frequency x path, 66 paths; Holm over the three sets for each claim; criterion p_Holm < 0.05 and unit bootstrap CI above zero): H14a registration (br_gp) more accurate than the strongest stretch baseline; H14b more accurate than the warping delay law (dtwl, amendment 14.1); H14c more accurate than the windowed shift and stretch (sdws, amendment 13.2; 12 fixed paths). **Coverage** H14d: the growth-law bands of br_gp reach at least 0.90 in every extrapolation block (block = split, averaged over the frequencies of B and the 66 paths). Outside B: no claim; reported on the 12 fixed paths. Frozen code (SHA-256 prefixes): `surrogates/core.py` cd9d0f0887ce7e36, `experiments/e2_run.py` 5c123927f0997477, `experiments/e4b_mixing.py` 401e2f95835cf3a0, `experiments/e13_run.py` 144d673796361e64, `experiments/e14_run.py` 3b6c11547a480517, `bcs/rays.py` f3df4a76d0240630, `bcs/ogw.py` a04d901a4755a65d. Integrity checks before use: counts per frequency, no time stamp or MD5 overlap with any other set, temperature range. Results are reported whatever they are. | band rule chose 60, 80, 100 kHz on all three cycles (and, applied afterwards, on dam_D16); H14a, H14b, H14c and H14d met on all three cycles; see `results/e14b_eval.json` |
| 14.3 | 29 Nov | the warping delay law and the location-specific correction on the nine frequencies outside 60-100 kHz of the main half, the reserve half and dam_D16, on the 12 fixed paths (compute budget); descriptive, no claim. | `results/e14_eval.json` |
| 15 | 30 Nov | after the review; diagnostics and sensitivity analyses requested by the reviewers, all descriptive, no claim, nothing in the registration changed. **E15** (`experiments/e15_diag.py`, training blocks only, all units of the main half, the reserve half and dam_D16): share of tracked lags at the boundary of the search range; residuals of the tracked lags about the fitted law and steps between consecutive lags, in periods; share of training records for which an untracked search over +-1.5 periods gives a lag more than half a period away (cycle slips that the tracking avoids); delay offset between heating and cooling legs per window (lag = b x + c h); the index e_mix against the exact error of the same stretch for the same delay field (cross terms); sum of squared temperature offsets against tau. **E15s** (`experiments/e15_sens.py`, 12 fixed paths, all frequencies, the six sets): the registration with the configuration of the original run and one change at a time: search range 0.25, 0.6 and 1.0 periods; 21 and 81 candidates; window width x0.75 and x1.33; Theil-Sen slopes; the leg of the cycle as a second covariate of the delay law. The base variant must reproduce the original errors. Decision fixed now: whatever the outcome, the method of the paper stays as frozen (a covariate adopted after seeing test results would not be a test of it); a variant that helps is reported as such and left for future work. | see `results/e15_eval.json` |
| 15.1 | 30 Nov | **exploratory, written after the results of E15 and E15s were seen**: E15 showed a heating-minus-cooling delay offset equivalent to 0.16-0.28 C on every single cycle and, on the intact plate, an additional offset between its two cycles that is largest at 40 kHz; on the reserve half the edge record of the upward splits comes from the other cycle than on the main half, and the 40 kHz losses sit there. Two further variants of the delay law are therefore run, labelled exploratory: `icpt` (a free intercept per window, so that the offset of the edge record itself is not imposed on the law) and `icpt_leg` (intercept and the leg term). Same units and rows as E15s. The method of the paper is not changed by the outcome. | see `results/e15_eval.json` |
| 16 | 30 Nov | after the review; written before the run (`experiments/e16_detect.py`), after one task (S4, 60 kHz) had been run as a test of the code. Training on the intact main half as in E13.1; damaged cycles D04, D12, D16 and D24 (positions from Schnur et al., Sensors 2022, Table 1). **Intervals**: pointwise and record-level (all samples of a record inside) coverage of the pointwise band of the paper and of a simultaneous band (95% quantile of max_t |r|/s over the validation records), with and without the growth law; integrated autocorrelation length of r/s. **Detection**: paths whose segment passes within 20 mm of the damage centre ("crossing paths": 3, 6, 4 and 1 paths for D04, D12, D16, D24) and the 12 fixed paths as control; indices whole-record residual, local residual in the windows of the packets scattered by the damage (ray model), and the share of local samples outside the growth-law and the split-conformal bands; models br_gp, bss_best and a measured intact record at the nearest temperature (no extrapolation). Descriptive, recorded thresholds: a model "detects" a damage on a path if the median AUC over splits and frequencies is at least 0.80; the registration "helps detection" if its local AUC exceeds that of bss_best on crossing paths with a Wilcoxon p < 0.05 over units. The outcome is reported in the abstract whatever it is. | see `results/e16_eval.json` |

## Assumptions of the plate model
Transverse shear moduli G12 = G13 = 4.2 GPa and G23 = 3.0 GPa (nominal values of the prepreg class); one stiffness
factor fitted to S0 arrivals at 60 and 100 kHz on the training block; temperature law of the matrix-dominated constants
fitted to A0 delays at 40 kHz between 20 and 40 °C.

## Post-hoc analyses (not part of any recorded test)
* **A2** — registration with an intercept in every delay law (`surrogates/br2.py`, `experiments/e2_run_a2.py`,
  `experiments/a2_compare.py`, `experiments/a2_diag.py`). Motivation: at the same plate temperature, records from the
  heating and the cooling legs of the cycle differ by a small delay offset, which a law through the edge record
  cannot absorb. Reported in the ablation (Table 6 of the article) as `br_gp2` and marked post hoc there.
* **Pilot analysis** — the 40 kHz, pair-1 subset of OGW #1 used before the protocol was fixed; it enters only the
  overlap check of `data_prep/merge_check.py`.

## Frozen files in this release
The SHA-256 prefixes above are those of the files at the time each amendment was fixed. In the released copy, the
module docstrings of `experiments/e8c_confirm.py` and `experiments/e13_run.py` point to this file instead of the
internal protocol file name; no code line differs. The prefixes of the released files are:

| File | Frozen | Released |
|---|---|---|
| `surrogates/core.py` | cd9d0f0887ce7e36 | cd9d0f0887ce7e36 |
| `experiments/e2_run.py` | 5c123927f0997477 | 5c123927f0997477 |
| `experiments/e8c_confirm.py` | 61b8ae44452792ea | 7c3ae89461de4a26 |
| `experiments/e13_run.py` | 3c4376703e281cfc | 144d673796361e64 |
