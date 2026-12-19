# Prespecified Protocol: Decision Utility and False-Alarm Persistence Analysis

**Status:** FROZEN PRIOR TO EXECUTION (2026-12-18)  
**Scope:** Matched operating-point comparison (`C`, `E`, `A`, `T`, continuous margin `M`), consecutive false-alarm persistence, and asymmetric decision-cost trade-offs.

---

## 1. Research Questions
1. **RQ-DU1 (Fair Operating-Point & False-Alarm Persistence):** Under identical fixed reference events, eligibility, inputs, and horizon, how do `C` (Components), `E` (Edge-specific risky bridge), `A` (ACLD), `T` (Predictive Tarjan), and continuous margin `M` compare across TP, FP, TN, FN, Recall, Precision, FPR, Specificity, F1, MCC, Balanced Accuracy, Warning Frequency, Distinct Onset Coverage, and **consecutive false-warning run lengths**?
2. **RQ-DU2 (Asymmetric Decision Cost & Crossover Analysis):** Under the linear asymmetric loss `L(lambda) = (FP + lambda * FN) / N_elig` (equivalently `C_FP = 1`, `C_FN = lambda`), across hypothetical cost ratios `lambda in {1, 2, 5, 10, 20, 50, 100, 200, 500}` (and exact analytical crossover calculation), which rule minimizes expected cost, where do exact rule crossovers occur, and how stable are these crossovers across panels (`K`, `V`), observation laws (`Clean`, `IID`, `AR`, `Offset`, `IID loss`, `Burst loss`), independent trajectory extensions, and alternative reference definitions (`REF_FIXED_80M`, `REF_FIXED_100M`)?

---

## 2. Evaluation Datasets (Strict Separation - Never Pooled)
1. **Primary K/V (`96` traj, `24` pairs/panel, `83` onsets, `R = 8`):** Recompute exact `C`, `E`, `A`, `T`, and continuous margin `M` via verified `comparator.c` on the EXACT primary `SeedSequence([210021, z, r])` streams (verifying `100%` match of `C`, `A`, `T` against the archived `1,068` primary CSVs!).
2. **Independent 24-Seed Extension (`96` traj, `24` pairs/panel, `93` onsets, `R = 32`):** Recompute/verify `C`, `E`, `A`, `T`, `M` on `K: 59001..59024`, `V: 69001..69024`, `Namespace 260026` (verifying exact confusion-matrix counts).
3. **Structural Holdout (`V43`, `32` traj, `16` clusters, `25` onsets):** Evaluated from supplied holdout reference table `results/V43_HOLDOUT_REFERENCE_METRICS.csv`.

---

## 3. Strict Methodological Rules
- **Continuous Scores Only for AUC:** PR-AUC (Average Precision) and ROC-AUC are computed **strictly for the continuous minimax spanning-tree margin `M`** (and verified against `V43` values); NEVER compute AUC from single binary operating points (`C`, `E`, `A`, `T`).
- **Hypothetical Cost Disclaimer:** Cost ratios `lambda = C_FN / C_FP` are explicitly documented as **hypothetical parametric stress sweeps**, not measured operational UAV mission costs.
- **False-Alarm Persistence:** Measure contiguous runs of `a_t = 1` on eligible negative transitions (`E_t = 1, Y_t = 0`), reporting total false-alarm episodes, mean/median/P95/max run length (in steps and ms), and percentage of false alarms belonging to runs of length `>= 3` (`>= 150 ms`).
- **No Universal Superiority:** Explicitly report every regime where `C`, `E`, `T`, or a calibrated threshold on `M` outperforms `A` (Pareto trade-off).

## 4. Outputs
- `results/OPERATING_POINT_COMPARISON.csv`
- `results/DECISION_COST_CURVES.csv`
- `results/FALSE_ALARM_RUNLENGTHS.csv`
- `audits/FALSE_ALARM_ANALYSIS.md`
- `audits/DECISION_UTILITY_REPORT.md`
