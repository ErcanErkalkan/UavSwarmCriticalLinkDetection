# Prespecified Protocol: Reference-Model Robustness Analysis

**Status:** FROZEN PRIOR TO EXECUTION (2026-12-18)  
**Scope:** Sensitivity of reference partition labels, eligibility denominators, and warning dispersion across alternative model-based reference definitions.

---

## 1. Research Questions
1. **RQ-REF1 (Realized-Difference Label Flip Verification):** Independently verify the exact denominator, mechanism, and scope of the previously reported `990 / 1,584` Panel V label change when backward-difference acceleration/jerk replace Panel V's zero convention.
2. **RQ-REF2 (Full 96-Trajectory Multi-Reference Robustness):** Across ALL `96` primary K and V trajectories (`19,200` transitions; `19,008` steps with `t >= 2` where two-step backward finite differences exist), how sensitive are reference eligibility `E_t`, partition onset labels `Y_t`, onset timing, and rule performance (`C`, `E`, `A`, `T`) to physically and mathematically distinct model-based reference definitions?

---

## 2. Prospectively Defined Reference Models
Every reference definition is computed **purely from true simulated trajectory states** (`p_t, v_t, a_t, j_t`), strictly independent of any warning rule or observation noise:
1. **`REF_NOMINAL` (Nominal Adaptive Reference):** Adaptive outer threshold `d^+_ij` using Panel K commanded `(a_t, j_t)` and Panel V `(a_t = 0, j_t = 0)` evaluated on true states at `t` and `t+1`.
2. **`REF_REALIZED_DIFF` (Realized Backward-Difference Kinematics):** Same adaptive formula `d^+_ij`, but replacing `(a_t, j_t)` in BOTH panels with realized backward differences after velocity clipping (`a_real,t = (v_t - v_{t-1})/h`, `j_real,t = (a_real,t - a_real,t-1)/h`), evaluated on common support `t in [2..199]` (`198` transitions/trajectory, `9,504` transitions/panel) so initialization artifacts do not confound comparisons. (Also separately check clipped-scale `a, j` vs unclipped `b_ij` clamped to `[5, 200] m`.)
3. **`REF_FIXED_100M` (Static 100 m Geometric Graph):** Constant communication radius `d^+ = 100 m` (zero kinematic-derivative dependence; tests whether warning behavior and variance inflation persist without the heuristic adaptive range formula).
4. **`REF_FIXED_80M` (Static 80 m Geometric Graph):** Constant communication radius `d^+ = 80 m` (closer to effective adaptive K radii, yielding nontrivial onset counts in both panels without kinematic-derivative coupling).
5. **`REF_CONSTVEL_NEXT` (Linear-Extrapolated Reference State):** Adaptive `d^+_ij` using true `p_t + h v_t` and current `(v_t, a_t, j_t)` compared against `REF_NOMINAL` (`p_{t+1}` and next-step `(v_{t+1}, a_{t+1}, j_{t+1})`) to isolate nonlinear next-step motion + next-step threshold drift from observation noise.

**Strict Anti-Circularity Rule:** Warning rules (`C`, `E`, `A`, `T`) use the exact baseline forecast predictor (or fixed-radius forecast when paired with static radius - BOTH fixed-predictor vs matched-radius variants will be reported transparently!) and NEVER redefine the reference ground truth.

---

## 3. Required Metrics (Computed for Every Reference Pair & Rule)
- Eligible transitions `N_elig`, distinct onsets `N_pos`, eligible negatives `N_neg`.
- Pairwise reference agreement vs `REF_NOMINAL`: overall label disagreement rate (on current disconnection state and on onset label `Y_t` over common eligible steps), positive-class agreement, Jaccard similarity, Cohen's `kappa`, and onset-time shift distribution (steps within `+/- 5` of nominal onset).
- Warning evaluation under Clean, `IID (2 m)`, `AR (0.9, 2 m)`, and `Fixed offset (2 m)` (reusing the exact primary `SeedSequence([210021, seed, rep])`, `R = 8`): Recall, Precision, FPR, MCC, within-seed FPR SD `sqrt(W)`, and cross-time share `H / W`.
- **Non-Selection Rule:** Retain ALL unfavorable results; never select a reference model because it favors ACLD.

## 4. Outputs
- `results/REFERENCE_LABEL_COMPARISON.csv`
- `results/REFERENCE_RULE_PERFORMANCE.csv`
- `audits/REFERENCE_ROBUSTNESS_REPORT.md`
- `audits/REFERENCE_MODEL_LIMITATIONS.md`
