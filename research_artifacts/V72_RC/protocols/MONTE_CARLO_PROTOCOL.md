# Prospectively Frozen Protocol: Monte Carlo Precision & Spatial-Correlation Audit (Phase 4 / Logical V64)

**Status:** FROZEN PRIOR TO EXECUTION (2026-12-18)  
**Target Issues:** `E01` (P1 — low `R=8` precision), `G01` (P0 — partial spatial correlation boundary), `I01` (P1 — within-seed density decomposition & variance precision), `O01` (P2 — observation-model audit).

---

## 1. Research Questions & Estimands
1. **RQ-MC1 (Replication Precision & Independent Block Stability):** Conditional on the complete set of `96` primary K and V fixed reference trajectories (`24` paired seeds per panel, `13,805` eligible transitions, `83` distinct onsets), how do estimates and conditional Monte Carlo standard errors (MCSEs) of within-seed FPR variance `W`, cross-time covariance `H`, variance contrasts (`Offset - IID`, `AR - IID`), and rate contrasts (`Burst - IID loss` recall, `Offset - IID` FPR) behave across nested budgets `R in {32, 64, 128, 256, 512, 1024}` and across `B = 8` **independent non-overlapping blocks of `128` draws**?
2. **RQ-MC2 (Partial Spatial Correlation Boundary):** Holding every aerial node's single-time marginal position error strictly invariant at `N(0, 4 I_3)` (2 m per axis, ground station exact), how does cross-node spatial correlation `rho_s in {0.00, 0.25, 0.50, 0.75, 0.90, 1.00}` affect pooled Recall, pooled FPR, within-seed SD `sqrt(W)`, and cross-time variance fraction `H / W` under `IID`, `AR(0.9)`, and `Fixed offset` temporal laws?

---

## 2. Experimental Design & Outcome-Blind Selection
- **Trajectories:** ALL `96` primary K/V trajectories (`K: 19001..19024`, `V: 29001..29024`, paired densities `medium` and `dense`) — **zero subset selection**, eliminating any seed-selection bias.
- **Experimental Unit:** `24` independent seed pairs per panel (for population/cluster summaries) and `B = 8` independent observation-draw blocks of `128` realizations conditional on fixed trajectories (for Monte Carlo precision). Repeated decision rows are NEVER treated as independent events.
- **Fresh Seed Namespaces (disjoint from all prior experiments):**
  - RQ-MC1 (Precision): `SeedSequence([640001, seed, rep]).spawn(2)` for `rep = 1..1024`, shared across paired densities within each seed exactly as in the primary design.
  - RQ-MC2 (Partial Spatial Correlation): `SeedSequence([640002, seed, rep]).spawn(3)` for `rep = 1..32` (common aerial-group innovation `g_t`, node-specific innovation `u_{it}`, and initial state, combined via `e_{it} = 2*(sqrt(rho_s)*g_t + sqrt(1-rho_s)*u_{it})`, guaranteeing exact `Var(e_{it,k}) = 4` for every `rho_s in [0, 1]`).
- **Graph Engine Verification:** Compiled C kernel (`graph_kernel.c` / `comparator.c`) MUST pass a `100%` exact equivalence check against Python `core.py` on a deterministic test batch prior to running the full sweep.

---

## 3. Prospective Engineering Precision Targets (Not Universal Standards)
Evaluated at each budget `R in {32, 64, 128, 256, 512, 1024}` using conditional MCSEs and cross-block standard deviation across the `8` independent `128`-draw blocks:
1. **Variance-contrast MCSE target:** `MCSE(Delta W) <= max(0.10 * |Delta W|, 0.10 pp^2)` (relative 10% for nonzero contrasts; absolute `0.10 pp^2` guard near zero).
2. **Recall-contrast MCSE target:** `MCSE(Delta Recall) <= 1.0 percentage point`.
3. **FPR-contrast MCSE target:** `MCSE(Delta FPR) <= 0.10 percentage points`.

**Stopping & Failure Rule:** Fixed maximum budget `R_max = 1024` (RQ-MC1) and `R = 32` (RQ-MC2). **No adaptive continuation** if a target is not met; any unmet target MUST be reported explicitly as `TARGET_NOT_MET` with achieved precision.

---

## 4. Metrics, Strata & Multiplicity
- Report both pooled-density within-seed variance (`W = D + H`) AND **density-stratified** (`medium` vs `dense`) within-seed variance so same-time cross-density covariance is explicitly quantified.
- Report zero-event strata explicitly; never assign `0%` recall where denominator is zero.
- Descriptive unadjusted 95% seed-cluster percentile intervals (where reported) are explicitly labeled exploratory; no formal confirmatory equivalence claim is made from intervals spanning zero.

## 5. Expected Computational Budget
- RQ-MC1: `13,805` eligible transitions x `1,024` draws x `5` laws = `70.68M` 51-vertex graph evaluations (~1–3 min across 10 CPU workers in `-O3` C).
- RQ-MC2: `13,805` eligible transitions x `32` draws x `6` `rho_s` x `3` laws = `7.95M` graph evaluations (~15–30 s across 10 CPU workers).
- Outputs: `results/MONTE_CARLO_PRECISION.csv`, `results/MONTE_CARLO_BLOCK_DIAGNOSTICS.csv`, `results/SPATIAL_CORRELATION_DIAGNOSTICS.csv`, `audits/MONTE_CARLO_REPORT.md`, `audits/COMPUTATIONAL_BUDGET_REPORT.md`, `audits/OBSERVATION_MODEL_AUDIT.md`.
