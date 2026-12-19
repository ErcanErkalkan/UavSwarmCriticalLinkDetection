# Prespecified Protocol: Causal Mitigation (B1) and Observation-Boundary Studies (B2)

**Status:** **PROSPECTIVELY FROZEN BEFORE CODE IMPLEMENTATION AND EXECUTION**  
**Date:** 2026-12-18  
**Addenda Frozen:** 2026-12-19 (`B1c-vel` noisy-velocity sensitivity and `B1-CI` paired seed-cluster bootstrap)  

---

## 1. Scientific Integrity & Anti-Leakage Commitments
1. All mitigation parameters, spatial length scales, informative-missingness slopes, and random seed namespaces are fixed in this document **prior to inspecting corresponding numerical outputs**.
2. **Zero target redefinition:** Every mitigation and boundary audit is evaluated against the **exact unchanged nominal reference eligibility $E_t$ and partition-onset labels $Y_t$** of the 96 primary trajectories (`K: 19001..19024`, `V: 29001..29024`, 13,805 eligible transitions, 83 onsets) and-for out-of-sample generalization of `B1`-the independent 96-trajectory `V26` extension (`K: 59001..59024`, `V: 69001..69024`, 13,677 eligible transitions, 93 onsets).
3. **Strict causality:** No mitigation mechanism accesses future positions, future velocities, future thresholds, or oracle eligibility/labels.
4. **Retention of unfavorable outcomes:** All recall losses, false-positive increases, dispersion shifts, and cases where a mitigation fails (e.g., linear filtering under fixed offsets) will be reported verbatim without post-hoc parameter tuning or pruning.

---

## 2. Study B1 - Constructive Measurement & Decision-Layer Mitigation

Evaluated identically on **both** Primary (`96 traj`, `R = 8`, exact baseline namespace `210021`) and Out-of-Sample Independent Extension (`96 traj`, `R = 32`, exact `V26` namespace `260026`):

### B1a. Causal Alarm On-Delay / Persistence Timer (Decision Layer; Adnan et al., Wang & Chen)
- **Mechanism:** Given raw step-by-step binary warning decisions $u_t \in \{0, 1\}$ ($u \in \{E, A\}$ evaluated at every transition $t = 0, \dots, 199$ using the same causal observations, without oracle eligibility gating inside the timer), define the $k$-step persistence-filtered alarm:
  $$u_t^{(k)} = \prod_{j=0}^{k-1} u_{t-j} \qquad (u_s = 0 \text{ for } s < 0).$$
- **Prospectively frozen parameters:** $k \in \{1\text{ (unfiltered baseline)},\; 2\text{ (100 ms)},\; 3\text{ (150 ms)}\}$.
- **Observation conditions:** `clean`, `iid`, `ar`, `bias`, `iidhold`, `burst`.
- **Estimands & metrics:** Recall, Precision, FPR, F1, MCC, within-seed FPR variance decomposition ($W, D, H, \sqrt{W}$), mean & P95 contiguous false-warning run length (ms), share of FPs in runs $\ge 150$~ms, and normalized expected asymmetric cost $L(\lambda) = (\mathrm{FP} + \lambda\,\mathrm{FN}) / N_{\mathrm{elig}}$ over $\lambda \in \{1, 2, 5, 10, 20, 50, 100, 200, 500\}$.
- **Scientific question:** Does an alarm persistence timer selectively suppress IID false-alarm glitches while exposing its structural limit against persistent AR/fixed-offset false-alarm bursts and sudden onset misses?

### B1b. JCGM 106 AoI-Adaptive Inner Risk Guard Band (Staleness Layer)
- **Mechanism:** Under last-observation caching (`iidhold` and `burst`), the monitor observes each aerial node's exact causal cache age $A_{i,t} \in \{0, 1, 2, \dots\}$ steps ($A_{\mathrm{GS},t} \equiv 0$). For any pair $(i, j)$, let $a_{ij,t} = \max(A_{i,t}, A_{j,t})$. Keeping the outer graph $G^+$ (`d+`) and reference target completely unchanged, tighten the inner risk threshold $G^-$ selectively on stale pairs:
  $$d^-_{\mathrm{AoI}, ij}(t) = \max\!\Bigl(0.50\,d^+_{ij},\; \bigl(0.97 - \kappa_{\mathrm{AoI}}\,a_{ij,t}\bigr)\,d^+_{ij}\Bigr).$$
- **Prospectively frozen parameters:** $\kappa_{\mathrm{AoI}} \in \{0.000\text{ (baseline)},\; 0.015,\; 0.030\}$ per missed 50~ms step.
- **Rules & conditions:** Rules $E$ and $A$ under `iidhold` and `burst` (note when $a_{ij,t} = 0$, $d^-_{\mathrm{AoI}} = 0.97 d^+$ identically; rule $C$ and $T$ depend only on $G^+$ and are invariant).
- **Scientific question:** To what extent does AoI-adaptive inner guard tightening recover burst-loss recall degradation (`-4.81/-5.84 pp` K, `-5.65/-3.83 pp` V), and what FPR / expected cost $L(\lambda)$ trade-off does it incur?

### B1c. Kinematic-Aided Causal $\alpha$-Filter (Input Position Measurement Layer)
- **Mechanism:** Using strictly causal observed positions $\tilde{p}_{i,t}$ and current step velocity $v_{i,t}$ (matching the semi-implicit Euler step Eq.~(S4) $p_{i,t} = p_{i,t-1} + h v_{i,t}$ and already causally observed at time $t$ in the isolated position-error regime), form the zero-lag recursive estimate:
  $$\bar{p}_{i,0} = \tilde{p}_{i,0}, \qquad \bar{p}_{i,t} = (1 - \alpha_{\mathrm{f}})(\bar{p}_{i,t-1} + h v_{i,t}) + \alpha_{\mathrm{f}}\,\tilde{p}_{i,t}\quad (t \ge 1),$$
  and issue forecast $\hat{p}_{i,t+1} = \bar{p}_{i,t} + h v_{i,t}$.
- **Analytical benchmarks frozen before execution:**
  - Under `IID` error, stationary per-axis error variance contracts by $\frac{\alpha_{\mathrm{f}}}{2-\alpha_{\mathrm{f}}}$ (at $\alpha_{\mathrm{f}}=0.50$: $1/3$; at $\alpha_{\mathrm{f}}=0.25$: $1/7$) while introducing filter autocorrelation $1-\alpha_{\mathrm{f}}$.
  - Under `Fixed offset` ($e_{i,t} \equiv e_{i,0}$), induction gives $\bar{p}_{i,t} - p_{i,t} \equiv e_{i,0}$ identically for every $t$ and every $\alpha_{\mathrm{f}} \in (0, 1]$, proving analytically that linear kinematic filtering leaves persistent fixed offsets invariant.
- **Prospectively frozen parameters:** $\alpha_{\mathrm{f}} \in \{1.00\text{ (raw baseline)},\; 0.50,\; 0.25\}$.
- **Observation conditions:** `iid`, `ar`, `bias` (evaluated for rules `C, E, A, T`).

### B1c-vel. Noisy-Velocity Sensitivity Addendum for Kinematic $\alpha$-Filtering (Prospectively Frozen 2026-12-19, `namespace 730001`)
- **Motivation:** Because B1c holds $v_{i,t}$ exact in $\bar{p}_{i,t} = (1-\alpha_{\mathrm{f}})(\bar{p}_{i,t-1} + h v_{i,t}) + \alpha_{\mathrm{f}} \tilde{p}_{i,t}$, its IID gain represents an ideal-velocity upper bound. To test sensitivity when onboard velocity measurements are corrupted (e.g., GNSS Doppler or IMU drift), replace $v_{i,t}$ inside both the $\alpha$-filter propagation and one-step forecast with $\tilde{v}_{i,t} = v_{i,t} + \eta_{i,t}$ (while keeping adaptive range thresholds and reference labels unchanged to isolate kinematic filter propagation):
  - **Velocity noise laws (fresh namespace `730001`, paired across densities within each seed):**
    1. IID velocity noise $\eta_{i,t} \sim \mathcal{N}(0, \sigma_v^2 I_3)$ with $\sigma_v \in \{0.5, 2.0\}$~m/s;
    2. Persistent AR(0.9) velocity error $\eta_{i,t} = 0.9\,\eta_{i,t-1} + \sigma_v\sqrt{1-0.9^2}\,W_{i,t}$ with $\sigma_v \in \{0.5, 2.0\}$~m/s (stationary initialization).
  - **Evaluated on:** All 96 primary trajectories (`R = 8`, reusing exact baseline position streams `210021`) for position conditions `iid` and `ar`, $\alpha_{\mathrm{f}} \in \{1.00, 0.50, 0.25\}$, rules $E$ and $A$.
  - **Analytical check:** Under constant or slow velocity bias $\eta$, recursive propagation $\bar{e}_t = (1-\alpha_{\mathrm{f}})(\bar{e}_{t-1} + h\eta_t) + \alpha_{\mathrm{f}} e_t$ accumulates steady-state position lag $\frac{1-\alpha_{\mathrm{f}}}{\alpha_{\mathrm{f}}} h \eta$ (at $\alpha_{\mathrm{f}}=0.25$, $3 h \eta = 0.15\,\eta$, i.e., 0.30~m per-axis for $\sigma_v = 2$~m/s), quantifying whether realistic velocity noise erodes the ideal-velocity gain.

### B1-CI. Paired Seed-Cluster Bootstrap Uncertainty for Mitigation Contrasts (`seed 730073`)
- **Procedure:** Using `12,000` paired seed-cluster multinomial bootstrap resamples (`seed = 730073`, resampling the `Z = 24` seed identities per panel while holding densities, repetitions, and raw vs. mitigated streams paired), compute unadjusted 95% descriptive percentile CIs for `% change in L(50)` and `Delta Recall (pp)` across all key ACLD ($A$) mitigation settings (`alpha_f=0.25` on IID/AR/Offset, `kappa_AoI=0.015` on Burst, `k=2` on IID/AR/Offset) on **both** Primary (`R=8`) and Out-of-Sample Extension (`V26`, `R=32`).

---

## 3. Study B2 - Observation-Boundary Generalization Audits

Executed on all **96 primary trajectories** (`R = 32` realizations per trajectory, paired across densities within each seed) using **fresh independent seed namespaces**:

### B2a. Distance-Decay Exponential Spatial Correlation (`namespace 720001`, `R = 32`)
- **Model:** At each trajectory step $t \in [0, 199]$, construct the $50 \times 50$ aerial spatial correlation matrix from true Euclidean distances $d_{ij}(t)$:
  $$R_{ij}(t) = \exp\!\bigl(-d_{ij}(t) / L_c\bigr)$$
  (strictly symmetric positive definite in $\mathbb{R}^3$ for all $0 < L_c < \infty$; limits $L_c \to 0 \Rightarrow I_{50}$ and $L_c \to \infty \Rightarrow \mathbf{1}\mathbf{1}^\top$). Let $C(t) = \operatorname{chol}(R(t))$ be its lower-triangular Cholesky factor (ground station exact).
- **Matched single-time joint law across temporal regimes:** Drawing standard normal $Z_{r,t} \in \mathbb{R}^{50\times 3}$, define latent unit-marginal processes $U_{r,t}^{\mathrm{iid}} = Z_{r,t}$, $U_{r,t}^{\mathrm{ar}} = 0.9 U_{r,t-1}^{\mathrm{ar}} + \sqrt{1-0.9^2} Z_{r,t}$ (stationary $U_{r,-1}^{\mathrm{ar}} \sim \mathcal{N}(0, I)$), and $U_{r,t}^{\mathrm{bias}} \equiv U_{r,0}^{\mathrm{bias}}$, then map $e_{r,t} = 2\,C(t)\,U_{r,t}$. At every $t$, all three laws share the **exact single-time joint distribution** $\mathcal{N}(0, 4 R(t) \otimes I_3)$, preserving Eq. (3) conditional expectation invariance!
- **Prospectively frozen correlation length scales:** $L_c \in \{0\text{ (indep.)},\; 25,\; 50,\; 100,\; 200,\; \infty\text{ (common)}\}$~m.
- **Estimands:** ACLD Recall, FPR, within-seed $W, D, H, \sqrt{W}$, $H/W$, and Offset$-$IID $\Delta W$ and $\Delta$FPR across $L_c$.

### B2b. Informative (Boundary-Coupled) Missingness (`namespace 720002`, `R = 32`)
- **Model:** To isolate informative missingness from marginal loss rate on the exact evaluation denominator, define for each aerial node $i$ at step $t$ the true nearest-neighbor distance (including the ground station) $d_{\min, i}(t) = \min_{j \neq i} \|p_{i,t} - p_{j,t}\|$, standardized over the trajectory's eligible steps ($\tilde{s}_{i,t} = (d_{\min,i}(t) - \mu_{d,\mathrm{elig}})/\sigma_{d,\mathrm{elig}}$, clipped to $[-3, 3]$). Define per-node-step marginal drop probability:
  $$p_{i,t}(\beta) = \min\!\bigl(0.90,\;\sigma(\beta_0 + \beta\,\tilde{s}_{i,t})\bigr), \qquad \sigma(x) = \frac{1}{1+e^{-x}},$$
  where $\beta_0$ is solved uniquely by bisection per trajectory so that the mean loss probability over **eligible aerial node-times** equals **$\bar{p}_{\mathrm{elig}} = 0.1000$ identically** for every coupling slope $\beta$ in both panels (preventing Panel~K's post-disconnection tail from draining loss mass away from eligible steps).
- **Prospectively frozen coupling slopes & temporal structures:**
  - $\beta \in \{0.0\text{ (non-informative baseline)},\; 2.0\text{ (moderate boundary coupling)},\; 4.0\text{ (strong boundary coupling)}\}$.
  - Two temporal missingness laws at each $\beta$:
    1. `Informative IID loss`: independent Bernoulli($p_{i,t}(\beta)$) drops;
    2. `Informative Burst loss`: inhomogeneous two-state Markov chain with continuation probability $a = 0.80$ (capped so $p_{i,t} \le 0.90$ and receipt-to-loss probability $q_{01,i,t} = \min(0.99,\; p_{i,t}(1-a)/(1-p_{i,t}))$, matching the stationary marginal $p_{i,t}$ locally).
- **Estimands:** Actual realized mean loss rate $\hat{p}$, loss rate specifically on boundary nodes involved in true onsets vs. non-onset nodes, mean observed cache age (ms), ACLD Recall, FPR, and within-seed FPR SD $\sqrt{W}$.

---

## 4. Planned Outputs & Verification Criteria
- Machine-readable CSV outputs under `results/`:
  - `MITIGATION_DELAY_TIMER.csv` (Primary `R=8` + `V26` `R=32`)
  - `MITIGATION_AOI_GUARD.csv` (Primary `R=8` + `V26` `R=32`)
  - `MITIGATION_ALPHA_FILTER.csv` (Primary `R=8` + `V26` `R=32`)
  - `DISTANCE_DECAY_SPATIAL.csv` (96 primary traj, `R=32`, ns `720001`)
  - `INFORMATIVE_MISSINGNESS.csv` (96 primary traj, `R=32`, ns `720002`)
  - `MITIGATION_ALPHA_NOISY_VEL.csv` (96 primary traj, `R=8`, ns `730001`)
  - `MITIGATION_CLUSTER_BOOTSTRAP.csv` (12,000 paired seed-cluster resamples on Primary `R=8` & `V26` `R=32`, seed `730073`)
- Programmatic vector figure `figures/Figure_6.pdf` (traced in `figures/FIGURE_PROVENANCE.csv`).
- Automated unit/invariance tests verifying:
  - `B1a` ($k=1$ equals exact baseline `OPERATING_POINT_COMPARISON.csv` and `V26_EXTENSION_POOLED_METRICS.csv` 100% verbatim),
  - `B1b` ($\kappa_{\mathrm{AoI}}=0$ equals exact baseline verbatim; rules `C` and `T` invariant to $\kappa_{\mathrm{AoI}}$),
  - `B1c` ($\alpha_{\mathrm{f}}=1$ equals exact baseline verbatim; `Fixed offset` identically invariant across $\alpha_{\mathrm{f}} \in \{1.0, 0.5, 0.25\}$ down to exact integer TP/FP/TN/FN!),
  - `B2a` (exact Cholesky marginal variance = $4.0\text{ m}^2$ across all $L_c$; $L_c=0$ matches independent law; $L_c=\infty$ collapses Panel V dispersion to `0.000`),
  - `B2b` (realized mean loss rate matches $10.0\%$ within sampling noise across all $\beta$; onset-node loss rate exceeds bulk-node loss rate monotonically with $\beta$).
