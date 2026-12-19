# UAV Swarm Critical Link Detection - Code, Synthetic Data, Results, and Figures

Ercan Erkalkan · Marmara University · 19 December 2026  
[Citation](CITATION.cff) · [Licenses](LICENSE) · [Third-party notices](reproducibility/THIRD_PARTY_LICENSES.md)

This package provides the simulation runners, C graph kernels, prespecified protocols, automated verification tests, synthetic decision records, numerical result tables, and programmatic vector figures for evaluating simulated UAV-swarm network partition warnings under position error, temporal dependence, observation delay, packet erasure, alternative reference definitions, and causal mitigation rules.

Reference labels represent simulated geometric graph transitions rather than measured field radio link failures. No manuscript files, supplementary documents, or third-party raw datasets are distributed in this package.

## Standalone Data Verification (Python Standard Library Only)

Run the following command inside a pristine copy of this directory using Python 3.11+ with LZMA support:

```bash
python verify_data.py
```

This script verifies the SHA-256 digest of every file listed in `SHA256SUMS.txt` and recounts all 72 confusion matrices (`C`, `A`, `T`) across 2,768,002 compressed synthetic decision rows. The primary and extension samples are kept strictly separate. Each sample contains 96 trajectories across 24 seeds and two densities in panels `K` and `V`; repeated realizations of a trajectory share its underlying reference events.

| Sample | Decision records | Clean onsets | Repetitions per error law | Aggregate table |
|---|---:|---:|---:|---|
| Primary | 566,005 | 83 | 8 | `results/OPERATING_POINT_COMPARISON.csv` |
| Extension | 2,201,997 | 93 | 32 | `results/V26_EXTENSION_POOLED_METRICS.csv` |

The four XZ-compressed CSV files in `data/` store step-level decisions for both samples (`panel`, `seed`, `density`, `rep`, `step`, `case`, `y`, `C`, `A`, `T`). Repetition `0` is the clean reference; positive repetitions cover independent Gaussian position error (`iid`), stationary autoregressive error (`ar`), fixed per-node offset (`bias`), independent packet erasure (`iidhold`), and Gilbert-Elliott burst erasure (`burst`). Rule `E` (edge-specific risky bridge) and all mitigation rules are evaluated directly by the simulation scripts.

## Automated Tests, Simulation Regeneration, and Figure Generation

Use a working copy when regenerating outputs, because overwriting CSVs or PDFs changes platform-dependent bytes and invalidates pristine checksums. A C compiler (`gcc` or `cc`) and the scientific Python environment recorded in `reproducibility/ENVIRONMENT_LOCKFILE.txt` are required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/ENVIRONMENT_LOCKFILE.txt
python -m pytest -q tests

# Regenerate numerical result tables
python experiments/run_phase4_mc_precision.py
python experiments/run_phase5_reference_robustness.py
python experiments/run_phase6_decision_utility.py
python experiments/run_v70_audits.py
python experiments/run_v72_mitigation_and_boundaries.py
python experiments/run_b1_noisy_vel_and_bootstrap.py

# Regenerate vector figures (Figure_1.pdf .. Figure_6.pdf)
python scripts/generate_figures.py
```

## Package Structure

- `data/`: Four XZ-compressed synthetic decision archives (`primary_K.csv.xz`, `primary_V.csv.xz`, `extension_K.csv.xz`, `extension_V.csv.xz`) and local reference counts (`extension_reference.csv`).
- `experiments/`: Simulation runners, exact C/Python graph-kernel equivalence wrapper (`engine.py`), and C kernels plus reference Python core (`vendor_trusted/`).
- `results/`: 24 verified CSV result tables (22 regenerable tables including noisy-velocity sensitivity `MITIGATION_ALPHA_NOISY_VEL.csv` and paired seed-cluster bootstrap `MITIGATION_CLUSTER_BOOTSTRAP.csv`, plus supplied `V43_HOLDOUT_REFERENCE_METRICS.csv` and `V26_EXTENSION_CONTRASTS.csv`) and `ORYX_FRESH_RAW_VERIFICATION.json`.
- `figures/`: Six programmatically generated vector figures (`Figure_1.pdf` through `Figure_6.pdf`) and `FIGURE_PROVENANCE.csv`.
- `protocols/`: Prespecified protocols for Monte Carlo precision, reference-model robustness, decision utility, and causal mitigation / observation-boundary studies.
- `reproducibility/`: Pinned environment lockfile (`ENVIRONMENT_LOCKFILE.txt`), 28 external raw-file SHA-256 fingerprints (`raw_fingerprints.csv`), read-only external integrity checker (`verify_raw.py`), and third-party license/attribution notices (`THIRD_PARTY_LICENSES.md`).
- `tests/`: Mathematical and graph-rule verification tests (`test_mathematical_verification.py`) and output, kernel, figure, and portability checks (`test_outputs.py`).

## Interpretation Notes

- Under boundary-coupled informative missingness at `beta = 4`, the 10% target is the mean instantaneous drop probability over eligible steps; realized burst loss rates are `9.359%` in Panel `K` and `9.508%` in Panel `V` (`results/INFORMATIVE_MISSINGNESS.csv`).
- Under distance-decay spatial correlation, the latent draw is fixed while the spatial Cholesky factor varies with instantaneous geometry. When total within-seed variance `W = 0` (for example, Panel `V` common-mode offset at infinite length scale), the cross-time share `H / W` is undefined (`results/DISTANCE_DECAY_SPATIAL.csv`, `results/SPATIAL_CORRELATION_DIAGNOSTICS.csv`).
- Primary AR(0.9) linear decision-cost crossovers from `A` to `T` occur at `lambda = 97.62` in Panel `K` and `111.91` in Panel `V` (`results/DECISION_CROSSOVERS.csv`); crossover locations depend on the assumed loss ratio and reference definition.
- Kinematic-aided alpha-filtering (`alpha_f = 0.25`) leaves fixed per-node position offsets strictly invariant (`0.0%` cost change; `results/MITIGATION_ALPHA_FILTER.csv`, `results/MITIGATION_CLUSTER_BOOTSTRAP.csv`), while IID cost reductions persist under injected IID and AR(0.9) velocity noise up to `2.0 m/s` (`results/MITIGATION_ALPHA_NOISY_VEL.csv`).

## Licensing and Attribution

New original software in this package is licensed under the MIT License (`LICENSE`). Original synthetic simulation data, numerical results, and figures in `data/`, `results/`, and `figures/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). External datasets are not redistributed and remain subject to their original licenses and required acknowledgements, including the BMFTR/6G-ICAS4Mobility acknowledgement for the Oryx dataset (`reproducibility/THIRD_PARTY_LICENSES.md`).
