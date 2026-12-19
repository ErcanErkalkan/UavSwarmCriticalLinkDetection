# ACLD V72_RC • Code, synthetic data and results

Ercan Erkalkan · Marmara University · 19 December 2026  
[Zenodo version DOI](https://doi.org/10.5281/zenodo.25405830) · [Citation](CITATION.cff) · [Licenses](LICENSE)

This release supports inspection of simulated network partition warnings under position error, delayed observations and packet loss. It contains Python simulation scripts, C graph kernels, numerical tests, experiment protocols, synthetic decision records and aggregate results. The reference labels describe simulated graph changes. They do not establish radio link failures in the field.

## Check the results with Python alone

Run the following command in a fresh copy of this directory using Python 3.12 with LZMA support.

```bash
python verify_data.py
```

This checks SHA-256 digests and recomputes 72 confusion matrices from 2,768,002 synthetic rows. The two samples remain separate. Each contains 96 trajectories, with 24 seeds and two densities in each of panels K and V. Repeated observations of the same trajectory share its events.

| Sample | Records | Clean onsets | Repetitions per noise law | Result table |
|---|---:|---:|---:|---|
| Primary | 566,005 | 83 | 8 | OPERATING_POINT_COMPARISON.csv |
| Extension | 2,201,997 | 93 | 32 | V26_EXTENSION_POOLED_METRICS.csv |

The four XZ-compressed CSVs in [data](data) consolidate simulated decisions from the primary and extension runs. Read them with pandas.read_csv or Python lzma. Each row identifies the panel, trajectory seed, density, repetition, time step and observation case. The reference onset y and warnings C (component rule), A (ACLD) and T (predictive bridge rule) are binary. Repetition zero is the clean reference. The other cases are independent position noise (iid), autoregressive noise (ar), fixed offset (bias), independent erasures (iidhold) and burst erasures (burst). The E rule is evaluated by the simulation scripts and is absent from the original three-rule decision records.

## Reproduce the simulation summaries

Use a working copy. Regeneration overwrites CSVs, and platform-specific line endings may change byte hashes. Keep a pristine copy for the integrity check. GCC and a Python scientific environment are required. The environment lock records the original simulation setup. The standalone data check above uses only the standard library.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/ENVIRONMENT_LOCKFILE.txt
python -m pytest -q tests
python experiments/run_phase4_mc_precision.py
python experiments/run_phase5_reference_robustness.py
python experiments/run_phase6_decision_utility.py
python experiments/run_v70_audits.py
python experiments/run_v72_mitigation_and_boundaries.py
```

The [results](results) directory includes 20 regenerable CSV summaries and two supplied tables, V43_HOLDOUT_REFERENCE_METRICS.csv and V26_EXTENSION_CONTRASTS.csv. The public runners compile the kernel before worker startup, use local reference counts in data/extension_reference.csv and omit the bibliography lookup. The numerical tests exclude document checks. The protocols preserve original experiment specifications including references to internal reporting steps. Historical development archives and third-party observations are outside this release.

## Interpretation notes

- For boundary-dependent losses at beta = 4, the 10% target is the mean instantaneous probability. Realized burst losses were 9.359% in K and 9.508% in V. See INFORMATIVE_MISSINGNESS.csv.
- In the distance-dependent offset experiment, the latent draw is fixed while the spatial factor changes with geometry. In SPATIAL_CORRELATION_DIAGNOSTICS.csv, a zero denominator makes H/W undefined, including rows stored as zero.
- The primary AR cost crossovers from A to T are 97.62 in K and 111.91 in V. Thresholds depend on the loss function and reference definition.

## Attribution

New original code uses MIT. Original synthetic data and results use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For external sources, attribution and the 6G-ICAS4Mobility acknowledgment see [third-party notices](reproducibility/THIRD_PARTY_LICENSES.md). The external hashes and Oryx verification summary are provenance records. Obtain external data separately from their providers.
