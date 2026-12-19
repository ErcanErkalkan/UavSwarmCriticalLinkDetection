# UAV Swarm Critical Link Detection - Simulation Code, Synthetic Data, and Results

**19 December 2026** · [Release `v2.0.0`](https://github.com/ErcanErkalkan/UavSwarmCriticalLinkDetection/releases/tag/v2.0.0) · [Zenodo DOI `10.5281/zenodo.25416426`](https://doi.org/10.5281/zenodo.25416426) · [Browse latest package](research_artifacts/latest/) · [Download ZIP](research_artifacts/ACLD_Code_Data_Results_Latest.zip?raw=true) · [Citation](CITATION.cff)

This repository contains simulation code, C graph kernels, prespecified experiment protocols, automated verification tests, 2,768,002 compressed synthetic decision records, 24 aggregate numerical result tables, and 6 programmatically generated vector figures (`Figure_1.pdf` through `Figure_6.pdf`) for evaluating simulated UAV-swarm network partition warnings under position error, temporal dependence, observation delay, packet erasure, alternative reference definitions, and causal mitigation strategies.

Run `python verify_data.py` inside `research_artifacts/latest/` to verify SHA-256 digests and recount all 72 confusion matrices from the compressed synthetic decision tables using only the Python standard library. Run `python -m pytest -q tests` inside `research_artifacts/latest/` to execute the full mathematical, kernel-equivalence, numerical-invariant, and figure-provenance verification suite.

No manuscript files, supplementary documents, or third-party raw datasets are distributed in this repository. Reference labels describe simulated geometric graph transitions rather than measured field radio failures.

New original software in `research_artifacts/latest/` is licensed under the MIT License. Original synthetic simulation data, results, and figures in `research_artifacts/latest/data/`, `results/`, and `figures/` are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See the [package license](research_artifacts/latest/LICENSE) and [third-party notices](research_artifacts/latest/reproducibility/THIRD_PARTY_LICENSES.md).

Latest ZIP SHA-256: `a5b0ad4548cad519685c04ce1279f4ee0edf122495e8c1793f18cd480d56e619`

---

## Historical releases

### Archived snapshot `V72_RC` (19 December 2026)

Preserved in Git history at commit [`d39e2db`](https://github.com/ErcanErkalkan/UavSwarmCriticalLinkDetection/commit/d39e2db) and archived on Zenodo under DOI [10.5281/zenodo.25405830](https://doi.org/10.5281/zenodo.25405830). That snapshot contains the earlier code, synthetic decision archives, and 22 CSV summaries prior to adding noisy-velocity mitigation sensitivity (`MITIGATION_ALPHA_NOISY_VEL.csv`), paired seed-cluster bootstrap intervals (`MITIGATION_CLUSTER_BOOTSTRAP.csv`), and programmatic vector figures (`Figure_1.pdf` through `Figure_6.pdf`).

### Paper-matched release `v1.0.0` (5 November 2026)

- **Canonical directory:** [research_artifacts/v1.0.0](research_artifacts/v1.0.0/README.md) · [Version and SHA-256 lock](research_artifacts/v1.0.0/RELEASE_MANIFEST.json) · [DOI linkage and scope](research_artifacts/DOI_LINKAGE_20261105.md)
- **Published archive:** GitHub [Release `v1.0.0`](https://github.com/ErcanErkalkan/UavSwarmCriticalLinkDetection/releases/tag/v1.0.0) (immutable tag at commit `7f790c2`), Zenodo DOI [10.5281/zenodo.23983336](https://doi.org/10.5281/zenodo.23983336).

The 5 November 2026 archival package and curated 40-unit synthetic S2 dataset are preserved as SHA-pinned reconstructible parts verified by GitHub Actions:

```bash
python research_artifacts/v1.0.0/reconstruct.py --out dist
python research_artifacts/v1.0.0/build_single_release.py --out dist
```

### Legacy campaign runners

The root-level Python modules (`acld_p0_5_common.py`, `acld_p0_6_common.py`, `acld_p0_6_io.py`, worker/merge scripts, notebook `acld_full_experimental_campaign_P0_4_corrected.ipynb`, and `tests/`) retain the historical October campaign runner implementation and protocol unit tests verified by `.github/workflows/code-integrity.yml`.
