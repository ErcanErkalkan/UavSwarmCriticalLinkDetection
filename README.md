# ACLD V72_RC • Simulation code, data and results

**19 December 2026** · [Browse the package](research_artifacts/V72_RC/) · [Download ZIP](research_artifacts/ACLD_V72_RC_Code_Data_Results.zip?raw=true) · [Zenodo](https://doi.org/10.5281/zenodo.25405830)

This version includes the numerical experiments, 2,768,002 synthetic decision records and aggregate results for the primary and extension samples. Run `python verify_data.py` inside the V72_RC directory to check SHA-256 hashes and recompute 72 confusion matrices. The version contains no article or supplementary PDFs. Anyone with the public URL can identify the author.

New original code is MIT licensed. Original simulation data and results are available under CC BY 4.0. See the [scope of each license](research_artifacts/V72_RC/LICENSE).

ZIP SHA-256 `5e0fcd04cb4aca2b17fbc33660bb74c07e8a8e3abec5e62cd66aba326e739601`

---

## Historical releases

# ACLD — paper-matched research version v1.0.0

**Canonical paper-version directory:** [research_artifacts/v1.0.0](research_artifacts/v1.0.0/README.md) · [Version and SHA-256 lock](research_artifacts/v1.0.0/RELEASE_MANIFEST.json) · [Citation metadata](https://github.com/ErcanErkalkan/UavSwarmCriticalLinkDetection/blob/143ee2cfc9811d7b97c325cfd471349912cdae7f/CITATION.cff)

The 5 November 2026 manuscript PDF, full LaTeX/figures/bibliography source, and curated 40-unit original synthetic S2 data are preserved in **one reconstructible version**. Two binary ZIP archives are stored as SHA-pinned parts for exact source and data archiving. GitHub Actions verifies every part and produces one downloadable release ZIP.

```bash
python research_artifacts/v1.0.0/reconstruct.py --out dist
python research_artifacts/v1.0.0/build_single_release.py --out dist
```

**Published research archive:** GitHub [Release `v1.0.0`](https://github.com/ErcanErkalkan/UavSwarmCriticalLinkDetection/releases/tag/v1.0.0), Zenodo DOI [10.5281/zenodo.23983336](https://doi.org/10.5281/zenodo.23983336). This release contains the paper-aligned software and reconstructible S2 data; **not** the full raw seven-campaign evidence. The DOI-linked manuscript is a post-release metadata-only update, while the `v1.0.0` tag remains immutable. See [DOI linkage and scope](research_artifacts/DOI_LINKAGE_20261105.md).

**Scope warning:** Full seven-campaign original step-level data and certain historical executed-source fingerprints are not included. The S2 onset comparison is retrospective, and the October P0.5/P0.6 runner code is not independently proven to regenerate every S2 record. Overall scientific gate remains `NOT_ALL_PASS`. The older October operating instructions below are historical.

---

> **Updated scientific status (5 November 2026):** The old A2 590/720, 8,070-row and C2-pending instructions below describe an **October archival snapshot**, not current state. Seven campaign review integrity checks have passed, the latest review ledger contains 8,720 rows and S2 has an independently SHA-checked 40-unit archive; the overall scientific gate is **NOT_ALL_PASS**. Read the [current evidence ledger](research_hub/00_GOVERNANCE/CURRENT_EVIDENCE_20261105.md). Do **not** rerun "missing 130 A2 units" based on the older operating instructions. Recent S5 controller source and latest unsubmitted manuscript are held in Drive/local packages, not mirrored in GitHub.

# FANET Adaptive Critical Link Detection — single source project

[Source on GitHub](https://github.com/ErcanErkalkan/UavSwarmCriticalLinkDetection)

The **GitHub `main` branch contains the October P0.5/P0.6 experiment-runner code** and the audited scientific notebook for the P0.5/P0.6 ACLD campaigns. The working folder under **Google Drive for Desktop** mirrors these source files and also stores **large experiment results, original worker shards, merge reports, logs, figures, manuscripts and historical records**. Those scientific outputs stay exclusively in Drive and are excluded from Git.

**Windows project root:**

```text
E:\Google Drive\My Drive\01_ACTIVE_RESEARCH\FANET_UAV_RESEARCH\02_FANET_ADAPTIVE_CRITICAL_LINK_DETECTION
```

## Unified project layout

The repository includes the root-level, interdependent Python modules `acld_p0_5_common.py`, `acld_p0_6_common.py`, `acld_p0_6_io.py`, `run_acld_p0_5_worker.py`, `run_acld_p0_6_unit_worker.py`, `run_acld_p0_6_parallel_queue.py`, `merge_acld_p0_5.py`, `merge_acld_p0_6_campaign.py`, `postprocess_acld_p0_6_FINAL.py`, `finalize_ACLD_P0_6_AFTER_A1.py`, `acld_migrate_2_to_6.py`, `pause_resume_acld_p0_6.py`, and `validate_acld_p0_4_outputs.py`. Scientific experiment definitions and algorithms remain in `acld_full_experimental_campaign_P0_4_corrected.ipynb`.

The root Python paths are **intentionally stable**: the audited notebook loader and experiment workers use relative paths to find the notebook and output directories. The project is **one modular Python package** with one code repository, **not one giant Python file**. The old GitHub `main.ipynb` is retained in Git history but is not the active notebook.

| Component | Source of truth | Stored here |
|---|---|---|
| Python source, PowerShell launcher, notebooks, project config | GitHub `main` | GitHub + E: Drive |
| Raw experiment CSVs, step rows, canonical merges, PASS gates | Google Drive | E: Drive only |
| Worker progress JSON, logs, suspended-process manifests | Google Drive | E: Drive only |
| Manuscript, figures, appendices, reviewer documents | Google Drive | E: Drive only |
| Historical scripts and ZIP archives | Google Drive archival folders | E: Drive only |

## Configure source synchronization on Windows

Wait for Google Drive for Desktop to complete syncing **all source files**. Open Windows PowerShell:

```powershell
$Project = 'E:\Google Drive\My Drive\01_ACTIVE_RESEARCH\FANET_UAV_RESEARCH\02_FANET_ADAPTIVE_CRITICAL_LINK_DETECTION'
Set-Location -LiteralPath $Project
.\ACLD_SYNC_GITHUB.ps1 -Bootstrap  # first use only
```

For later runs, use `.\ACLD_SYNC_GITHUB.ps1` without `-Bootstrap` (or `git pull --ff-only` on a clean branch). The script checks the remote and tracked content and blocks mismatches without deleting raw data. If you edit code locally, use standard `git add`, `git commit`, and `git push` after tests; this is a **controlled Git/GDrive integration**, not unattended Git pushes.

## Before restarting six workers per campaign

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
.\ACLD_SYNC_GITHUB.ps1
.\ACLD_6_WORKER_SAFE_RESUME.ps1
```

The launcher first checks that no conflicting processes are running, validates completed B1/B2/C3 canonical `PASS` gates, merges saved A2/C1 two-worker results, reshares completed seed results into six worker shards **without deleting old CSVs**, and starts **A2 with six and C1 with six**. Once their merges are `PASS`, it starts C2 serially.

**Caution:** 12 workers can overload RAM on C1's n=1000 simulations. A stopped mid-seed unit can start its current seed again; completed CSVs are reused. Never manually delete worker data or move output folders while running. Do not run the migration twice.

## Final postprocessing

After all canonical checks pass and C2 has completed, run `.\ACLD_FINALIZE_E_DRIVE.ps1`. The postprocess script writes canonical manuscript-ready evidence. It does not fabricate outcomes or declare incomplete experiments `PASS`.

## Provenance and maintenance

Scientific P0.4 engine definitions were not changed during repository consolidation. `tests/test_protocol.py` verifies A2=720 and C1=100 units and six-worker partitioning; `.github/workflows/code-integrity.yml` runs source syntax and protocol tests. Data are excluded using `.gitignore`. Do not commit credentials, worker log files, results or unpublished personal data to this public repository.
