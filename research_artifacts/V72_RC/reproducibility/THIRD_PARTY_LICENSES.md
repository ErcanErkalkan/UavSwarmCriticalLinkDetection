# Third-Party Dataset Licenses, Attribution, and Redistribution Policy

**Verification Date:** 2026-12-18  
**Policy:** No third-party raw data archives, third-party imagery, external channel-sounder code, or restricted third-party observation rows are redistributed in this package. Users wishing to reproduce the external-data descriptive analyses must obtain the raw files directly from the original providers under their respective terms and verify file integrity using `reproducibility/verify_raw.py`.

---

## Summary Table

| Dataset | DOI / Primary Source | Verified Data License | External Code / Third-Party Component Caveat | Included in Package? |
|---|---|---|---|---|
| **Dryad Flocking Flight Logs** (Vásárhelyi et al., 2019) | DOI: `10.5061/dryad.mq85r61`<br>https://datadryad.org/dataset/doi:10.5061/dryad.mq85r61 | **CC0 1.0 Universal** (Public Domain; verified via Dryad & DataCite SPDX `cc0-1.0`) | Cite both dataset DOI and associated *Science Robotics* paper (`10.1126/scirobotics.aat3536`). | **No** (SHA-256 & scripts only) |
| **Amazon Precision GNSS** (Musa et al., 2022) | DOI: `10.1145/3557915.3561031`<br>https://github.com/amazon-science/precision-gnss | **CC BY 4.0** (verified via official GitHub repository) | Requires attribution, license link (`https://creativecommons.org/licenses/by/4.0/`), and indication of any modifications. | **No** (SHA-256 & scripts only) |
| **Zurich Urban MAV** (Majdik et al., 2017) | DOI: `10.1177/0278364917702237`<br>https://rpg.ifi.uzh.ch/zurichmavdataset.html | **Publisher unrestricted use** for research, evaluation, and commercial purposes (UZH RPG page) | Full dataset bundles **Google Street View** ground-level imagery subject to third-party restrictions; **do not redistribute imagery or raw archives**. Analysis uses numeric CSV coordinate logs only. | **No** (SHA-256 & scripts only) |
| **Oryx Multi-node Radio Channel Sounding** (Miranda et al., 2025) | DOI: `10.71758/refodat.60`<br>https://refodat.de/receive/refodat_mods_00000060<br>https://ems-tu-ilmenau.github.io/dataset/multi-node-uav-sensing/ | **CC BY 4.0** registered in DataCite DOI metadata (`SPDX: cc-by-4.0`, `https://creativecommons.org/licenses/by/4.0/legalcode`). **Confirmed CC BY 4.0.** | Direct web access to `refodat.de` previously triggered an interactive verification screen; author should manually confirm landing-page terms and include mandatory BMFTR/6G-ICAS4Mobility acknowledgement text below. | **No** (SHA-256 & scripts only) |
| **AERPAW Air-to-Air Channel Sounding** (Gürses, Kesler, & Sichitiu, 2026) | DOI: `10.5061/dryad.z34tmpgws`<br>https://datadryad.org/dataset/doi:10.5061/dryad.z34tmpgws<br>https://aerpaw.org/dataset/dataset-31-aerpaw-air-to-air-channel-sounding-measurement-with-uavs/ | **CC0 1.0 Universal** for data (verified via Dryad & DataCite SPDX `cc0-1.0`) | **Code license separation:** Referenced external channel-sounder code (`https://github.com/anilgurses/USRP-Channel-Sounder`) does not publish an explicit open-source license file on GitHub; Dryad's CC0 data waiver does not extend automatically to external software. External code is excluded. | **No** (SHA-256 & scripts only) |

---

## Detailed Provenance, Required Citations, and Acknowledgements

### 1. Oryx Multi-node Radio Channel Sounding (`10.71758/refodat.60`)
- **Required Citation:** Miranda, M., Beuster, J., Mohr, L., Andrich, C., Giehl, S., Schneider, C., & Thomä, R. (2025). *Oryx: Multi-node Radio Channel Sounding for UAVs and Ground-stations*. Technische Universität Ilmenau / REFODAT. https://doi.org/10.71758/refodat.60
- **DataCite Registry Metadata (queried 2026-12-18):**
  - Publisher: `refodat - Repositorium für Forschungsdaten in Thüringen`
  - Rights: `Creative Commons Attribution 4.0 International` (`cc-by-4.0`, `https://creativecommons.org/licenses/by/4.0/legalcode`)
  - Manual check reminder: Confirm directly on `https://refodat.de/receive/refodat_mods_00000060` before public repository publication.
- **Required Acknowledgement Text** (verbatim from dataset `acknowledgement.md`):
  > This dataset is derived from a channel sounding campaign that was carried out collaboratively by the Fachgebiet Elektronische Messtechnik und Signalverarbeitung at the Technische Universität Ilmenau, aeroDCS GmbH (https://www.aerodcs.com/), CiS (https://www.cis-rostock.de/) and HENSOLDT (https://www.hensoldt.net/) within the BMFTR-funded 6G-ICAS4Mobility research project. Special thanks to Dieter Novotny (aeroDCS) and Tom Kaufman (CiS) and their respective teams for the provisioning, piloting and setup of the UAVs used during the measurement campaign.

### 2. Zurich Urban Micro Aerial Vehicle Dataset (`10.1177/0278364917702237`)
- **Required Citation:** Majdik, A. L., Till, C., & Scaramuzza, D. (2017). The Zurich urban micro aerial vehicle dataset. *The International Journal of Robotics Research*, 36(3), 269–273. https://doi.org/10.1177/0278364917702237
- **Permissions & Restrictions:** The Robotics and Perception Group (University of Zurich) permits use for research, evaluation, and commercial purposes without restriction on its own recorded sensor data. Because the full dataset incorporates **Google Street View** ground-level images governed by separate third-party terms, raw archives (`AGZ_subset.zip`) and imagery are excluded from redistribution.

### 3. AERPAW Air-to-Air Channel Sounding (`10.5061/dryad.z34tmpgws`)
- **Required Citation:** Gürses, A., Kesler, J., & Sichitiu, M. (2026). *Data and code from: AERPAW Air-to-Air channel sounding measurement with UAVs*. Dryad. https://doi.org/10.5061/dryad.z34tmpgws (associated IEEE paper: https://ieeexplore.ieee.org/document/11520151).
- **Data vs. Code Separation:** Dryad publishes the dataset under **CC0 1.0 Universal**. Separate external software referenced in the dataset README (`https://github.com/anilgurses/USRP-Channel-Sounder`) carries no explicit license file in its repository and is not redistributed or invoked here. All analysis scripts in `Option C external reproduction scripts` are independent author-written code.

### 4. Dryad Flocking Flight Logs (`10.5061/dryad.mq85r61`)
- **Required Citation:** Vásárhelyi, G., Virágh, C., Somorjai, G., Nepusz, T., Eiben, A. E., & Vicsek, T. (2019). *Data from: Optimized flocking of autonomous drones in confined environments*. Dryad. https://doi.org/10.5061/dryad.mq85r61; and Vásárhelyi et al. (2018), *Science Robotics*, 3(20), eaat3536, https://doi.org/10.1126/scirobotics.aat3536.
- **License:** **CC0 1.0 Universal** (Public Domain Dedication).

### 5. Amazon Precision GNSS (`10.1145/3557915.3561031`)
- **Required Citation:** Musa, A. B. M., Baker, C., Eftelioglu, E., & Chowdhury, A. R. (2022). High-accuracy GNSS Localization with Low-cost. *Proceedings of the 30th International Conference on Advances in Geographic Information Systems (SIGSPATIAL '22)*, 95:1–95:4. https://doi.org/10.1145/3557915.3561031
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — https://creativecommons.org/licenses/by/4.0/. No raw trajectory files or derived observation tables are redistributed; only independent analysis code and checksum verification are provided.

---

## Scientific Scope Notice
None of the five third-party datasets provides packet-level UAV network delivery outcomes, calibrated aerial 50 ms position error laws, or field network-partition ground truth. They are used solely for descriptive context and exploratory sensitivity replays as documented in the manuscript and Supplementary material 3.
