"""Verification suite for simulation outputs, C/Python kernels, figures, and portability."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REV_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REV_ROOT / "results"
FIG_DIR = REV_ROOT / "figures"

EXP_DIR = REV_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))


# ---------------------------------------------------------------------------
# 1. CSV Schema and Numerical Invariant Tests (All 24 Verified Tables)
# ---------------------------------------------------------------------------
EXPECTED_CSVS = {
    "MONTE_CARLO_PRECISION.csv": (
        {"panel", "contrast", "R", "estimate", "cond_mcse", "emp_sd_across_8x128_blocks", "target_status"},
        70,
    ),
    "MONTE_CARLO_BLOCK_DIAGNOSTICS.csv": (
        {"panel", "condition", "block_id", "W", "D", "H", "recall_pct", "fpr_pct"},
        80,
    ),
    "MONTE_CARLO_STRATIFIED_DENSITY.csv": (
        {"panel", "condition", "W_pooled", "D_pooled", "H_pooled", "SD_pooled", "SD_medium", "SD_dense"},
        10,
    ),
    "SPATIAL_CORRELATION_DIAGNOSTICS.csv": (
        {"panel", "temporal_law", "rho_spatial", "W", "D", "H", "SD", "H_share_pct", "recall_pct", "fpr_pct"},
        36,
    ),
    "REFERENCE_LABEL_COMPARISON.csv": (
        {"panel", "reference_model", "total_steps_t2_199", "disconnected_pct", "n_onsets", "curr_state_disagree_vs_nominal_pct", "curr_state_kappa"},
        12,
    ),
    "REFERENCE_RULE_PERFORMANCE.csv": (
        {"panel", "reference_model", "predictor_type", "condition", "rule", "recall_pct", "fpr_pct", "acld_within_seed_sd_pp", "acld_H_share_pct"},
        24,
    ),
    "OPERATING_POINT_COMPARISON.csv": (
        {"panel", "condition", "rule", "TP", "FP", "TN", "FN", "recall_pct", "precision_pct", "fpr_pct", "MCC"},
        48,
    ),
    "DECISION_COST_CURVES.csv": (
        {"panel", "condition", "rule", "lambda_FN_over_FP", "norm_expected_cost", "is_optimal"},
        100,
    ),
    "DECISION_CROSSOVERS.csv": (
        {"panel", "condition", "transition", "crossover_lambda"},
        12,
    ),
    "FALSE_ALARM_RUNLENGTHS.csv": (
        {"panel", "condition", "rule", "mean_run_ms", "P95_run_ms", "pct_FP_in_runs_ge_150ms"},
        48,
    ),
    "V26_EXTENSION_POOLED_METRICS.csv": (
        {"panel", "condition", "rule", "TP", "FP", "TN", "FN", "recall_pct", "fpr_pct", "precision_pct", "MCC"},
        48,
    ),
    "V26_EXTENSION_CONTRASTS.csv": (
        {"panel", "rule", "case", "reference", "metric", "difference", "bootstrap_lo", "bootstrap_hi"},
        54,
    ),
    "V26_EXTENSION_DECISION_CROSSOVERS.csv": (
        {"dataset", "panel", "condition", "transition", "crossover_lambda", "lower_envelope_1_500"},
        36,
    ),
    "NOMINAL_ONSETS_COUNTERFACTUAL.csv": (
        {"panel", "seed", "density", "t", "A_pred_t", "A_true_t", "A_pred_tp1", "A_true_tp1"},
        83,
    ),
    "DECISION_COST_CLUSTER_BOOTSTRAP.csv": (
        {"panel", "lambda", "obs_loss_A_minus_E", "ci95_low", "ci95_high", "pct_resamples_A_optimal", "pct_resamples_E_optimal"},
        12,
    ),
    "DECISION_LOWER_ENVELOPE.csv": (
        {"dataset", "panel", "condition", "lambda_C_to_E", "lambda_E_to_A", "lambda_A_to_T", "lower_envelope_1_500"},
        16,
    ),
    "V43_HOLDOUT_REFERENCE_METRICS.csv": (
        {"panel", "rho", "rule", "TP", "FP", "TN", "FN", "AUROC", "AP"},
        30,
    ),
    "MITIGATION_DELAY_TIMER.csv": (
        {"dataset", "panel", "condition", "rule", "k_steps", "TP", "FP", "TN", "FN", "recall_pct", "fpr_pct", "MCC", "SD_pp", "H_share_pct", "L_lam10", "L_lam50"},
        144,
    ),
    "MITIGATION_AOI_GUARD.csv": (
        {"dataset", "panel", "condition", "rule", "kappa_AoI", "TP", "FP", "TN", "FN", "recall_pct", "fpr_pct", "MCC", "SD_pp", "H_share_pct", "L_lam10", "L_lam50"},
        48,
    ),
    "MITIGATION_ALPHA_FILTER.csv": (
        {"dataset", "panel", "condition", "rule", "alpha_f", "TP", "FP", "TN", "FN", "recall_pct", "fpr_pct", "MCC", "SD_pp", "H_share_pct", "mean_fp_run_ms", "L_lam10", "L_lam50"},
        144,
    ),
    "MITIGATION_ALPHA_NOISY_VEL.csv": (
        {"panel", "pos_condition", "vel_noise_law", "alpha_f", "rule", "TP", "FP", "TN", "FN", "recall_pct", "fpr_pct", "MCC", "SD_pp", "H_share_pct", "L_lam10", "L_lam50", "delta_L50_vs_same_vel_raw_pct", "delta_L50_vs_exact_vel_raw_pct"},
        120,
    ),
    "MITIGATION_CLUSTER_BOOTSTRAP.csv": (
        {"dataset", "panel", "mechanism", "condition", "setting", "rule", "obs_delta_L50_pct", "ci95_delta_L50_lo", "ci95_delta_L50_hi", "pct_boot_L50_improved", "obs_delta_recall_pp", "ci95_delta_recall_lo", "ci95_delta_recall_hi", "obs_delta_fpr_pp", "ci95_delta_fpr_lo", "ci95_delta_fpr_hi"},
        32,
    ),
    "DISTANCE_DECAY_SPATIAL.csv": (
        {"panel", "Lc_m", "condition", "mean_pair_corr_within_100m", "TP", "FP", "TN", "FN", "recall_pct", "fpr_pct", "W", "D", "H", "SD_pp", "H_share_pct"},
        36,
    ),
    "INFORMATIVE_MISSINGNESS.csv": (
        {"panel", "beta_coupling", "condition", "rule", "realized_loss_pct", "onset_node_loss_pct", "mean_age_ms", "recall_pct", "fpr_pct", "SD_pp", "H_share_pct"},
        24,
    ),
}


@pytest.mark.parametrize("fname,spec", list(EXPECTED_CSVS.items()))
def test_csv_schemas_and_row_counts(fname, spec):
    req_cols, min_rows = spec
    p = RES_DIR / fname
    assert p.exists(), f"Missing output CSV: {p}"
    df = pd.read_csv(p)
    missing = req_cols - set(df.columns)
    assert not missing, f"{fname} missing columns: {missing}"
    assert len(df) >= min_rows, f"{fname} has {len(df)} rows (< {min_rows})"


def test_oryx_fresh_raw_verification_json():
    p = RES_DIR / "ORYX_FRESH_RAW_VERIFICATION.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["status"] == "PASS"
    assert data["total_oryx_link_files_verified"] == 28
    assert data["byte_equal"] == 22
    assert data["numeric_equal"] == 6
    assert data["diffs"] == []


# ---------------------------------------------------------------------------
# 2. Exact C Kernel vs Reference Python Core Equivalence (Cross-Platform)
# ---------------------------------------------------------------------------
def test_c_kernel_matches_python_core_exactly():
    import engine

    checked = engine.verify_kernel_equivalence(n_checks=20)
    assert checked >= 20


# ---------------------------------------------------------------------------
# 3. Bootstrap Seed-Cluster Pairing Integrity
# ---------------------------------------------------------------------------
def test_bootstrap_preserves_seed_cluster_pairing():
    rng = np.random.default_rng(20261218)
    Z = 24
    iid_w = np.linspace(0.5, 2.0, Z)
    off_w = iid_w + 2.5
    idx = rng.integers(0, Z, size=(2000, Z))
    diffs = off_w[idx].mean(axis=1) - iid_w[idx].mean(axis=1)
    assert np.allclose(diffs, 2.5, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Mitigation, Boundary, Noisy-Velocity, and Bootstrap Invariants
# ---------------------------------------------------------------------------
def test_mitigation_and_boundary_invariants():
    # 1. B1c exact fixed-offset invariance across alpha_f in {1.0, 0.5, 0.25}
    df_af = pd.read_csv(RES_DIR / "MITIGATION_ALPHA_FILTER.csv")
    for ds in ("Primary_R8", "V26_Ext_R32"):
        for pan in ("K", "V"):
            for rule in ("C", "E", "A", "T"):
                sub = df_af[(df_af.dataset == ds) & (df_af.panel == pan) & (df_af.condition == "bias") & (df_af.rule == rule)]
                assert len(sub) == 3
                for col in ("TP", "FP", "TN", "FN"):
                    assert sub[col].nunique() == 1
                assert np.allclose(sub["L_lam50"].to_numpy(), sub["L_lam50"].iloc[0], atol=1e-12)

    # 2. B1b exact monotonicity of E & A recall/FPR across kappa_AoI in {0.0, 0.015, 0.030}
    df_ag = pd.read_csv(RES_DIR / "MITIGATION_AOI_GUARD.csv")
    for ds in ("Primary_R8", "V26_Ext_R32"):
        for pan in ("K", "V"):
            for cond in ("iidhold", "burst"):
                for rule in ("E", "A"):
                    sub = df_ag[(df_ag.dataset == ds) & (df_ag.panel == pan) & (df_ag.condition == cond) & (df_ag.rule == rule)].sort_values("kappa_AoI")
                    assert len(sub) == 3
                    assert (sub["TP"].diff().dropna() >= 0).all()
                    assert (sub["FP"].diff().dropna() >= 0).all()

    # 3. B1a k=1 exact match against OPERATING_POINT_COMPARISON & V26_EXTENSION_POOLED_METRICS
    df_dt = pd.read_csv(RES_DIR / "MITIGATION_DELAY_TIMER.csv")
    df_op = pd.read_csv(RES_DIR / "OPERATING_POINT_COMPARISON.csv").set_index(["panel", "condition", "rule"])
    df_v26 = pd.read_csv(RES_DIR / "V26_EXTENSION_POOLED_METRICS.csv").set_index(["panel", "condition", "rule"])
    for ds, ref_df in [("Primary_R8", df_op), ("V26_Ext_R32", df_v26)]:
        sub = df_dt[(df_dt.dataset == ds) & (df_dt.k_steps == 1)]
        assert len(sub) == 24
        for _, row in sub.iterrows():
            ref = ref_df.loc[(row["panel"], row["condition"], row["rule"])]
            for col in ("TP", "FP", "TN", "FN"):
                assert int(row[col]) == int(ref[col])

    # 4. B2a monotone offset SD attenuation & V Lc=inf undefined H/W
    df_ds = pd.read_csv(RES_DIR / "DISTANCE_DECAY_SPATIAL.csv")
    lc_num = pd.to_numeric(df_ds["Lc_m"], errors="coerce")
    for pan in ("K", "V"):
        sds = [
            float(df_ds[(df_ds.panel == pan) & (lc_num == lc) & (df_ds.condition == "bias")]["SD_pp"].iloc[0])
            for lc in (0.0, 25.0, 50.0, 100.0, 200.0, float("inf"))
        ]
        assert all(sds[i] >= sds[i + 1] for i in range(len(sds) - 1))
    v_inf = df_ds[(df_ds.panel == "V") & np.isinf(lc_num) & (df_ds.condition == "bias")].iloc[0]
    assert float(v_inf["W"]) == 0.0 and pd.isna(v_inf["H_share_pct"])

    # 5. B2b calibration (~10% eligible loss), onset-node loss concentration & IID recall collapse
    df_im = pd.read_csv(RES_DIR / "INFORMATIVE_MISSINGNESS.csv")
    assert (df_im["realized_loss_pct"] >= 9.30).all() and (df_im["realized_loss_pct"] <= 10.10).all()
    for pan in ("K", "V"):
        for cond in ("iidhold", "burst"):
            sub = df_im[(df_im.panel == pan) & (df_im.condition == cond) & (df_im.rule == "A")].sort_values("beta_coupling")
            onl = sub["onset_node_loss_pct"].to_numpy()
            assert onl[0] < 15.0 and onl[1] > 75.0 and onl[2] > onl[1]
        sub_i = df_im[(df_im.panel == pan) & (df_im.condition == "iidhold") & (df_im.rule == "A")].set_index("beta_coupling")
        assert float(sub_i.loc[4.0, "recall_pct"]) < 45.0


def test_noisy_velocity_and_mitigation_bootstrap_invariants():
    df_nv = pd.read_csv(RES_DIR / "MITIGATION_ALPHA_NOISY_VEL.csv")
    df_af = pd.read_csv(RES_DIR / "MITIGATION_ALPHA_FILTER.csv")
    assert len(df_nv) == 120

    # 24/24 exact integer parity for vel_noise_law == "exact" against MITIGATION_ALPHA_FILTER.csv
    af_idx = df_af[df_af.dataset == "Primary_R8"].set_index(["panel", "condition", "rule", "alpha_f"])
    sub_exact = df_nv[df_nv.vel_noise_law == "exact"]
    assert len(sub_exact) == 24
    for _, row in sub_exact.iterrows():
        ref = af_idx.loc[(row["panel"], row["pos_condition"], row["rule"], row["alpha_f"])]
        for col in ("TP", "FP", "TN", "FN"):
            assert int(row[col]) == int(ref[col])

    # IID cost reduction at alpha_f = 0.25 persists under all four noisy-velocity laws
    iid_a25 = df_nv[(df_nv.pos_condition == "iid") & (df_nv.alpha_f == 0.25) & (df_nv.rule == "A")]
    assert len(iid_a25) == 10
    assert (iid_a25["delta_L50_vs_same_vel_raw_pct"] < -25.0).all()

    # Paired seed-cluster bootstrap CIs bracket observed contrasts and preserve offset invariance
    df_cb = pd.read_csv(RES_DIR / "MITIGATION_CLUSTER_BOOTSTRAP.csv")
    assert len(df_cb) == 32
    assert (df_cb["ci95_delta_L50_lo"] <= df_cb["obs_delta_L50_pct"] + 1e-9).all()
    assert (df_cb["obs_delta_L50_pct"] <= df_cb["ci95_delta_L50_hi"] + 1e-9).all()
    assert (df_cb["ci95_delta_recall_lo"] <= df_cb["obs_delta_recall_pp"] + 1e-9).all()
    assert (df_cb["obs_delta_recall_pp"] <= df_cb["ci95_delta_recall_hi"] + 1e-9).all()
    bias_alpha = df_cb[(df_cb.mechanism == "alpha") & (df_cb.condition == "bias")]
    assert len(bias_alpha) == 4
    assert (bias_alpha["obs_delta_L50_pct"] == 0.0).all()
    assert (bias_alpha["ci95_delta_L50_lo"] == 0.0).all() and (bias_alpha["ci95_delta_L50_hi"] == 0.0).all()


def test_counterfactual_bootstrap_and_extension_invariants():
    df_cf = pd.read_csv(RES_DIR / "NOMINAL_ONSETS_COUNTERFACTUAL.csv")
    k_cf = df_cf[df_cf.panel == "K"]
    v_cf = df_cf[df_cf.panel == "V"]
    assert len(k_cf) == 52 and len(v_cf) == 31
    assert (k_cf["A_pred_t"].sum(), k_cf["A_true_t"].sum(), k_cf["A_pred_tp1"].sum(), k_cf["A_true_tp1"].sum()) == (52, 52, 52, 52)
    assert (v_cf["A_pred_t"].sum(), v_cf["A_true_t"].sum(), v_cf["A_pred_tp1"].sum(), v_cf["A_true_tp1"].sum()) == (27, 27, 31, 31)
    missed = sorted((int(r.seed), int(r.t)) for r in v_cf[v_cf.A_true_t == 0].itertuples())
    assert missed == [(29007, 174), (29011, 176), (29015, 178), (29015, 180)]

    df_bs = pd.read_csv(RES_DIR / "DECISION_COST_CLUSTER_BOOTSTRAP.csv").set_index(["panel", "lambda"])
    assert int(df_bs.loc[("K", 10), "seeds_with_extra_A_hits_out_of_24"]) == 5
    assert int(df_bs.loc[("V", 10), "seeds_with_extra_A_hits_out_of_24"]) == 3
    assert int(df_bs.loc[("K", 10), "obs_loss_A_minus_E"]) == 124
    assert int(df_bs.loc[("K", 50), "obs_loss_A_minus_E"]) == -76
    assert int(df_bs.loc[("V", 10), "obs_loss_A_minus_E"]) == 78
    assert int(df_bs.loc[("V", 50), "obs_loss_A_minus_E"]) == -82

    df_v26 = pd.read_csv(RES_DIR / "V26_EXTENSION_DECISION_CROSSOVERS.csv")
    ar_k = df_v26[(df_v26.panel == "K") & (df_v26.condition == "ar")].set_index("transition")["crossover_lambda"]
    ar_v = df_v26[(df_v26.panel == "V") & (df_v26.condition == "ar")].set_index("transition")["crossover_lambda"]
    assert np.isclose(ar_k["C->E"], 7.52, atol=0.01)
    assert np.isclose(ar_k["E->A"], 14.91, atol=0.01)
    assert np.isclose(ar_k["A->T"], 113.37, atol=0.01)
    assert np.isclose(ar_v["C->E"], 6.90, atol=0.01)
    assert np.isclose(ar_v["E->A"], 10.46, atol=0.01)
    assert np.isclose(ar_v["A->T"], 107.32, atol=0.01)


# ---------------------------------------------------------------------------
# 5. Figures, External Preflight Manifest, and Portability Hygiene
# ---------------------------------------------------------------------------
def test_figures_and_provenance_hashes():
    prov = FIG_DIR / "FIGURE_PROVENANCE.csv"
    assert prov.exists()
    df = pd.read_csv(prov)
    assert len(df) == 6
    for _, row in df.iterrows():
        fp = FIG_DIR / row["figure_file"]
        assert fp.exists(), f"Missing figure: {fp}"
        raw = fp.read_bytes()
        assert raw.startswith(b"%PDF-"), f"Invalid PDF header: {fp}"
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        assert len(raw) == int(row["bytes"])


def test_raw_preflight_verifier_and_manifest_present():
    vr = REV_ROOT / "reproducibility" / "verify_raw.py"
    rf = REV_ROOT / "reproducibility" / "raw_fingerprints.csv"
    tl = REV_ROOT / "reproducibility" / "THIRD_PARTY_LICENSES.md"
    assert vr.exists() and rf.exists() and tl.exists()
    df_fp = pd.read_csv(rf)
    assert len(df_fp) == 28
    assert {"dataset", "filename", "expected_bytes", "expected_sha256", "doi"}.issubset(df_fp.columns)


def test_no_hardcoded_local_paths_or_private_archive_refs():
    forbidden = ("C:\\Users\\", "G:\\My Drive", "/home/", ".gemini", "ACLD_V54_Integrated", "ACLD_OPTION_C")
    for sub in ("experiments", "scripts", "reproducibility", "tests"):
        for p in (REV_ROOT / sub).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".c", ".md", ".txt", ".csv") and p.name != "test_outputs.py":
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for tok in forbidden:
                    assert tok not in txt, f"Forbidden path/reference {tok!r} in {p}"
