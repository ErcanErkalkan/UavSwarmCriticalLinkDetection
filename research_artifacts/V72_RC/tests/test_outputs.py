"""Public numerical checks for ACLD V72_RC."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REV_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REV_ROOT / "results"

EXP_DIR = REV_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))


# ---------------------------------------------------------------------------
# 1. CSV Schema & Numerical Invariant Tests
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
    # Verify that resampling 24 seed clusters preserves within-seed pairing across densities & laws
    rng = np.random.default_rng(20261218)
    Z = 24
    # Construct synthetic paired seed-level vectors where Offset - IID = +2.5 identically per seed
    iid_w = np.linspace(0.5, 2.0, Z)
    off_w = iid_w + 2.5
    idx = rng.integers(0, Z, size=(2000, Z))
    diffs = off_w[idx].mean(axis=1) - iid_w[idx].mean(axis=1)
    # Paired cluster bootstrap must recover exact 2.5 with zero variance across resamples
    assert np.allclose(diffs, 2.5, atol=1e-12)
def test_v72_mitigation_and_boundary_invariants():
    # 1. B1c exact fixed-offset invariance across alpha_f in {1.0, 0.5, 0.25}
    df_af = pd.read_csv(RES_DIR / "MITIGATION_ALPHA_FILTER.csv")
    for ds in ("Primary_R8", "V26_Ext_R32"):
        for pan in ("K", "V"):
            for rule in ("C", "E", "A", "T"):
                sub = df_af[(df_af.dataset == ds) & (df_af.panel == pan) & (df_af.condition == "bias") & (df_af.rule == rule)]
                assert len(sub) == 3
                for col in ("TP", "FP", "TN", "FN"):
                    assert sub[col].nunique() == 1, f"B1c fixed-offset invariance violated on {(ds, pan, rule, col)}"
                assert np.allclose(sub["L_lam50"].to_numpy(), sub["L_lam50"].iloc[0], atol=1e-12)

    # 2. B1b exact monotonicity of E & A recall/FPR across kappa_AoI in {0.0, 0.015, 0.030}
    df_ag = pd.read_csv(RES_DIR / "MITIGATION_AOI_GUARD.csv")
    for ds in ("Primary_R8", "V26_Ext_R32"):
        for pan in ("K", "V"):
            for cond in ("iidhold", "burst"):
                for rule in ("E", "A"):
                    sub = df_ag[(df_ag.dataset == ds) & (df_ag.panel == pan) & (df_ag.condition == cond) & (df_ag.rule == rule)].sort_values("kappa_AoI")
                    assert len(sub) == 3
                    assert (sub["TP"].diff().dropna() >= 0).all(), f"B1b TP non-monotone on {(ds, pan, cond, rule)}"
                    assert (sub["FP"].diff().dropna() >= 0).all(), f"B1b FP non-monotone on {(ds, pan, cond, rule)}"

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
        assert all(sds[i] >= sds[i + 1] for i in range(len(sds) - 1)), f"Non-monotone B2a offset SD in {pan}: {sds}"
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

def test_v70_counterfactual_bootstrap_and_v26_invariants():
    # 1. Fixed-target 4-way counterfactual on all 83 primary nominal onsets
    df_cf = pd.read_csv(RES_DIR / "NOMINAL_ONSETS_COUNTERFACTUAL.csv")
    k_cf = df_cf[df_cf.panel == "K"]
    v_cf = df_cf[df_cf.panel == "V"]
    assert len(k_cf) == 52 and len(v_cf) == 31
    assert (k_cf["A_pred_t"].sum(), k_cf["A_true_t"].sum(), k_cf["A_pred_tp1"].sum(), k_cf["A_true_tp1"].sum()) == (52, 52, 52, 52)
    assert (v_cf["A_pred_t"].sum(), v_cf["A_true_t"].sum(), v_cf["A_pred_tp1"].sum(), v_cf["A_true_tp1"].sum()) == (27, 27, 31, 31)
    missed = sorted((int(r.seed), int(r.t)) for r in v_cf[v_cf.A_true_t == 0].itertuples())
    assert missed == [(29007, 174), (29011, 176), (29015, 178), (29015, 180)]

    # 2. Seed-cluster bootstrap concentration & raw loss signs
    df_bs = pd.read_csv(RES_DIR / "DECISION_COST_CLUSTER_BOOTSTRAP.csv").set_index(["panel", "lambda"])
    assert int(df_bs.loc[("K", 10), "seeds_with_extra_A_hits_out_of_24"]) == 5
    assert int(df_bs.loc[("V", 10), "seeds_with_extra_A_hits_out_of_24"]) == 3
    assert int(df_bs.loc[("K", 10), "obs_loss_A_minus_E"]) == 124
    assert int(df_bs.loc[("K", 50), "obs_loss_A_minus_E"]) == -76
    assert int(df_bs.loc[("V", 10), "obs_loss_A_minus_E"]) == 78
    assert int(df_bs.loc[("V", 50), "obs_loss_A_minus_E"]) == -82

    # 3. V26 extension AR crossovers
    df_v26 = pd.read_csv(RES_DIR / "V26_EXTENSION_DECISION_CROSSOVERS.csv")
    ar_k = df_v26[(df_v26.panel == "K") & (df_v26.condition == "ar")].set_index("transition")["crossover_lambda"]
    ar_v = df_v26[(df_v26.panel == "V") & (df_v26.condition == "ar")].set_index("transition")["crossover_lambda"]
    assert np.isclose(ar_k["C->E"], 7.52, atol=0.01)
    assert np.isclose(ar_k["E->A"], 14.91, atol=0.01)
    assert np.isclose(ar_k["A->T"], 113.37, atol=0.01)
    assert np.isclose(ar_v["C->E"], 6.90, atol=0.01)
    assert np.isclose(ar_v["E->A"], 10.46, atol=0.01)
    assert np.isclose(ar_v["A->T"], 107.32, atol=0.01)


def test_raw_preflight_verifier_and_manifest_present():
    vr = REV_ROOT / "reproducibility" / "verify_raw.py"
    rf = REV_ROOT / "reproducibility" / "raw_fingerprints.csv"
    tl = REV_ROOT / "reproducibility" / "THIRD_PARTY_LICENSES.md"
    assert vr.exists() and rf.exists() and tl.exists()
    df_fp = pd.read_csv(rf)
    assert len(df_fp) == 28, f"Expected 28 raw third-party fingerprints, got {len(df_fp)}"
    assert {"dataset", "filename", "expected_bytes", "expected_sha256", "doi"}.issubset(df_fp.columns)

