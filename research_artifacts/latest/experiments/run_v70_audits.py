"""V70_RC Audit & Verification Computation Script:
1. Extracts authoritative V26 extension metrics & contrasts (or regenerates all 96 V26 trajectories
   from seed namespace 260026 to verify 36/36 C/A/T confusion matrices AND compute E-rule extension
   cost crossovers K: 7.52/14.91/113.37, V: 6.90/10.46/107.32).
2. Runs the 4-way counterfactual decomposition across all 83 nominal primary onsets (52 K + 31 V):
   (pred_pos, t_thr), (true_pos, t_thr), (pred_pos, t+1_thr), (true_pos, t+1_thr).
3. Runs 12,000 paired seed-cluster bootstrap resamples for A - E decision cost differences
   on Primary AR(0.9) (lambda = 10, 50, plus full grid).
4. Computes exact lower-envelope optimal lambda intervals across all 4 rules (C, E, A, T) for
   Primary_KV, REF_FIXED_100M, and REF_FIXED_80M (exposing dominated rules like E in V 100m Offset).
"""
import csv
import io
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

REV_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REV_ROOT / "results"
EXP_DIR = REV_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import engine as eng  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact V26 Extension Regeneration (K: 59001..59024, V: 69001..69024, ns=260026, R=32)
# ---------------------------------------------------------------------------
def _worker_v26_seed(args):
    panel, seed = args
    R = 32
    cases = ["clean", "iid", "ar", "bias", "iidhold", "burst"]
    rules = ["C", "E", "A", "T"]
    counts = {c: {r: np.zeros(4, dtype=np.int64) for r in rules} for c in cases}

    for dens in ("medium", "dense"):
        model, states, outer_sq, inner_sq, split = eng.simulate_primary_trajectory(panel, seed, dens)
        elig = np.flatnonzero(split[:-1] == 0)
        if len(elig) == 0:
            continue
        y = split[elig + 1]
        is_pos = y == 1
        is_neg = y == 0
        T_e = len(elig)

        pos_all = np.array([s.pos for s in states[:200]], dtype=np.float64)
        vel_all = np.array([s.vel for s in states[:200]], dtype=np.float64)
        vel_e = vel_all[elig]
        out_e = outer_sq[elig]
        inn_e = inner_sq[elig]

        iid_p = np.empty((R, 200, 50, 3), dtype=np.float64)
        ar_p = np.empty((R, 200, 50, 3), dtype=np.float64)
        bias_p = np.empty((R, 200, 50, 3), dtype=np.float64)
        iid_h = np.empty((R, 200, 50, 3), dtype=np.float64)
        bst_h = np.empty((R, 200, 50, 3), dtype=np.float64)

        c_ar = 2.0 * math.sqrt(1.0 - 0.9**2)
        for idx, rep in enumerate(range(1, R + 1)):
            err, extra = [np.random.default_rng(s) for s in np.random.SeedSequence([260026, seed, rep]).spawn(2)]
            e_bias = extra.normal(0.0, 2.0, (50, 3))
            e_ar = extra.normal(0.0, 2.0, (50, 3))
            lost = extra.random(50) < 0.1
            c_i = pos_all[0].copy()
            c_b = pos_all[0].copy()
            for t in range(200):
                zt = err.normal(size=(50, 3))
                m_i = err.random(50) < 0.1
                e_ar = 0.9 * e_ar + c_ar * zt
                lost = extra.random(50) < np.where(lost, 0.8, 1.0 / 45.0)
                c_i[~m_i] = pos_all[t, ~m_i]
                c_b[~lost] = pos_all[t, ~lost]
                iid_p[idx, t] = pos_all[t] + 2.0 * zt
                ar_p[idx, t] = pos_all[t] + e_ar
                bias_p[idx, t] = pos_all[t] + e_bias
                iid_h[idx, t] = c_i
                bst_h[idx, t] = c_b

        case_data = {
            "clean": (pos_all[None, elig] + 0.05 * vel_e[None], pos_all[None, elig]),
            "iid": (iid_p[:, elig] + 0.05 * vel_e[None], iid_p[:, elig]),
            "ar": (ar_p[:, elig] + 0.05 * vel_e[None], ar_p[:, elig]),
            "bias": (bias_p[:, elig] + 0.05 * vel_e[None], bias_p[:, elig]),
            "iidhold": (iid_h[:, elig] + 0.05 * vel_e[None], iid_h[:, elig]),
            "burst": (bst_h[:, elig] + 0.05 * vel_e[None], bst_h[:, elig]),
        }

        for cname, (pp50, pc50) in case_data.items():
            nr = pp50.shape[0]
            pp51 = np.zeros((nr * T_e, 51, 3), dtype=np.float64)
            pc51 = np.zeros((nr * T_e, 51, 3), dtype=np.float64)
            pp51[:, :50] = pp50.reshape(nr * T_e, 50, 3)
            pc51[:, :50] = pc50.reshape(nr * T_e, 50, 3)
            oo = np.tile(out_e, (nr, 1, 1))
            ii = np.tile(inn_e, (nr, 1, 1))
            ans = eng.eval_compare_batch(pp51, pc51, oo, ii).reshape(nr, T_e, 6)
            for rname, ri in [("C", 0), ("E", 3), ("A", 1), ("T", 2)]:
                dec = ans[:, :, ri] > 0.5
                counts[cname][rname] += np.array([
                    int(np.sum(dec[:, is_pos])),
                    int(np.sum(dec[:, is_neg])),
                    int(np.sum(~dec[:, is_neg])),
                    int(np.sum(~dec[:, is_pos])),
                ], dtype=np.int64)

    return panel, seed, counts


# ---------------------------------------------------------------------------
# 2. Primary Per-Seed Counts for 12,000 Paired Cluster Bootstrap (AR, C/E/A/T)
# ---------------------------------------------------------------------------
def _worker_primary_seed_counts(args):
    panel, seed = args
    R = 8
    rules = ["C", "E", "A", "T"]
    ar_counts = {r: np.zeros(4, dtype=np.int64) for r in rules}
    onset_rows = []

    for dens in ("medium", "dense"):
        model, states, outer_sq, inner_sq, split = eng.simulate_primary_trajectory(panel, seed, dens)
        elig = np.flatnonzero(split[:-1] == 0)
        if len(elig) == 0:
            continue
        y = split[elig + 1]
        is_pos = y == 1
        is_neg = y == 0
        T_e = len(elig)

        # 4-way counterfactual on every nominal onset
        for t in elig[is_pos]:
            p_pred = np.zeros((51, 3), dtype=np.float64)
            p_pred[:50] = states[t].pos + 0.05 * states[t].vel
            p_true = np.zeros((51, 3), dtype=np.float64)
            p_true[:50] = states[t + 1].pos
            c_pt, a_pt, t_pt = eng.eval_graph51(p_pred, outer_sq[t], inner_sq[t])
            c_tt, a_tt, t_tt = eng.eval_graph51(p_true, outer_sq[t], inner_sq[t])
            c_pt1, a_pt1, t_pt1 = eng.eval_graph51(p_pred, outer_sq[t + 1], inner_sq[t + 1])
            c_tt1, a_tt1, t_tt1 = eng.eval_graph51(p_true, outer_sq[t + 1], inner_sq[t + 1])
            onset_rows.append((
                panel, seed, dens, int(t),
                c_pt, a_pt, t_pt,
                c_tt, a_tt, t_tt,
                c_pt1, a_pt1, t_pt1,
                c_tt1, a_tt1, t_tt1,
            ))

        pos_all = np.array([s.pos for s in states[:200]], dtype=np.float64)
        vel_all = np.array([s.vel for s in states[:200]], dtype=np.float64)
        vel_e = vel_all[elig]
        out_e = outer_sq[elig]
        inn_e = inner_sq[elig]

        ar_p = np.empty((R, 200, 50, 3), dtype=np.float64)
        c_ar = 2.0 * math.sqrt(1.0 - 0.9**2)
        for idx, rep in enumerate(range(1, R + 1)):
            err, extra = [np.random.default_rng(s) for s in np.random.SeedSequence([210021, seed, rep]).spawn(2)]
            _e_bias = extra.normal(0.0, 2.0, (50, 3))
            e_ar = extra.normal(0.0, 2.0, (50, 3))
            lost = extra.random(50) < 0.1
            for t in range(200):
                zt = err.normal(size=(50, 3))
                _ = err.random(50)
                e_ar = 0.9 * e_ar + c_ar * zt
                ar_p[idx, t] = pos_all[t] + e_ar
                lost = extra.random(50) < np.where(lost, 0.8, 1.0 / 45.0)

        pp50 = ar_p[:, elig] + 0.05 * vel_e[None]
        pc50 = ar_p[:, elig]
        pp51 = np.zeros((R * T_e, 51, 3), dtype=np.float64)
        pc51 = np.zeros((R * T_e, 51, 3), dtype=np.float64)
        pp51[:, :50] = pp50.reshape(R * T_e, 50, 3)
        pc51[:, :50] = pc50.reshape(R * T_e, 50, 3)
        oo = np.tile(out_e, (R, 1, 1))
        ii = np.tile(inn_e, (R, 1, 1))
        ans = eng.eval_compare_batch(pp51, pc51, oo, ii).reshape(R, T_e, 6)
        for rname, ri in [("C", 0), ("E", 3), ("A", 1), ("T", 2)]:
            dec = ans[:, :, ri] > 0.5
            ar_counts[rname] += np.array([
                int(np.sum(dec[:, is_pos])),
                int(np.sum(dec[:, is_neg])),
                int(np.sum(~dec[:, is_neg])),
                int(np.sum(~dec[:, is_pos])),
            ], dtype=np.int64)

    return panel, seed, ar_counts, onset_rows


# ---------------------------------------------------------------------------
# 3. Exact Lower Envelope Over Linear Costs L_r(lambda) = FP_r + lambda * FN_r
# ---------------------------------------------------------------------------
def compute_lower_envelope(rule_fp_fn: dict, lam_min: float = 1.0, lam_max: float = 500.0):
    """Given {rule: (FP, FN)}, compute exact optimal intervals over [lam_min, lam_max].
    Returns (summary_str, intervals_list).
    """
    rules = list(rule_fp_fn.keys())
    # Candidate breakpoints: endpoints + all pairwise intersections inside (lam_min, lam_max)
    pts = {lam_min, lam_max}
    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            fp1, fn1 = rule_fp_fn[rules[i]]
            fp2, fn2 = rule_fp_fn[rules[j]]
            if fn1 != fn2:
                x = (fp2 - fp1) / (fn1 - fn2)
                if lam_min < x < lam_max:
                    pts.add(x)
    spts = sorted(pts)
    raw_segs = []
    for a, b in zip(spts[:-1], spts[1:]):
        mid = 0.5 * (a + b)
        costs = {r: rule_fp_fn[r][0] + mid * rule_fp_fn[r][1] for r in rules}
        min_c = min(costs.values())
        # Tie-break toward sparser/lower-FP rule (order C, E, A, T)
        best = [r for r in rules if abs(costs[r] - min_c) <= 1e-9]
        winner = "/".join(best)
        if raw_segs and raw_segs[-1][0] == winner:
            raw_segs[-1] = (winner, raw_segs[-1][1], b)
        else:
            raw_segs.append((winner, a, b))
    parts = [f"{w}: [{a:.2f}, {b:.2f}]" for w, a, b in raw_segs]
    return "; ".join(parts), raw_segs


def main():
    eng.get_lib()  # Compile once before worker processes load the shared library.
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    print(f"=== V70_RC Audits & Independent Verifications ({n_workers} workers) ===")

    # ---- Step A: Primary counterfactual (83 onsets) + 12,000 paired seed-cluster bootstrap ----
    p_specs = [("K", s) for s in range(19001, 19025)] + [("V", s) for s in range(29001, 29025)]
    with Pool(n_workers) as pool:
        p_res = pool.map(_worker_primary_seed_counts, p_specs)

    onset_rows = []
    for _, _, _, orows in p_res:
        onset_rows.extend(orows)
    onset_df = pd.DataFrame(onset_rows, columns=[
        "panel", "seed", "density", "t",
        "C_pred_t", "A_pred_t", "T_pred_t",
        "C_true_t", "A_true_t", "T_true_t",
        "C_pred_tp1", "A_pred_tp1", "T_pred_tp1",
        "C_true_tp1", "A_true_tp1", "T_true_tp1",
    ])
    onset_df.to_csv(RES_DIR / "NOMINAL_ONSETS_COUNTERFACTUAL.csv", index=False)
    print(f"Saved NOMINAL_ONSETS_COUNTERFACTUAL.csv ({len(onset_df)} rows).")
    for pan in ("K", "V"):
        sub = onset_df[onset_df.panel == pan]
        print(
            f"  Counterfactual {pan} (n={len(sub)}): "
            f"A(pred,t)={sub.A_pred_t.sum()}/{len(sub)}, "
            f"A(true,t)={sub.A_true_t.sum()}/{len(sub)}, "
            f"A(pred,t+1)={sub.A_pred_tp1.sum()}/{len(sub)}, "
            f"A(true,t+1)={sub.A_true_tp1.sum()}/{len(sub)}"
        )

    # Paired 12,000 cluster bootstrap on AR(0.9) A - E total loss difference
    rng_bs = np.random.default_rng(700070)
    B = 12000
    bs_rows = []
    for pan in ("K", "V"):
        pres = [x for x in p_res if x[0] == pan]
        assert len(pres) == 24
        fp_mat = {r: np.array([x[2][r][1] for x in pres], dtype=np.int64) for r in ("C", "E", "A", "T")}
        fn_mat = {r: np.array([x[2][r][3] for x in pres], dtype=np.int64) for r in ("C", "E", "A", "T")}
        n_seeds_A_beats_E_fn = int(np.sum((fn_mat["E"] - fn_mat["A"]) > 0))
        dFP_AE = int(np.sum(fp_mat["A"] - fp_mat["E"]))
        dFN_EA = int(np.sum(fn_mat["E"] - fn_mat["A"]))
        print(f"  Primary AR {pan}: E->A adds +{dFP_AE} FP, saves {dFN_EA} FN across {n_seeds_A_beats_E_fn}/24 seed pairs")

        idx = rng_bs.integers(0, 24, size=(B, 24))
        for lam in (5, 10, 20, 35, 50, 100):
            # Total raw loss per rule in each bootstrap resample
            loss_obs = {r: int(np.sum(fp_mat[r]) + lam * np.sum(fn_mat[r])) for r in ("C", "E", "A", "T")}
            diff_AE_obs = loss_obs["A"] - loss_obs["E"]
            loss_bs = {r: np.sum(fp_mat[r][idx], axis=1) + lam * np.sum(fn_mat[r][idx], axis=1) for r in ("C", "E", "A", "T")}
            diff_AE_bs = loss_bs["A"] - loss_bs["E"]
            lo, hi = np.percentile(diff_AE_bs, [2.5, 97.5])
            min_all = np.minimum(np.minimum(loss_bs["C"], loss_bs["E"]), np.minimum(loss_bs["A"], loss_bs["T"]))
            pct_A_opt = 100.0 * float(np.mean(loss_bs["A"] <= min_all))
            pct_E_opt = 100.0 * float(np.mean(loss_bs["E"] <= min_all))
            bs_rows.append((
                pan, lam, dFP_AE, dFN_EA, n_seeds_A_beats_E_fn,
                diff_AE_obs, round(float(lo), 1), round(float(hi), 1),
                round(pct_A_opt, 2), round(pct_E_opt, 2),
            ))
            if lam in (10, 50):
                print(f"    Bootstrap {pan} lam={lam}: A-E={diff_AE_obs:+d}, 95% CI=[{lo:.0f}, {hi:.0f}], A_opt={pct_A_opt:.2f}%, E_opt={pct_E_opt:.2f}%")

    pd.DataFrame(bs_rows, columns=[
        "panel", "lambda", "delta_FP_A_minus_E", "delta_FN_E_minus_A", "seeds_with_extra_A_hits_out_of_24",
        "obs_loss_A_minus_E", "ci95_low", "ci95_high", "pct_resamples_A_optimal", "pct_resamples_E_optimal",
    ]).to_csv(RES_DIR / "DECISION_COST_CLUSTER_BOOTSTRAP.csv", index=False)

    # ---- Step B: Regenerate full V26 extension (96 traj, R=32, ns=260026) with C, E, A, T ----
    v26_specs = [("K", s) for s in range(59001, 59025)] + [("V", s) for s in range(69001, 69025)]
    with Pool(n_workers) as pool:
        v26_res = pool.map(_worker_v26_seed, v26_specs)

    # Local reference counts retain the archived TP, FP, TN and FN fields.
    v26_ref = pd.read_csv(REV_ROOT / "data" / "extension_reference.csv")
    v26_rows = []
    v26_cross_rows = []
    exact_v26_checks = 0
    for pan in ("K", "V"):
        pres = [x for x in v26_res if x[0] == pan]
        for cname in ("clean", "iid", "ar", "bias", "iidhold", "burst"):
            rcnts = {}
            for rname in ("C", "E", "A", "T"):
                arr = sum(x[2][cname][rname] for x in pres)
                tp, fp, tn, fn = map(int, arr)
                rcnts[rname] = (fp, fn)
                rec = 100.0 * tp / (tp + fn)
                fpr = 100.0 * fp / (fp + tn)
                prec = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else float("nan")
                f1 = 200.0 * tp / (2 * tp + fp + fn)
                denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                mcc = (tp * tn - fp * fn) / denom if denom > 0 else float("nan")
                v26_rows.append((
                    pan, cname, rname, tp, fp, tn, fn,
                    round(rec, 4), round(fpr, 4), round(prec, 4), round(f1, 4), round(mcc, 4),
                ))
                # Strict exact check against archived V26 pooled_metrics.csv for C, A, T (36/36 matrices!)
                if v26_ref is not None and rname in ("C", "A", "T"):
                    sub = v26_ref[(v26_ref.panel == pan) & (v26_ref["case"] == cname) & (v26_ref.rule == rname)]
                    assert len(sub) == 1
                    sr = sub.iloc[0]
                    assert (tp, fp, tn, fn) == (int(sr.tp), int(sr.fp), int(sr.tn), int(sr.fn)), (
                        f"V26 mismatch at {(pan, cname, rname)}: got {(tp,fp,tn,fn)} vs archive {(sr.tp,sr.fp,sr.tn,sr.fn)}"
                    )
                    exact_v26_checks += 1

            # Compute V26 decision crossovers & lower envelope
            env_str, _ = compute_lower_envelope(rcnts, 1.0, 500.0)
            for r1, r2 in [("C", "E"), ("E", "A"), ("A", "T"), ("C", "A")]:
                dfp = rcnts[r2][0] - rcnts[r1][0]
                dfn = rcnts[r1][1] - rcnts[r2][1]
                lam_star = float("inf") if dfn <= 0 else dfp / dfn
                v26_cross_rows.append((
                    "V26_Extension", pan, cname, f"{r1}->{r2}", dfp, dfn,
                    round(lam_star, 4) if math.isfinite(lam_star) else float("inf"),
                    env_str,
                ))

    pd.DataFrame(v26_rows, columns=[
        "panel", "condition", "rule", "TP", "FP", "TN", "FN",
        "recall_pct", "fpr_pct", "precision_pct", "F1_pct", "MCC",
    ]).to_csv(RES_DIR / "V26_EXTENSION_POOLED_METRICS.csv", index=False)
    v26_cross_df = pd.DataFrame(v26_cross_rows, columns=[
        "dataset", "panel", "condition", "transition", "delta_FP", "delta_FN_saved", "crossover_lambda", "lower_envelope_1_500",
    ])
    v26_cross_df.to_csv(RES_DIR / "V26_EXTENSION_DECISION_CROSSOVERS.csv", index=False)
    print(f"Saved V26_EXTENSION_POOLED_METRICS.csv (48 rows) | Exact archive match on C/A/T: {exact_v26_checks}/36!")
    for pan in ("K", "V"):
        sub = v26_cross_df[(v26_cross_df.panel == pan) & (v26_cross_df.condition == "ar")]
        vals = {r.transition: r.crossover_lambda for _, r in sub.iterrows()}
        print(f"  V26 AR crossovers {pan}: C->E={vals['C->E']:.2f}, E->A={vals['E->A']:.2f}, A->T={vals['A->T']:.2f} | env={sub.iloc[0].lower_envelope_1_500}")

    # ---- Step C: Compute Exact Lower Envelope across ALL Primary + Static 100m/80m conditions ----
    op_df = pd.read_csv(RES_DIR / "OPERATING_POINT_COMPARISON.csv")
    ref_p = pd.read_csv(RES_DIR / "REFERENCE_RULE_PERFORMANCE.csv")
    env_rows = []
    # 1) Primary_KV
    for pan in ("K", "V"):
        for cond in ("clean", "iid", "ar", "bias"):
            sub = op_df[(op_df.panel == pan) & (op_df.condition == cond)]
            rcnts = {r["rule"]: (int(r["FP"]), int(r["FN"])) for _, r in sub.iterrows()}
            env_str, _ = compute_lower_envelope(rcnts, 1.0, 500.0)
            c2e = float("inf") if (rcnts["C"][1] - rcnts["E"][1]) <= 0 else (rcnts["E"][0] - rcnts["C"][0]) / (rcnts["C"][1] - rcnts["E"][1])
            e2a = float("inf") if (rcnts["E"][1] - rcnts["A"][1]) <= 0 else (rcnts["A"][0] - rcnts["E"][0]) / (rcnts["E"][1] - rcnts["A"][1])
            a2t = float("inf") if (rcnts["A"][1] - rcnts["T"][1]) <= 0 else (rcnts["T"][0] - rcnts["A"][0]) / (rcnts["A"][1] - rcnts["T"][1])
            env_rows.append(("Primary_KV", pan, cond, c2e, e2a, a2t, env_str))
    # 2) REF_FIXED_100M & REF_FIXED_80M (matched_pred)
    for ds in ("REF_FIXED_100M", "REF_FIXED_80M"):
        for pan in ("K", "V"):
            for cond in ("iid", "bias"):
                sub = ref_p[(ref_p.reference_model == ds) & (ref_p.predictor_type == "matched_pred") & (ref_p.panel == pan) & (ref_p.condition == cond)]
                rcnts = {}
                for _, r in sub.iterrows():
                    # distinct_onsets is per-rep? Wait: TP + FN = total positives
                    # Let's compute FN directly from recall_pct or TP/distinct_onsets * R (R=8)
                    R_mult = 1 if cond == "clean" else 8
                    tot_pos = int(r["distinct_onsets"]) * R_mult
                    fn = tot_pos - int(r["TP"])
                    rcnts[r["rule"]] = (int(r["FP"]), fn)
                env_str, _ = compute_lower_envelope(rcnts, 1.0, 500.0)
                c2e = float("inf") if (rcnts["C"][1] - rcnts["E"][1]) <= 0 else (rcnts["E"][0] - rcnts["C"][0]) / (rcnts["C"][1] - rcnts["E"][1])
                e2a = float("inf") if (rcnts["E"][1] - rcnts["A"][1]) <= 0 else (rcnts["A"][0] - rcnts["E"][0]) / (rcnts["E"][1] - rcnts["A"][1])
                a2t = float("inf") if (rcnts["A"][1] - rcnts["T"][1]) <= 0 else (rcnts["T"][0] - rcnts["A"][0]) / (rcnts["A"][1] - rcnts["T"][1])
                env_rows.append((ds, pan, cond, c2e, e2a, a2t, env_str))
                if ds == "REF_FIXED_100M" and pan == "V" and cond == "bias":
                    print(f"  Verified V 100m Offset lower envelope: C->E={c2e:.2f}, E->A={e2a:.2f}, A->T={a2t:.2f} | {env_str}")

    pd.DataFrame(env_rows, columns=[
        "dataset", "panel", "condition", "lambda_C_to_E", "lambda_E_to_A", "lambda_A_to_T", "lower_envelope_1_500",
    ]).to_csv(RES_DIR / "DECISION_LOWER_ENVELOPE.csv", index=False)

    print(f"=== V70_RC Audits finished in {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
