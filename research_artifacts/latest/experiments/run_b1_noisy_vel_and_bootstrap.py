"""Execute frozen protocol addenda B1c-vel (noisy-velocity sensitivity for kinematic alpha-filtering,
namespace 730001) and B1-CI (12,000 paired seed-cluster bootstrap 95% CIs on Primary R=8 & V26 R=32,
seed 730073).

Asserts 100% exact integer match against MITIGATION_ALPHA_FILTER.csv, MITIGATION_AOI_GUARD.csv, and
MITIGATION_DELAY_TIMER.csv before outputting results/MITIGATION_ALPHA_NOISY_VEL.csv and
results/MITIGATION_CLUSTER_BOOTSTRAP.csv.
"""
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

EXP_DIR = Path(__file__).resolve().parent
REV_ROOT = EXP_DIR.parent
RES_DIR = REV_ROOT / "results"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import engine as eng  # noqa: E402
import run_v72_mitigation_and_boundaries as m72  # noqa: E402


def _gen_vel_noise(seed: int, R: int, ns: int = 730001):
    """Generate unit-scale IID and stationary AR(0.9) 3D velocity noise (R, 200, 50, 3)."""
    phi = 0.9
    innov = math.sqrt(1.0 - phi * phi)
    v_iid = np.empty((R, 200, 50, 3), dtype=np.float64)
    v_ar = np.empty((R, 200, 50, 3), dtype=np.float64)
    for rep_idx in range(R):
        ss = np.random.SeedSequence([ns, seed, rep_idx + 1])
        c1, c2 = ss.spawn(2)
        g1 = np.random.default_rng(c1)
        g2 = np.random.default_rng(c2)
        ar_c = g2.normal(0.0, 1.0, (50, 3))
        for t in range(200):
            z = g1.normal(0.0, 1.0, (50, 3))
            v_iid[rep_idx, t] = z
            ar_c = phi * ar_c + innov * z
            v_ar[rep_idx, t] = ar_c
    return v_iid, v_ar


def _worker_noisy_vel(args):
    panel, seed = args
    R = 8
    v_iid_u, v_ar_u = _gen_vel_noise(seed, R, 730001)
    vel_laws = [
        ("exact", None),
        ("iid_0.5", 0.5 * v_iid_u),
        ("iid_2.0", 2.0 * v_iid_u),
        ("ar_0.5", 0.5 * v_ar_u),
        ("ar_2.0", 2.0 * v_ar_u),
    ]
    alphas = (1.0, 0.5, 0.25)

    dens_data = {}
    for dens in ("medium", "dense"):
        _, states, outer_sq, inner_sq, split = eng.simulate_primary_trajectory(panel, seed, dens)
        elig = np.flatnonzero(split[:-1] == 0)
        y = split[elig + 1] if len(elig) > 0 else np.array([], dtype=np.int32)
        pos_all = np.array([s.pos for s in states[:200]], dtype=np.float64)
        vel_all = np.array([s.vel for s in states[:200]], dtype=np.float64)
        obs = m72._generate_exact_obs_streams(pos_all, 210021, seed, R)
        dens_data[dens] = (elig, y, pos_all, vel_all, outer_sq[:200], inner_sq[:200], obs)

    N_z = int(sum(int(np.sum(dens_data[d][1] == 0)) for d in ("medium", "dense")))
    counts = {}
    x_seed = {}
    for vl, _ in vel_laws:
        for pcond in ("iid", "ar"):
            for af in alphas:
                for rule in ("E", "A"):
                    counts[(vl, pcond, af, rule)] = np.zeros(4, dtype=np.int64)
                    x_seed[(vl, pcond, af, rule)] = np.zeros((R, 200), dtype=np.float64)

    for dens in ("medium", "dense"):
        elig, y, pos_all, vel_all, out_200, inn_200, obs = dens_data[dens]
        if len(elig) == 0:
            continue
        is_pos = y == 1
        is_neg = y == 0
        neg_t = elig[is_neg]
        scale = 100.0 / N_z if N_z > 0 else 0.0
        out_e = out_200[elig]
        inn_e = inn_200[elig]
        T_e = len(elig)
        oo_tile = np.tile(out_e, (R, 1, 1))
        ii_tile = np.tile(inn_e, (R, 1, 1))

        for vl, eta in vel_laws:
            v_obs = np.broadcast_to(vel_all[None], (R, 200, 50, 3)) if eta is None else (vel_all[None] + eta)
            v_obs_e = v_obs[:, elig]
            for pcond, ekey in [("iid", "iid_e"), ("ar", "ar_e")]:
                p_tilde = pos_all[None] + obs[ekey]
                for af in alphas:
                    if af == 1.0:
                        p_bar_e = p_tilde[:, elig]
                    else:
                        p_bar = np.empty_like(p_tilde)
                        p_bar[:, 0] = p_tilde[:, 0]
                        for t in range(1, 200):
                            p_bar[:, t] = (1.0 - af) * (p_bar[:, t - 1] + 0.05 * v_obs[:, t]) + af * p_tilde[:, t]
                        p_bar_e = p_bar[:, elig]
                    # Evaluate forecast p_hat = p_bar + h * v_obs (keeping outer/inner thresholds unchanged)
                    pp51 = np.zeros((R * T_e, 51, 3), dtype=np.float64)
                    pc51 = np.zeros((R * T_e, 51, 3), dtype=np.float64)
                    pp51[:, :50] = (p_bar_e + 0.05 * v_obs_e).reshape(R * T_e, 50, 3)
                    pc51[:, :50] = p_bar_e.reshape(R * T_e, 50, 3)
                    ans = eng.eval_compare_batch(pp51, pc51, oo_tile, ii_tile).reshape(R, T_e, 6)
                    for rule, ri in [("E", 3), ("A", 1)]:
                        de = ans[:, :, ri] > 0.5
                        tp = int(np.sum(de[:, is_pos]))
                        fp = int(np.sum(de[:, is_neg]))
                        tn = int(np.sum(~de[:, is_neg]))
                        fn = int(np.sum(~de[:, is_pos]))
                        counts[(vl, pcond, af, rule)] += np.array([tp, fp, tn, fn], dtype=np.int64)
                        x_seed[(vl, pcond, af, rule)][:, neg_t] += scale * de[:, is_neg]

    return panel, seed, counts, x_seed


def _worker_seed_counts_b1(args):
    """Collect per-seed (TP, FP, TN, FN) for raw vs mitigated ACLD (A) on Primary_R8 & V26_Ext_R32."""
    ds_name, ns, R, panel, seed = args
    _, _, _, b1a_c, _, _, b1b_c, _, b1c_c, _, _ = m72._worker_b1_seed((ds_name, panel, seed, ns, R))
    # Return compact dict of (mech, cond, setting) -> [tp, fp, tn, fn] for rule A
    out = {}
    for cond in ("iid", "ar", "bias"):
        out[("alpha", cond, "raw")] = b1c_c[(cond, "A", 1.0)]
        out[("alpha", cond, "0.25")] = b1c_c[(cond, "A", 0.25)]
        out[("delay", cond, "raw")] = b1a_c[(cond, "A", 1)]
        out[("delay", cond, "k2")] = b1a_c[(cond, "A", 2)]
    out[("aoi", "burst", "raw")] = b1b_c[("burst", "A", 0.0)]
    out[("aoi", "burst", "0.015")] = b1b_c[("burst", "A", 0.015)]
    out[("aoi", "burst", "0.030")] = b1b_c[("burst", "A", 0.030)]
    return ds_name, panel, seed, out


def _calc_metrics(c4, x_list):
    tp, fp, tn, fn = [int(x) for x in c4]
    rec = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    fpr = 100.0 * fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    prec = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float(tp * tn - fp * fn) / den if den > 0 else 0.0
    n_elig = tp + fp + tn + fn
    l10 = (fp + 10.0 * fn) / n_elig
    l50 = (fp + 50.0 * fn) / n_elig
    w_s, d_s = [], []
    for x in x_list:
        f_zr = x.sum(axis=1)
        w_s.append(float(np.var(f_zr, ddof=1)))
        d_s.append(float(np.sum(np.var(x, axis=0, ddof=1))))
    W = float(np.mean(w_s))
    D = float(np.mean(d_s))
    H = W - D
    sd = math.sqrt(max(W, 0.0))
    hw = 100.0 * H / W if W > 1e-12 else float("nan")
    return rec, prec, fpr, mcc, W, D, H, sd, hw, l10, l50


def main():
    eng.get_lib()  # Compile once before worker processes load the shared library.
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    eng.verify_kernel_equivalence(n_checks=5)

    # 1. Run B1c-vel (noisy-velocity sensitivity on Primary_R8)
    print(f"[B1c-vel] Running 48 primary seed pairs on {n_workers} workers...")
    specs_v = [("K", s) for s in range(19001, 19025)] + [("V", s) for s in range(29001, 29025)]
    with Pool(n_workers) as pool:
        res_v = pool.map(_worker_noisy_vel, specs_v)

    agg_c = {}
    agg_x = {}
    for panel, seed, cdict, xdict in res_v:
        for key, arr in cdict.items():
            kfull = (panel,) + key
            if kfull not in agg_c:
                agg_c[kfull] = np.zeros(4, dtype=np.int64)
                agg_x[kfull] = []
            agg_c[kfull] += arr
            agg_x[kfull].append(xdict[key])

    # Verify exact match of vel_law=="exact" vs MITIGATION_ALPHA_FILTER.csv
    df_af = pd.read_csv(RES_DIR / "MITIGATION_ALPHA_FILTER.csv")
    df_af_p = df_af[df_af.dataset == "Primary_R8"].set_index(["panel", "condition", "rule", "alpha_f"])
    exact_checks = 0
    for pan in ("K", "V"):
        for pcond in ("iid", "ar"):
            for af in (1.0, 0.5, 0.25):
                for rule in ("E", "A"):
                    got = tuple(int(x) for x in agg_c[(pan, "exact", pcond, af, rule)])
                    ref = df_af_p.loc[(pan, pcond, rule, af)]
                    exp = (int(ref["TP"]), int(ref["FP"]), int(ref["TN"]), int(ref["FN"]))
                    assert got == exp, f"Exact velocity mismatch at {(pan, pcond, af, rule)}: {got} vs {exp}"
                    exact_checks += 1
    print(f"  Exact-velocity parity checks PASSED: {exact_checks}/{exact_checks}")

    rows_v = []
    for pan in ("K", "V"):
        for pcond in ("iid", "ar"):
            # Raw baseline (exact vel, alpha_f=1.0) L(50) per (pan, pcond, rule)
            base_l50 = {}
            for rule in ("E", "A"):
                _, _, _, _, _, _, _, _, _, _, bl50 = _calc_metrics(agg_c[(pan, "exact", pcond, 1.0, rule)], agg_x[(pan, "exact", pcond, 1.0, rule)])
                base_l50[rule] = bl50
            for vl in ("exact", "iid_0.5", "iid_2.0", "ar_0.5", "ar_2.0"):
                for af in (1.0, 0.5, 0.25):
                    for rule in ("E", "A"):
                        c4 = agg_c[(pan, vl, pcond, af, rule)]
                        rec, prec, fpr, mcc, W, D, H, sd, hw, l10, l50 = _calc_metrics(c4, agg_x[(pan, vl, pcond, af, rule)])
                        # Compare vs same vel_law at alpha_f=1.0 AND vs exact-vel raw baseline
                        _, _, _, _, _, _, _, _, _, _, vl_l50 = _calc_metrics(agg_c[(pan, vl, pcond, 1.0, rule)], agg_x[(pan, vl, pcond, 1.0, rule)])
                        rows_v.append({
                            "panel": pan,
                            "pos_condition": pcond,
                            "vel_noise_law": vl,
                            "alpha_f": af,
                            "rule": rule,
                            "TP": int(c4[0]),
                            "FP": int(c4[1]),
                            "TN": int(c4[2]),
                            "FN": int(c4[3]),
                            "recall_pct": round(rec, 4),
                            "fpr_pct": round(fpr, 4),
                            "MCC": round(mcc, 4),
                            "SD_pp": round(sd, 4),
                            "H_share_pct": round(hw, 2),
                            "L_lam10": round(l10, 6),
                            "L_lam50": round(l50, 6),
                            "delta_L50_vs_same_vel_raw_pct": round(100.0 * (l50 - vl_l50) / vl_l50, 2),
                            "delta_L50_vs_exact_vel_raw_pct": round(100.0 * (l50 - base_l50[rule]) / base_l50[rule], 2),
                        })
    df_vel = pd.DataFrame(rows_v)
    df_vel.to_csv(RES_DIR / "MITIGATION_ALPHA_NOISY_VEL.csv", index=False)
    print(f"  Wrote results/MITIGATION_ALPHA_NOISY_VEL.csv ({len(df_vel)} rows)")

    # 2. Run B1-CI (12,000 paired seed-cluster bootstrap on Primary_R8 & V26_Ext_R32, seed 730073)
    print(f"[B1-CI] Collecting per-seed B1 counts across 96 seed pairs (Primary_R8 + V26_Ext_R32)...")
    specs_b = (
        [("Primary_R8", 210021, 8, "K", s) for s in range(19001, 19025)]
        + [("Primary_R8", 210021, 8, "V", s) for s in range(29001, 29025)]
        + [("V26_Ext_R32", 260026, 32, "K", s) for s in range(59001, 59025)]
        + [("V26_Ext_R32", 260026, 32, "V", s) for s in range(69001, 69025)]
    )
    with Pool(n_workers) as pool:
        res_b = pool.map(_worker_seed_counts_b1, specs_b)

    # Organize seed arrays (24, 4) per (ds, panel, mech, cond, setting)
    seed_mat = {}
    for ds, pan, seed, d in res_b:
        for k, arr in d.items():
            full_k = (ds, pan) + k
            seed_mat.setdefault(full_k, []).append((seed, arr))
    for k in list(seed_mat.keys()):
        seed_mat[k] = np.array([a for _, a in sorted(seed_mat[k], key=lambda x: x[0])], dtype=np.int64)
        assert seed_mat[k].shape == (24, 4)

    # Assert exact sums against saved B1 CSVs
    df_dt = pd.read_csv(RES_DIR / "MITIGATION_DELAY_TIMER.csv").set_index(["dataset", "panel", "condition", "rule", "k_steps"])
    df_ag = pd.read_csv(RES_DIR / "MITIGATION_AOI_GUARD.csv").set_index(["dataset", "panel", "condition", "rule", "kappa_AoI"])
    df_af_i = df_af.set_index(["dataset", "panel", "condition", "rule", "alpha_f"])

    contrasts = [
        ("alpha", "iid", "0.25", "alpha_f=0.25"),
        ("alpha", "ar", "0.25", "alpha_f=0.25"),
        ("alpha", "bias", "0.25", "alpha_f=0.25"),
        ("aoi", "burst", "0.015", "kappa=0.015"),
        ("aoi", "burst", "0.030", "kappa=0.030"),
        ("delay", "iid", "k2", "k=2"),
        ("delay", "ar", "k2", "k=2"),
        ("delay", "bias", "k2", "k=2"),
    ]

    rng = np.random.default_rng(730073)
    B = 12000
    # Draw multinomial weights (B, 24) once per (ds, pan) so contrasts within panel share paired clusters
    rows_ci = []
    for ds in ("Primary_R8", "V26_Ext_R32"):
        for pan in ("K", "V"):
            wts = rng.multinomial(24, np.full(24, 1.0 / 24.0), size=B).astype(np.float64)  # (B, 24)
            for mech, cond, skey, slbl in contrasts:
                raw_m = seed_mat[(ds, pan, mech, cond, "raw")]  # (24, 4)
                mit_m = seed_mat[(ds, pan, mech, cond, skey)]  # (24, 4)
                # Verify exact sum against CSV
                if mech == "alpha":
                    ref_r = df_af_i.loc[(ds, pan, cond, "A", 0.25)]
                elif mech == "aoi":
                    ref_r = df_ag.loc[(ds, pan, cond, "A", float(skey))]
                else:
                    ref_r = df_dt.loc[(ds, pan, cond, "A", 2)]
                assert tuple(int(x) for x in mit_m.sum(axis=0)) == (int(ref_r["TP"]), int(ref_r["FP"]), int(ref_r["TN"]), int(ref_r["FN"]))

                # Point estimates
                rt, rf, rtn, rfn = [float(x) for x in raw_m.sum(axis=0)]
                mt, mf, mtn, mfn = [float(x) for x in mit_m.sum(axis=0)]
                raw_l50 = rf + 50.0 * rfn
                mit_l50 = mf + 50.0 * mfn
                obs_dl50 = 100.0 * (mit_l50 - raw_l50) / raw_l50
                obs_drec = 100.0 * (mt / (mt + mfn) - rt / (rt + rfn))
                obs_dfpr = 100.0 * (mf / (mf + mtn) - rf / (rf + rtn))

                # Bootstrap resamples: wts @ raw_m -> (B, 4)
                br = wts @ raw_m.astype(np.float64)
                bm = wts @ mit_m.astype(np.float64)
                b_raw_l50 = br[:, 1] + 50.0 * br[:, 3]
                b_mit_l50 = bm[:, 1] + 50.0 * bm[:, 3]
                valid_l = b_raw_l50 > 0
                b_dl50 = 100.0 * (b_mit_l50[valid_l] - b_raw_l50[valid_l]) / b_raw_l50[valid_l]
                valid_r = (br[:, 0] + br[:, 3]) > 0
                b_drec = 100.0 * (bm[valid_r, 0] / (bm[valid_r, 0] + bm[valid_r, 3]) - br[valid_r, 0] / (br[valid_r, 0] + br[valid_r, 3]))
                b_dfpr = 100.0 * (bm[:, 1] / (bm[:, 1] + bm[:, 2]) - br[:, 1] / (br[:, 1] + br[:, 2]))

                rows_ci.append({
                    "dataset": ds,
                    "panel": pan,
                    "mechanism": mech,
                    "condition": cond,
                    "setting": slbl,
                    "rule": "A",
                    "obs_delta_L50_pct": round(obs_dl50, 2),
                    "ci95_delta_L50_lo": round(float(np.percentile(b_dl50, 2.5)), 2),
                    "ci95_delta_L50_hi": round(float(np.percentile(b_dl50, 97.5)), 2),
                    "pct_boot_L50_improved": round(100.0 * float(np.mean(b_dl50 < 0.0)), 2),
                    "obs_delta_recall_pp": round(obs_drec, 2),
                    "ci95_delta_recall_lo": round(float(np.percentile(b_drec, 2.5)), 2),
                    "ci95_delta_recall_hi": round(float(np.percentile(b_drec, 97.5)), 2),
                    "obs_delta_fpr_pp": round(obs_dfpr, 2),
                    "ci95_delta_fpr_lo": round(float(np.percentile(b_dfpr, 2.5)), 2),
                    "ci95_delta_fpr_hi": round(float(np.percentile(b_dfpr, 97.5)), 2),
                })

    df_ci = pd.DataFrame(rows_ci)
    df_ci.to_csv(RES_DIR / "MITIGATION_CLUSTER_BOOTSTRAP.csv", index=False)
    print(f"  Wrote results/MITIGATION_CLUSTER_BOOTSTRAP.csv ({len(df_ci)} rows) in {time.perf_counter() - t0:.2f}s")
    print("\n=== B1c-vel Summary (ACLD rule A, alpha_f=0.25) ===")
    print(df_vel[(df_vel.rule == "A") & (df_vel.alpha_f == 0.25)][["panel", "pos_condition", "vel_noise_law", "recall_pct", "fpr_pct", "MCC", "SD_pp", "delta_L50_vs_same_vel_raw_pct", "delta_L50_vs_exact_vel_raw_pct"]].to_string(index=False))
    print("\n=== B1-CI Summary (ACLD rule A, Primary_R8 & V26_Ext_R32) ===")
    print(df_ci[["dataset", "panel", "mechanism", "condition", "setting", "obs_delta_L50_pct", "ci95_delta_L50_lo", "ci95_delta_L50_hi", "pct_boot_L50_improved", "obs_delta_recall_pp", "ci95_delta_recall_lo", "ci95_delta_recall_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
