"""ACLD V72_RC Experiment Runner: Prospectively Frozen Studies B1 (Constructive Mitigation) and B2 (Boundary Audits).

Implements protocols/MITIGATION_AND_BOUNDARY_PROTOCOL.md verbatim:
- B1a: Causal Alarm On-Delay / Persistence Timer (k in {1, 2, 3}) on Primary (R=8) & Out-of-Sample V26 (R=32)
- B1b: JCGM 106 AoI-Adaptive Inner Risk Guard Band (kappa_AoI in {0.000, 0.015, 0.030}) on Primary (R=8) & V26 (R=32)
- B1c: Kinematic-Aided Causal alpha-Filter (alpha_f in {1.00, 0.50, 0.25}) on Primary (R=8) & V26 (R=32)
- B2a: Distance-Decay Exponential Spatial Correlation (Lc in {0, 25, 50, 100, 200, inf} m, R=32, ns=720001)
- B2b: Informative (Boundary-Coupled) Missingness (beta in {0.0, 2.0, 4.0}, mean p=0.10, R=32, ns=720002)

All scripts resolve paths strictly relative to REV_ROOT with zero external archive dependencies.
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

REV_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REV_ROOT / "results"
EXP_DIR = REV_ROOT / "experiments"
RES_DIR.mkdir(parents=True, exist_ok=True)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import engine as eng  # noqa: E402


def _run_lengths_1d(flags: np.ndarray):
    if len(flags) == 0 or not np.any(flags):
        return []
    padded = np.empty(len(flags) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = flags.astype(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return (ends - starts).tolist()


def _wdh_from_seed_x(x_seed_list):
    """Given list over Z seeds of X_zrt shaped (R, T_elig_total), compute pooled W, D, H, SD."""
    w_vals, d_vals = [], []
    for x_rt in x_seed_list:
        if x_rt.shape[0] < 2:
            w_vals.append(0.0)
            d_vals.append(0.0)
            continue
        f_r = x_rt.sum(axis=1)
        w_vals.append(float(np.var(f_r, ddof=1)))
        d_vals.append(float(np.var(x_rt, axis=0, ddof=1).sum()))
    W = float(np.mean(w_vals))
    D = float(np.mean(d_vals))
    H = W - D
    sd = math.sqrt(max(0.0, W))
    h_share = (100.0 * H / W) if W > 1e-12 else float("nan")
    return W, D, H, sd, h_share


def _metrics_from_counts(tp, fp, tn, fn):
    rec = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    prec = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    fpr = 100.0 * fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    f1 = 200.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
    den = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (float(tp) * float(tn) - float(fp) * float(fn)) / den if den > 0 else float("nan")
    nelig = tp + fp + tn + fn
    costs = {lam: (fp + lam * fn) / nelig for lam in (10, 20, 50, 100)}
    return rec, prec, fpr, f1, mcc, costs


def _generate_exact_obs_streams(pos_all, ns, seed, R):
    """Exact SeedSequence([ns, seed, rep]).spawn(2) matching primary/V26 protocol.
    Returns dict of arrays shaped (R, 200, 50, 3) for errors/positions AND age arrays (R, 200, 50) for loss laws.
    """
    iid_e = np.empty((R, 200, 50, 3), dtype=np.float64)
    ar_e = np.empty((R, 200, 50, 3), dtype=np.float64)
    bias_e = np.empty((R, 200, 50, 3), dtype=np.float64)
    iidhold_p = np.empty((R, 200, 50, 3), dtype=np.float64)
    burst_p = np.empty((R, 200, 50, 3), dtype=np.float64)
    iidhold_age = np.zeros((R, 200, 50), dtype=np.int32)
    burst_age = np.zeros((R, 200, 50), dtype=np.int32)

    phi = 0.9
    innov = 2.0 * math.sqrt(1.0 - phi * phi)
    q01 = 0.1 * (1.0 - 0.8) / (1.0 - 0.1)

    for idx, rep in enumerate(range(1, R + 1)):
        ss = np.random.SeedSequence([ns, seed, rep])
        c1, c2 = ss.spawn(2)
        err = np.random.default_rng(c1)
        extra = np.random.default_rng(c2)

        off = extra.normal(0.0, 2.0, (50, 3))
        ar_cur = extra.normal(0.0, 2.0, (50, 3))
        lost_b = extra.random(50) < 0.1
        cache_i = pos_all[0].copy()
        cache_b = pos_all[0].copy()
        age_i = np.zeros(50, dtype=np.int32)
        age_b = np.zeros(50, dtype=np.int32)

        for t in range(200):
            z = err.normal(size=(50, 3))
            drop_i = err.random(50) < 0.1
            iid_e[idx, t] = 2.0 * z
            ar_cur = phi * ar_cur + innov * z
            ar_e[idx, t] = ar_cur
            bias_e[idx, t] = off

            lost_b = extra.random(50) < np.where(lost_b, 0.8, q01)

            keep_i = ~drop_i
            cache_i[keep_i] = pos_all[t, keep_i]
            if t == 0:
                age_i.fill(0)
            else:
                age_i = np.where(keep_i, 0, age_i + 1)
            iidhold_p[idx, t] = cache_i
            iidhold_age[idx, t] = age_i

            keep_b = ~lost_b
            cache_b[keep_b] = pos_all[t, keep_b]
            if t == 0:
                age_b.fill(0)
            else:
                age_b = np.where(keep_b, 0, age_b + 1)
            burst_p[idx, t] = cache_b
            burst_age[idx, t] = age_b

    return {
        "iid_e": iid_e,
        "ar_e": ar_e,
        "bias_e": bias_e,
        "iidhold_p": iidhold_p,
        "burst_p": burst_p,
        "iidhold_age": iidhold_age,
        "burst_age": burst_age,
    }


def _eval_full_200_steps(obs_p_rt50, vel_200, outer_sq_200, inner_sq_200):
    """Evaluate C, E, A, T over ALL 200 steps for R realizations: returns dict of (R, 200) bool arrays."""
    R = obs_p_rt50.shape[0]
    pp51 = np.zeros((R * 200, 51, 3), dtype=np.float64)
    pc51 = np.zeros((R * 200, 51, 3), dtype=np.float64)
    pp51[:, :50] = (obs_p_rt50 + 0.05 * vel_200[None]).reshape(R * 200, 50, 3)
    pc51[:, :50] = obs_p_rt50.reshape(R * 200, 50, 3)
    oo = np.tile(outer_sq_200, (R, 1, 1))
    ii = np.tile(inner_sq_200, (R, 1, 1))
    ans = eng.eval_compare_batch(pp51, pc51, oo, ii).reshape(R, 200, 6)
    return {
        "C": ans[:, :, 0] > 0.5,
        "A": ans[:, :, 1] > 0.5,
        "T": ans[:, :, 2] > 0.5,
        "E": ans[:, :, 3] > 0.5,
    }


def _eval_elig_with_custom_inner(obs_p_rt50, vel_e, outer_sq_e, inner_sq_rte):
    """Evaluate C, E, A, T on eligible steps with realization-specific inner thresholds (R, T_e, 51, 51)."""
    R, T_e = obs_p_rt50.shape[0], obs_p_rt50.shape[1]
    pp51 = np.zeros((R * T_e, 51, 3), dtype=np.float64)
    pc51 = np.zeros((R * T_e, 51, 3), dtype=np.float64)
    pp51[:, :50] = (obs_p_rt50 + 0.05 * vel_e[None]).reshape(R * T_e, 50, 3)
    pc51[:, :50] = obs_p_rt50.reshape(R * T_e, 50, 3)
    oo = np.tile(outer_sq_e, (R, 1, 1))
    ii = inner_sq_rte.reshape(R * T_e, 51, 51)
    ans = eng.eval_compare_batch(pp51, pc51, oo, ii).reshape(R, T_e, 6)
    return {
        "C": ans[:, :, 0] > 0.5,
        "A": ans[:, :, 1] > 0.5,
        "T": ans[:, :, 2] > 0.5,
        "E": ans[:, :, 3] > 0.5,
    }


def _apply_delay_timer(dec_r200: np.ndarray, k: int) -> np.ndarray:
    """Strictly causal k-step on-delay alarm: u^(k)_t = prod_{j=0}^{k-1} u_{t-j}, u_s=0 for s<0."""
    if k == 1:
        return dec_r200
    out = np.zeros_like(dec_r200, dtype=bool)
    cur = dec_r200[:, k - 1 :].copy()
    for j in range(1, k):
        cur &= dec_r200[:, k - 1 - j : -j]
    out[:, k - 1 :] = cur
    return out


# ---------------------------------------------------------------------------
# Worker for B1 (All 3 Constructive Mitigations on one seed pair, medium + dense)
# ---------------------------------------------------------------------------
def _worker_b1_seed(args):
    ds_name, panel, seed, ns, R = args
    cases_all = ["clean", "iid", "ar", "bias", "iidhold", "burst"]
    ks = [1, 2, 3]
    kappas = [0.0, 0.015, 0.030]
    alphas = [1.0, 0.50, 0.25]

    # Collect per-density structures, then combine paired densities for seed-level W/D/H
    dens_data = {}
    for dens in ("medium", "dense"):
        _, states, outer_sq, inner_sq, split = eng.simulate_primary_trajectory(panel, seed, dens)
        elig = np.flatnonzero(split[:-1] == 0)
        y = split[elig + 1] if len(elig) > 0 else np.array([], dtype=np.int32)
        pos_all = np.array([s.pos for s in states[:200]], dtype=np.float64)
        vel_all = np.array([s.vel for s in states[:200]], dtype=np.float64)
        obs = _generate_exact_obs_streams(pos_all, ns, seed, R)
        dens_data[dens] = (elig, y, pos_all, vel_all, outer_sq[:200], inner_sq[:200], obs)

    N_z = int(sum(int(np.sum(dens_data[d][1] == 0)) for d in ("medium", "dense")))

    # --- Storage dicts for this seed pair ---
    # B1a: (cond, rule, k) -> counts(4), run_lengths(list), X_zrt(R, 200)
    b1a_counts = {}
    b1a_runs = {}
    b1a_x = {}
    for cond in cases_all:
        Rc = 1 if cond == "clean" else R
        for rule in ("E", "A"):
            for k in ks:
                b1a_counts[(cond, rule, k)] = np.zeros(4, dtype=np.int64)
                b1a_runs[(cond, rule, k)] = []
                b1a_x[(cond, rule, k)] = np.zeros((Rc, 200), dtype=np.float64)

    # B1b: (cond, rule, kappa) -> counts(4), X_zrt(R, 200)
    b1b_counts = {}
    b1b_x = {}
    for cond in ("iidhold", "burst"):
        for rule in ("C", "E", "A", "T"):
            for kap in kappas:
                b1b_counts[(cond, rule, kap)] = np.zeros(4, dtype=np.int64)
                b1b_x[(cond, rule, kap)] = np.zeros((R, 200), dtype=np.float64)

    # B1c: (cond, rule, alpha) -> counts(4), run_lengths(list), X_zrt(R, 200)
    b1c_counts = {}
    b1c_runs = {}
    b1c_x = {}
    for cond in ("iid", "ar", "bias"):
        for rule in ("C", "E", "A", "T"):
            for af in alphas:
                b1c_counts[(cond, rule, af)] = np.zeros(4, dtype=np.int64)
                b1c_runs[(cond, rule, af)] = []
                b1c_x[(cond, rule, af)] = np.zeros((R, 200), dtype=np.float64)

    for dens in ("medium", "dense"):
        elig, y, pos_all, vel_all, out_200, inn_200, obs = dens_data[dens]
        if len(elig) == 0:
            continue
        is_pos = y == 1
        is_neg = y == 0
        neg_t = elig[is_neg]
        scale = 100.0 / N_z if N_z > 0 else 0.0

        # 1) B1a — Evaluate full 200 steps across all 6 conditions
        cond_obs = {
            "clean": pos_all[None],
            "iid": pos_all[None] + obs["iid_e"],
            "ar": pos_all[None] + obs["ar_e"],
            "bias": pos_all[None] + obs["bias_e"],
            "iidhold": obs["iidhold_p"],
            "burst": obs["burst_p"],
        }
        raw_full = {}
        for cond in cases_all:
            decs = _eval_full_200_steps(cond_obs[cond], vel_all, out_200, inn_200)
            raw_full[cond] = decs
            for rule in ("E", "A"):
                for k in ks:
                    dk = _apply_delay_timer(decs[rule], k)
                    de = dk[:, elig]
                    tp = int(np.sum(de[:, is_pos]))
                    fp = int(np.sum(de[:, is_neg]))
                    tn = int(np.sum(~de[:, is_neg]))
                    fn = int(np.sum(~de[:, is_pos]))
                    b1a_counts[(cond, rule, k)] += np.array([tp, fp, tn, fn], dtype=np.int64)
                    b1a_x[(cond, rule, k)][:, neg_t] += scale * de[:, is_neg]
                    # Contiguous FP runs on full 200-step grid (only eligible-negative false positives)
                    for r in range(dk.shape[0]):
                        fp_grid = np.zeros(200, dtype=bool)
                        fp_grid[neg_t] = de[r, is_neg]
                        b1a_runs[(cond, rule, k)].extend(_run_lengths_1d(fp_grid))

        # 2) B1b — AoI-Adaptive Inner Guard Band on eligible steps (iidhold, burst)
        out_e = out_200[elig]
        vel_e = vel_all[elig]
        T_e = len(elig)
        for cond, p_key, age_key in [("iidhold", "iidhold_p", "iidhold_age"), ("burst", "burst_p", "burst_age")]:
            p_e = obs[p_key][:, elig]
            age_e = obs[age_key][:, elig]  # (R, T_e, 50)
            age51 = np.zeros((R, T_e, 51), dtype=np.int32)
            age51[:, :, :50] = age_e
            pair_age = np.maximum(age51[:, :, :, None], age51[:, :, None, :])  # (R, T_e, 51, 51)
            for kap in kappas:
                if kap == 0.0:
                    decs_e = {r: raw_full[cond][r][:, elig] for r in ("C", "E", "A", "T")}
                else:
                    frac = np.maximum(0.50, 0.97 - kap * pair_age)
                    inn_rte = (frac * frac) * out_e[None, :, :, :]
                    decs_e = _eval_elig_with_custom_inner(p_e, vel_e, out_e, inn_rte)
                for rule in ("C", "E", "A", "T"):
                    de = decs_e[rule]
                    tp = int(np.sum(de[:, is_pos]))
                    fp = int(np.sum(de[:, is_neg]))
                    tn = int(np.sum(~de[:, is_neg]))
                    fn = int(np.sum(~de[:, is_pos]))
                    b1b_counts[(cond, rule, kap)] += np.array([tp, fp, tn, fn], dtype=np.int64)
                    b1b_x[(cond, rule, kap)][:, neg_t] += scale * de[:, is_neg]

        # 3) B1c — Kinematic-Aided Causal alpha-Filter (iid, ar, bias)
        # Note: p_bar_t = (1-af)*(p_bar_{t-1} + h*v_t) + af*p_tilde_t
        # Since p_t = p_{t-1} + h*v_t identically, filtered error satisfies e_bar_t = (1-af)*e_bar_{t-1} + af*e_t, e_bar_0 = e_0!
        for cond, e_key in [("iid", "iid_e"), ("ar", "ar_e"), ("bias", "bias_e")]:
            e_raw = obs[e_key]  # (R, 200, 50, 3)
            for af in alphas:
                if af == 1.0:
                    decs_e = {r: raw_full[cond][r][:, elig] for r in ("C", "E", "A", "T")}
                else:
                    # Compute coordinate recursion explicitly so we also test numerical equivalence vs e_bar recursion
                    p_tilde = pos_all[None] + e_raw
                    p_bar = np.empty_like(p_tilde)
                    p_bar[:, 0] = p_tilde[:, 0]
                    for t in range(1, 200):
                        p_bar[:, t] = (1.0 - af) * (p_bar[:, t - 1] + 0.05 * vel_all[t]) + af * p_tilde[:, t]
                    decs_e = _eval_elig_with_custom_inner(
                        p_bar[:, elig], vel_e, out_e, np.broadcast_to(inn_200[elig][None], (R, T_e, 51, 51)).copy()
                    )
                for rule in ("C", "E", "A", "T"):
                    de = decs_e[rule]
                    tp = int(np.sum(de[:, is_pos]))
                    fp = int(np.sum(de[:, is_neg]))
                    tn = int(np.sum(~de[:, is_neg]))
                    fn = int(np.sum(~de[:, is_pos]))
                    b1c_counts[(cond, rule, af)] += np.array([tp, fp, tn, fn], dtype=np.int64)
                    b1c_x[(cond, rule, af)][:, neg_t] += scale * de[:, is_neg]
                    for r in range(R):
                        fp_grid = np.zeros(200, dtype=bool)
                        fp_grid[neg_t] = de[r, is_neg]
                        b1c_runs[(cond, rule, af)].extend(_run_lengths_1d(fp_grid))

    return ds_name, panel, seed, b1a_counts, b1a_runs, b1a_x, b1b_counts, b1b_x, b1c_counts, b1c_runs, b1c_x


# ---------------------------------------------------------------------------
# Worker for B2a: Distance-Decay Exponential Spatial Correlation (ns=720001, R=32)
# ---------------------------------------------------------------------------
def _worker_b2a_seed(args):
    panel, seed = args
    R = 32
    ns = 720001
    lcs = [0.0, 25.0, 50.0, 100.0, 200.0, float("inf")]
    conds = ["iid", "ar", "bias"]

    dens_data = {}
    for dens in ("medium", "dense"):
        _, states, outer_sq, inner_sq, split = eng.simulate_primary_trajectory(panel, seed, dens)
        elig = np.flatnonzero(split[:-1] == 0)
        y = split[elig + 1] if len(elig) > 0 else np.array([], dtype=np.int32)
        pos_all = np.array([s.pos for s in states[:200]], dtype=np.float64)
        vel_all = np.array([s.vel for s in states[:200]], dtype=np.float64)
        dens_data[dens] = (elig, y, pos_all, vel_all, outer_sq[:200], inner_sq[:200])

    N_z = int(sum(int(np.sum(dens_data[d][1] == 0)) for d in ("medium", "dense")))

    # Draw base unit-marginal latent streams U (R, 200, 50, 3) once per seed pair (paired across densities & Lc)
    phi = 0.9
    innov = math.sqrt(1.0 - phi * phi)
    U_iid = np.empty((R, 200, 50, 3), dtype=np.float64)
    U_ar = np.empty((R, 200, 50, 3), dtype=np.float64)
    U_bias = np.empty((R, 200, 50, 3), dtype=np.float64)
    for rep in range(R):
        ss = np.random.SeedSequence([ns, seed, rep])
        c1, c2 = ss.spawn(2)
        g1 = np.random.default_rng(c1)
        g2 = np.random.default_rng(c2)
        ar_c = g2.normal(0.0, 1.0, (50, 3))
        b_c = g2.normal(0.0, 1.0, (50, 3))
        for t in range(200):
            z = g1.normal(0.0, 1.0, (50, 3))
            U_iid[rep, t] = z
            ar_c = phi * ar_c + innov * z
            U_ar[rep, t] = ar_c
            U_bias[rep, t] = b_c
    U_map = {"iid": U_iid, "ar": U_ar, "bias": U_bias}

    counts = {(lc, c): np.zeros(4, dtype=np.int64) for lc in lcs for c in conds}
    x_seed = {(lc, c): np.zeros((R, 200), dtype=np.float64) for lc in lcs for c in conds}
    corr_sum = {lc: 0.0 for lc in lcs}
    corr_cnt = {lc: 0 for lc in lcs}

    for dens in ("medium", "dense"):
        elig, y, pos_all, vel_all, out_200, inn_200 = dens_data[dens]
        if len(elig) == 0:
            continue
        T_e = len(elig)
        is_pos = y == 1
        is_neg = y == 0
        neg_t = elig[is_neg]
        scale = 100.0 / N_z if N_z > 0 else 0.0

        # Pairwise true aerial distances on eligible times: (T_e, 50, 50)
        p_e = pos_all[elig]
        vel_e = vel_all[elig]
        out_e = out_200[elig]
        inn_e = inn_200[elig]
        diff = p_e[:, :, None, :] - p_e[:, None, :, :]
        dist_e = np.sqrt(np.sum(diff * diff, axis=-1))  # (T_e, 50, 50)
        triu_mask = np.triu(np.ones((50, 50), dtype=bool), k=1)

        for lc in lcs:
            # Build spatial factor C_e: (T_e, 50, 50)
            if lc == 0.0:
                corr_cnt[lc] += int(np.sum((dist_e <= 100.0) & triu_mask[None]))
                C_e = None
            elif math.isinf(lc):
                m100 = (dist_e <= 100.0) & triu_mask[None]
                cnt = int(np.sum(m100))
                corr_sum[lc] += float(cnt)
                corr_cnt[lc] += cnt
                C_e = "common"
            else:
                Rmat = np.exp(-dist_e / lc)
                m100 = (dist_e <= 100.0) & triu_mask[None]
                corr_sum[lc] += float(np.sum(Rmat[m100]))
                corr_cnt[lc] += int(np.sum(m100))
                C_e = np.empty_like(Rmat)
                eye50 = np.eye(50, dtype=np.float64) * 1e-12
                for ti in range(T_e):
                    C_e[ti] = np.linalg.cholesky(Rmat[ti] + eye50)

            for cond in conds:
                U_e = U_map[cond][:, elig]  # (R, T_e, 50, 3)
                if C_e is None:
                    E_e = 2.0 * U_e
                elif isinstance(C_e, str):
                    # Common-mode translation using node-0 standard normal vector broadcast across all 50 UAVs
                    E_e = 2.0 * np.broadcast_to(U_e[:, :, 0:1, :], (R, T_e, 50, 3))
                else:
                    # E_e[r, t] = 2.0 * C_e[t] @ U_e[r, t]
                    E_e = 2.0 * np.einsum("tij,rtjk->rtik", C_e, U_e)

                pred51 = np.zeros((R, T_e, 51, 3), dtype=np.float64)
                pred51[:, :, :50, :] = p_e[None] + E_e + 0.05 * vel_e[None]
                res = eng.eval_replay_batch(pred51, out_e, inn_e)  # (R, T_e, 3) -> [C, A, T]
                dec_A = res[:, :, 1] > 0
                counts[(lc, cond)] += np.array([
                    int(np.sum(dec_A[:, is_pos])),
                    int(np.sum(dec_A[:, is_neg])),
                    int(np.sum(~dec_A[:, is_neg])),
                    int(np.sum(~dec_A[:, is_pos])),
                ], dtype=np.int64)
                x_seed[(lc, cond)][:, neg_t] += scale * dec_A[:, is_neg]

    return panel, seed, counts, x_seed, corr_sum, corr_cnt


# ---------------------------------------------------------------------------
# Worker for B2b: Informative (Boundary-Coupled) Missingness (ns=720002, R=32)
# ---------------------------------------------------------------------------
def _solve_beta0_for_mean_p(s_norm: np.ndarray, elig: np.ndarray, beta: float, target_p: float = 0.10) -> np.ndarray:
    """Solve beta0 by bisection so mean(clip(sigmoid(beta0 + beta*s_norm[elig]), 0, 0.90)) == target_p."""
    if beta == 0.0:
        return np.full_like(s_norm, target_p, dtype=np.float64)
    s_cal = s_norm[elig] if len(elig) > 0 else s_norm
    lo, hi = -25.0, 25.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        z = np.clip(mid + beta * s_cal, -40.0, 40.0)
        p = np.minimum(0.90, 1.0 / (1.0 + np.exp(-z)))
        if float(p.mean()) < target_p:
            lo = mid
        else:
            hi = mid
    z_all = np.clip(0.5 * (lo + hi) + beta * s_norm, -40.0, 40.0)
    return np.minimum(0.90, 1.0 / (1.0 + np.exp(-z_all)))


def _worker_b2b_seed(args):
    panel, seed = args
    R = 32
    ns = 720002
    betas = [0.0, 2.0, 4.0]
    conds = ["iidhold", "burst"]

    dens_data = {}
    for dens in ("medium", "dense"):
        _, states, outer_sq, inner_sq, split = eng.simulate_primary_trajectory(panel, seed, dens)
        elig = np.flatnonzero(split[:-1] == 0)
        y = split[elig + 1] if len(elig) > 0 else np.array([], dtype=np.int32)
        pos_all = np.array([s.pos for s in states[:200]], dtype=np.float64)
        vel_all = np.array([s.vel for s in states[:200]], dtype=np.float64)

        # Compute per-(t, i) nearest-neighbor distance (including ground station at origin!) -> (200, 50)
        pos51 = np.zeros((200, 51, 3), dtype=np.float64)
        pos51[:, :50, :] = pos_all
        diff = pos51[:, :50, None, :] - pos51[:, None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))  # (200, 50, 51)
        idx50 = np.arange(50)
        dist[:, idx50, idx50] = np.inf
        dmin = np.min(dist, axis=-1)  # (200, 50)
        # Standardize boundary exposure on eligible steps so mean eligible loss matches 10.0% identically across panels
        if len(elig) > 0:
            mu_d = float(dmin[elig].mean())
            sd_d = float(dmin[elig].std())
        else:
            mu_d = float(dmin.mean())
            sd_d = float(dmin.std())
        s_norm = np.clip((dmin - mu_d) / max(sd_d, 1e-9), -3.0, 3.0)

        # Identify which aerial nodes sit on the disconnecting boundary at true onset transitions (y == 1)
        onset_boundary_mask = np.zeros((200, 50), dtype=bool)
        for idx_e in np.flatnonzero(y == 1):
            t_on = int(elig[idx_e])
            # Node with largest nearest-neighbor distance at t_on+1 (isolated or boundary node)
            p_next = np.zeros((51, 3), dtype=np.float64)
            p_next[:50] = states[t_on + 1].pos
            dn = np.sqrt(np.sum((p_next[:50, None, :] - p_next[None, :, :]) ** 2, axis=-1))
            dn[idx50, idx50] = np.inf
            # Mark top-5 most isolated aerial nodes (or any node disconnected from GS in next step)
            dmin_next = np.min(dn, axis=-1)
            top_nodes = np.argsort(dmin_next)[-5:]
            onset_boundary_mask[t_on, top_nodes] = True

        dens_data[dens] = (elig, y, pos_all, vel_all, outer_sq[:200], inner_sq[:200], s_norm, onset_boundary_mask)

    N_z = int(sum(int(np.sum(dens_data[d][1] == 0)) for d in ("medium", "dense")))

    counts = {(b, c, r): np.zeros(4, dtype=np.int64) for b in betas for c in conds for r in ("E", "A")}
    x_seed = {(b, c, r): np.zeros((R, 200), dtype=np.float64) for b in betas for c in conds for r in ("E", "A")}
    diag = {(b, c): np.zeros(6, dtype=np.float64) for b in betas for c in conds}
    # diag: [loss_cnt, tot_nt, onset_loss_cnt, onset_nt, sum_age_steps, cnt_age_ge2]

    # Pre-draw uniform random arrays (R, 200, 50) once per seed pair (paired across densities & betas)
    U_iid = np.empty((R, 200, 50), dtype=np.float64)
    U_b0 = np.empty((R, 50), dtype=np.float64)
    U_bt = np.empty((R, 200, 50), dtype=np.float64)
    for rep in range(R):
        ss = np.random.SeedSequence([ns, seed, rep])
        c1, c2 = ss.spawn(2)
        g1 = np.random.default_rng(c1)
        g2 = np.random.default_rng(c2)
        U_iid[rep] = g1.random((200, 50))
        U_b0[rep] = g2.random(50)
        U_bt[rep] = g2.random((200, 50))

    a_cont = 0.80
    for dens in ("medium", "dense"):
        elig, y, pos_all, vel_all, out_200, inn_200, s_norm, onset_bmask = dens_data[dens]
        if len(elig) == 0:
            continue
        T_e = len(elig)
        is_pos = y == 1
        is_neg = y == 0
        neg_t = elig[is_neg]
        scale = 100.0 / N_z if N_z > 0 else 0.0
        vel_e = vel_all[elig]
        out_e = out_200[elig]
        inn_e = inn_200[elig]

        for beta in betas:
            p_mat = _solve_beta0_for_mean_p(s_norm, elig, beta, target_p=0.10)  # (200, 50)
            q01_mat = np.minimum(0.99, p_mat * (1.0 - a_cont) / np.maximum(1.0 - p_mat, 1e-6))

            for cond in conds:
                obs_p = np.empty((R, T_e, 50, 3), dtype=np.float64)
                for rep in range(R):
                    cache = pos_all[0].copy()
                    age = np.zeros(50, dtype=np.int32)
                    lost = (U_b0[rep] < p_mat[0]) if cond == "burst" else None
                    elig_ptr = 0
                    for t in range(200):
                        if cond == "iidhold":
                            drop = U_iid[rep, t] < p_mat[t]
                        else:
                            if t > 0:
                                u = U_bt[rep, t]
                                lost = np.where(lost, u < a_cont, u < q01_mat[t])
                            drop = lost
                        keep = ~drop
                        cache[keep] = pos_all[t, keep]
                        age = np.where(keep, 0, age + 1)
                        if elig_ptr < T_e and elig[elig_ptr] == t:
                            obs_p[rep, elig_ptr] = cache
                            diag[(beta, cond)][0] += float(np.sum(drop))
                            diag[(beta, cond)][1] += 50.0
                            if np.any(onset_bmask[t]):
                                diag[(beta, cond)][2] += float(np.sum(drop[onset_bmask[t]]))
                                diag[(beta, cond)][3] += float(np.sum(onset_bmask[t]))
                            diag[(beta, cond)][4] += float(np.sum(age))
                            diag[(beta, cond)][5] += float(np.sum(age >= 2))
                            elig_ptr += 1

                decs_e = _eval_elig_with_custom_inner(
                    obs_p, vel_e, out_e, np.broadcast_to(inn_e[None], (R, T_e, 51, 51)).copy()
                )
                for rule in ("E", "A"):
                    de = decs_e[rule]
                    counts[(beta, cond, rule)] += np.array([
                        int(np.sum(de[:, is_pos])),
                        int(np.sum(de[:, is_neg])),
                        int(np.sum(~de[:, is_neg])),
                        int(np.sum(~de[:, is_pos])),
                    ], dtype=np.int64)
                    x_seed[(beta, cond, rule)][:, neg_t] += scale * de[:, is_neg]

    return panel, seed, counts, x_seed, diag


def _run_b2b(n_workers: int):
    t_b2b = time.perf_counter()
    p_specs = [("K", s) for s in range(19001, 19025)] + [("V", s) for s in range(29001, 29025)]
    with Pool(n_workers) as pool:
        b2b_res = pool.map(_worker_b2b_seed, p_specs)

    b2b_rows = []
    for panel in ("K", "V"):
        sub = [x for x in b2b_res if x[0] == panel]
        for beta in (0.0, 2.0, 4.0):
            for cond in ("iidhold", "burst"):
                dsum = sum(x[4][(beta, cond)] for x in sub)
                real_loss = 100.0 * dsum[0] / dsum[1]
                onset_loss = 100.0 * dsum[2] / dsum[3] if dsum[3] > 0 else float("nan")
                mean_age_ms = 50.0 * dsum[4] / dsum[1]
                age_ge100 = 100.0 * dsum[5] / dsum[1]
                for rule in ("E", "A"):
                    arr = sum(x[2][(beta, cond, rule)] for x in sub)
                    tp, fp, tn, fn = map(int, arr)
                    rec, prec, fpr, f1, mcc, _ = _metrics_from_counts(tp, fp, tn, fn)
                    W, D, H, sd, h_sh = _wdh_from_seed_x([x[3][(beta, cond, rule)] for x in sub])
                    b2b_rows.append((
                        panel, beta, cond, rule,
                        round(real_loss, 3), round(onset_loss, 2), round(mean_age_ms, 2), round(age_ge100, 2),
                        tp, fp, tn, fn, round(rec, 4), round(prec, 4), round(fpr, 4), round(mcc, 4),
                        round(W, 4), round(D, 4), round(H, 4), round(sd, 4),
                        round(h_sh, 2) if math.isfinite(h_sh) else float("nan"),
                    ))

    pd.DataFrame(b2b_rows, columns=[
        "panel", "beta_coupling", "condition", "rule",
        "realized_loss_pct", "onset_node_loss_pct", "mean_age_ms", "age_ge_100ms_pct",
        "TP", "FP", "TN", "FN", "recall_pct", "precision_pct", "fpr_pct", "MCC",
        "W", "D", "H", "SD_pp", "H_share_pct",
    ]).to_csv(RES_DIR / "INFORMATIVE_MISSINGNESS.csv", index=False)
    print(f"B2b (Informative Missingness) completed in {time.perf_counter() - t_b2b:.2f}s (24 rows).")


def main():
    eng.get_lib()  # Compile once before worker processes load the shared library.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-b2b", action="store_true", help="Run only B2b informative missingness.")
    cli = ap.parse_args()
    t0 = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    print(f"=== ACLD V72_RC B1 (Mitigation) & B2 (Boundary Audits) ({n_workers} workers) ===")

    # Ensure C kernel is precompiled cleanly before multiprocessing
    eng.compile_kernels()

    if cli.only_b2b:
        _run_b2b(n_workers)
        return

    # =========================================================================
    # STUDY B1: Primary (R=8, ns=210021) + Out-of-Sample V26 (R=32, ns=260026)
    # =========================================================================
    t_b1 = time.perf_counter()
    b1_specs = (
        [("Primary_R8", "K", s, 210021, 8) for s in range(19001, 19025)]
        + [("Primary_R8", "V", s, 210021, 8) for s in range(29001, 29025)]
        + [("V26_Ext_R32", "K", s, 260026, 32) for s in range(59001, 59025)]
        + [("V26_Ext_R32", "V", s, 260026, 32) for s in range(69001, 69025)]
    )
    with Pool(n_workers) as pool:
        b1_res = pool.map(_worker_b1_seed, b1_specs)

    # Load authoritative baseline tables for strict exactness assertions!
    op_prim = pd.read_csv(RES_DIR / "OPERATING_POINT_COMPARISON.csv").set_index(["panel", "condition", "rule"])
    op_v26 = pd.read_csv(RES_DIR / "V26_EXTENSION_POOLED_METRICS.csv").set_index(["panel", "condition", "rule"])

    b1a_rows, b1b_rows, b1c_rows = [], [], []
    exact_checks = 0

    for ds_name, ref_df in [("Primary_R8", op_prim), ("V26_Ext_R32", op_v26)]:
        for panel in ("K", "V"):
            sub = [x for x in b1_res if x[0] == ds_name and x[1] == panel]

            # --- B1a: Delay Timer ---
            for cond in ("clean", "iid", "ar", "bias", "iidhold", "burst"):
                for rule in ("E", "A"):
                    for k in (1, 2, 3):
                        arr = sum(x[3][(cond, rule, k)] for x in sub)
                        tp, fp, tn, fn = map(int, arr)
                        if k == 1:
                            sr = ref_df.loc[(panel, cond, rule)]
                            assert (tp, fp, tn, fn) == (int(sr.TP), int(sr.FP), int(sr.TN), int(sr.FN)), (
                                f"B1a k=1 mismatch {(ds_name, panel, cond, rule)}: got {(tp,fp,tn,fn)}"
                            )
                            exact_checks += 1
                        rec, prec, fpr, f1, mcc, costs = _metrics_from_counts(tp, fp, tn, fn)
                        W, D, H, sd, h_sh = _wdh_from_seed_x([x[5][(cond, rule, k)] for x in sub])
                        runs = []
                        for x in sub:
                            runs.extend(x[4][(cond, rule, k)])
                        if runs:
                            ra = np.array(runs, dtype=np.float64)
                            mean_ms = float(ra.mean() * 50.0)
                            p95_ms = float(np.percentile(ra, 95) * 50.0)
                            pct_ge150 = float(100.0 * np.sum(ra[ra >= 3]) / np.sum(ra))
                        else:
                            mean_ms, p95_ms, pct_ge150 = 0.0, 0.0, 0.0
                        b1a_rows.append((
                            ds_name, panel, cond, rule, k, tp, fp, tn, fn,
                            round(rec, 4), round(prec, 4) if math.isfinite(prec) else float("nan"),
                            round(fpr, 4), round(f1, 4) if math.isfinite(f1) else float("nan"),
                            round(mcc, 4) if math.isfinite(mcc) else float("nan"),
                            round(W, 4), round(D, 4), round(H, 4), round(sd, 4),
                            round(h_sh, 2) if math.isfinite(h_sh) else float("nan"),
                            round(mean_ms, 2), round(p95_ms, 1), round(pct_ge150, 2),
                            round(costs[10], 6), round(costs[20], 6), round(costs[50], 6), round(costs[100], 6),
                        ))

            # --- B1b: AoI-Adaptive Guard Band ---
            for cond in ("iidhold", "burst"):
                for rule in ("C", "E", "A", "T"):
                    base_ct = None
                    for kap in (0.0, 0.015, 0.030):
                        arr = sum(x[6][(cond, rule, kap)] for x in sub)
                        tp, fp, tn, fn = map(int, arr)
                        if kap == 0.0:
                            base_ct = (tp, fp, tn, fn)
                            sr = ref_df.loc[(panel, cond, rule)]
                            assert base_ct == (int(sr.TP), int(sr.FP), int(sr.TN), int(sr.FN))
                            exact_checks += 1
                        elif rule in ("C", "T"):
                            assert (tp, fp, tn, fn) == base_ct, f"B1b invariant broken for {rule}!"
                        rec, prec, fpr, f1, mcc, costs = _metrics_from_counts(tp, fp, tn, fn)
                        W, D, H, sd, h_sh = _wdh_from_seed_x([x[7][(cond, rule, kap)] for x in sub])
                        if rule in ("E", "A"):
                            b1b_rows.append((
                                ds_name, panel, cond, rule, kap, tp, fp, tn, fn,
                                round(rec, 4), round(prec, 4) if math.isfinite(prec) else float("nan"),
                                round(fpr, 4), round(f1, 4) if math.isfinite(f1) else float("nan"),
                                round(mcc, 4) if math.isfinite(mcc) else float("nan"),
                                round(W, 4), round(D, 4), round(H, 4), round(sd, 4),
                                round(h_sh, 2) if math.isfinite(h_sh) else float("nan"),
                                round(costs[10], 6), round(costs[20], 6), round(costs[50], 6), round(costs[100], 6),
                            ))

            # --- B1c: Kinematic-Aided Causal alpha-Filter ---
            for cond in ("iid", "ar", "bias"):
                for rule in ("C", "E", "A", "T"):
                    base_bias = None
                    for af in (1.0, 0.50, 0.25):
                        arr = sum(x[8][(cond, rule, af)] for x in sub)
                        tp, fp, tn, fn = map(int, arr)
                        if af == 1.0:
                            base_bias = (tp, fp, tn, fn)
                            sr = ref_df.loc[(panel, cond, rule)]
                            assert base_bias == (int(sr.TP), int(sr.FP), int(sr.TN), int(sr.FN))
                            exact_checks += 1
                        elif cond == "bias":
                            assert (tp, fp, tn, fn) == base_bias, (
                                f"B1c fixed-offset exact invariance violated at {(ds_name, panel, rule, af)}: {(tp,fp,tn,fn)} vs {base_bias}"
                            )
                            exact_checks += 1
                        rec, prec, fpr, f1, mcc, costs = _metrics_from_counts(tp, fp, tn, fn)
                        W, D, H, sd, h_sh = _wdh_from_seed_x([x[10][(cond, rule, af)] for x in sub])
                        runs = []
                        for x in sub:
                            runs.extend(x[9][(cond, rule, af)])
                        if runs:
                            ra = np.array(runs, dtype=np.float64)
                            mean_ms = float(ra.mean() * 50.0)
                            pct_ge150 = float(100.0 * np.sum(ra[ra >= 3]) / np.sum(ra))
                        else:
                            mean_ms, pct_ge150 = 0.0, 0.0
                        b1c_rows.append((
                            ds_name, panel, cond, rule, af, tp, fp, tn, fn,
                            round(rec, 4), round(prec, 4) if math.isfinite(prec) else float("nan"),
                            round(fpr, 4), round(f1, 4) if math.isfinite(f1) else float("nan"),
                            round(mcc, 4) if math.isfinite(mcc) else float("nan"),
                            round(W, 4), round(D, 4), round(H, 4), round(sd, 4),
                            round(h_sh, 2) if math.isfinite(h_sh) else float("nan"),
                            round(mean_ms, 2), round(pct_ge150, 2),
                            round(costs[10], 6), round(costs[20], 6), round(costs[50], 6), round(costs[100], 6),
                        ))

    pd.DataFrame(b1a_rows, columns=[
        "dataset", "panel", "condition", "rule", "k_steps", "TP", "FP", "TN", "FN",
        "recall_pct", "precision_pct", "fpr_pct", "F1_pct", "MCC",
        "W", "D", "H", "SD_pp", "H_share_pct", "mean_fp_run_ms", "P95_fp_run_ms", "pct_fp_ge_150ms",
        "L_lam10", "L_lam20", "L_lam50", "L_lam100",
    ]).to_csv(RES_DIR / "MITIGATION_DELAY_TIMER.csv", index=False)

    pd.DataFrame(b1b_rows, columns=[
        "dataset", "panel", "condition", "rule", "kappa_AoI", "TP", "FP", "TN", "FN",
        "recall_pct", "precision_pct", "fpr_pct", "F1_pct", "MCC",
        "W", "D", "H", "SD_pp", "H_share_pct", "L_lam10", "L_lam20", "L_lam50", "L_lam100",
    ]).to_csv(RES_DIR / "MITIGATION_AOI_GUARD.csv", index=False)

    pd.DataFrame(b1c_rows, columns=[
        "dataset", "panel", "condition", "rule", "alpha_f", "TP", "FP", "TN", "FN",
        "recall_pct", "precision_pct", "fpr_pct", "F1_pct", "MCC",
        "W", "D", "H", "SD_pp", "H_share_pct", "mean_fp_run_ms", "pct_fp_ge_150ms",
        "L_lam10", "L_lam20", "L_lam50", "L_lam100",
    ]).to_csv(RES_DIR / "MITIGATION_ALPHA_FILTER.csv", index=False)

    print(f"B1 completed in {time.perf_counter() - t_b1:.2f}s | Exact baseline & bias-invariance checks passed: {exact_checks}")

    # =========================================================================
    # STUDY B2a: Distance-Decay Exponential Spatial Correlation (ns=720001, R=32)
    # =========================================================================
    t_b2a = time.perf_counter()
    p_specs = [("K", s) for s in range(19001, 19025)] + [("V", s) for s in range(29001, 29025)]
    with Pool(n_workers) as pool:
        b2a_res = pool.map(_worker_b2a_seed, p_specs)

    b2a_rows = []
    for panel in ("K", "V"):
        sub = [x for x in b2a_res if x[0] == panel]
        for lc in (0.0, 25.0, 50.0, 100.0, 200.0, float("inf")):
            tot_c = sum(x[4][lc] for x in sub)
            tot_n = sum(x[5][lc] for x in sub)
            mean_rho100 = tot_c / tot_n if tot_n > 0 else 0.0
            lc_str = "inf" if math.isinf(lc) else f"{int(lc)}"
            for cond in ("iid", "ar", "bias"):
                arr = sum(x[2][(lc, cond)] for x in sub)
                tp, fp, tn, fn = map(int, arr)
                rec, prec, fpr, f1, mcc, _ = _metrics_from_counts(tp, fp, tn, fn)
                W, D, H, sd, h_sh = _wdh_from_seed_x([x[3][(lc, cond)] for x in sub])
                b2a_rows.append((
                    panel, lc_str, cond, round(mean_rho100, 4), tp, fp, tn, fn,
                    round(rec, 4), round(fpr, 4), round(W, 4), round(D, 4), round(H, 4),
                    round(sd, 4), round(h_sh, 2) if math.isfinite(h_sh) else float("nan"),
                ))

    pd.DataFrame(b2a_rows, columns=[
        "panel", "Lc_m", "condition", "mean_pair_corr_within_100m", "TP", "FP", "TN", "FN",
        "recall_pct", "fpr_pct", "W", "D", "H", "SD_pp", "H_share_pct",
    ]).to_csv(RES_DIR / "DISTANCE_DECAY_SPATIAL.csv", index=False)
    print(f"B2a (Distance-Decay Spatial Correlation) completed in {time.perf_counter() - t_b2a:.2f}s (36 rows).")

    # =========================================================================
    # STUDY B2b: Informative (Boundary-Coupled) Missingness (ns=720002, R=32)
    # =========================================================================
    _run_b2b(n_workers)
    print(f"=== ALL V72_RC B1 & B2 EXPERIMENTS FINISHED IN {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
