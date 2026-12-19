"""Shared verified simulation and compiled C graph-kernel engine for ACLD revision experiments."""
import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.special import gammainccinv

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

VENDOR_DIR = Path(__file__).resolve().parent / "vendor_trusted"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

import core as c  # noqa: E402


def compile_kernels() -> Path:
    """Compile trusted graph_kernel.c and comparator.c into one shared library."""
    ext = ".dll" if platform.system() == "Windows" else ".so"
    cache_dir = Path(os.environ["ACLD_KERNEL_CACHE_DIR"]) if "ACLD_KERNEL_CACHE_DIR" in os.environ else VENDOR_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_lib = cache_dir / f"acld_kernels{ext}"
    if out_lib.exists():
        return out_lib
    gk = VENDOR_DIR / "graph_kernel.c"
    comp = VENDOR_DIR / "comparator.c"
    cmd = ["gcc", "-O3", "-shared"]
    if platform.system() != "Windows":
        cmd.append("-fPIC")
    cmd += [str(gk), str(comp), "-o", str(out_lib), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Kernel compile failed: {res.stderr}")
    return out_lib


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib_path = compile_kernels()
        lib = ctypes.CDLL(str(lib_path))
        lib.graph51.argtypes = [ctypes.c_void_p] * 4
        lib.graph51.restype = None
        lib.replay_batch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int]
        lib.replay_batch.restype = None
        lib.compare_batch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int]
        lib.compare_batch.restype = None
        _LIB = lib
    return _LIB


def compute_thresholds_sq(model: c.ACLDCore, s: c.SwarmState):
    """Exact squared outer/inner threshold matrices (51x51) matching run_kinematic.py & core.py."""
    cfg = model.cfg
    d = model._pairwise_uav_dist(s.pos)
    _, mi, ma = model.adaptive_threshold_uav_uav(s, d)
    _, migs, mags = model.adaptive_threshold_uav_gs(s, d)
    r = cfg.d_0 * (cfg.snr_0_lin * gammainccinv(cfg.m_fading, cfg.p_min) / (cfg.m_fading * cfg.gamma_0_lin)) ** (1.0 / cfg.path_loss_exp)
    gs = cfg.d_0 * (cfg.gs_snr_0_lin * gammainccinv(cfg.gs_m_fading, cfg.p_min) / (cfg.gs_m_fading * cfg.gamma_0_lin)) ** (1.0 / cfg.gs_path_loss_exp)
    a = np.zeros((51, 51), dtype=np.float64)
    b = np.zeros((51, 51), dtype=np.float64)
    a[:50, :50] = np.minimum(ma, r)
    b[:50, :50] = np.minimum(mi, r)
    a[50, :50] = a[:50, 50] = np.minimum(mags, gs)
    b[50, :50] = b[:50, 50] = np.minimum(migs, gs)
    return a * a, b * b


def make_model(seed: int, density: str) -> c.ACLDCore:
    cfg = c.ACLDConfig(
        n_uavs=50,
        include_ground_station=True,
        density_scale_mode=density,
        jnr_db=None,
        alpha=0.0,
        beta=0.10,
        gamma=0.20,
        delta=0.10,
        zeta=0.05,
        risk_band_fraction=0.97,
        seed=seed,
    )
    return c.ACLDCore(cfg)


def eval_graph51(pos51: np.ndarray, outer_sq: np.ndarray, inner_sq: np.ndarray):
    lib = get_lib()
    p = np.ascontiguousarray(pos51, dtype=np.float64)
    o = np.ascontiguousarray(outer_sq, dtype=np.float64)
    i = np.ascontiguousarray(inner_sq, dtype=np.float64)
    ans = np.zeros(3, dtype=np.int32)
    lib.graph51(p.ctypes.data, o.ctypes.data, i.ctypes.data, ans.ctypes.data)
    return int(ans[0]), int(ans[1]), int(ans[2])


def eval_replay_batch(pos_rt: np.ndarray, outer_t: np.ndarray, inner_t: np.ndarray) -> np.ndarray:
    """pos_rt: (R, T, 51, 3), outer_t/inner_t: (T, 51, 51) -> returns (R, T, 3) int32 [C, A, T]."""
    lib = get_lib()
    R, T = pos_rt.shape[0], pos_rt.shape[1]
    p = np.ascontiguousarray(pos_rt, dtype=np.float64)
    o = np.ascontiguousarray(outer_t, dtype=np.float64)
    i = np.ascontiguousarray(inner_t, dtype=np.float64)
    ans = np.empty((R, T, 3), dtype=np.int32)
    lib.replay_batch(p.ctypes.data, o.ctypes.data, i.ctypes.data, ans.ctypes.data, int(R), int(T))
    return ans


def eval_compare_batch(pos_pred: np.ndarray, pos_cur: np.ndarray, outer_t: np.ndarray, inner_t: np.ndarray) -> np.ndarray:
    """All inputs have leading batch axis M -> returns (M, 6) float64 [C, A, T, E, margin, C_curr]."""
    lib = get_lib()
    M = pos_pred.shape[0]
    pp = np.ascontiguousarray(pos_pred, dtype=np.float64)
    pc = np.ascontiguousarray(pos_cur, dtype=np.float64)
    o = np.ascontiguousarray(outer_t, dtype=np.float64)
    i = np.ascontiguousarray(inner_t, dtype=np.float64)
    ans = np.empty((M, 6), dtype=np.float64)
    lib.compare_batch(pp.ctypes.data, pc.ctypes.data, o.ctypes.data, i.ctypes.data, ans.ctypes.data, int(M))
    return ans


def simulate_primary_trajectory(panel: str, seed: int, density: str):
    """Exact trajectory generator matching primary/trial/repeat.py and run_kinematic.py."""
    model = make_model(seed, density)
    cfg = model.cfg
    rng = c.make_rng(seed)
    state = c.SwarmState.random_init(cfg, rng)
    if panel == "V":
        state.acc_cmd.fill(0.0)
        state.jerk.fill(0.0)
    states = []
    outer_sq = np.empty((201, 51, 51), dtype=np.float64)
    inner_sq = np.empty((201, 51, 51), dtype=np.float64)
    split = np.empty(201, dtype=np.int32)
    pos51 = np.zeros((51, 3), dtype=np.float64)
    for t in range(201):
        states.append(state.copy())
        o, i = compute_thresholds_sq(model, state)
        outer_sq[t] = o
        inner_sq[t] = i
        pos51[:50] = state.pos
        split[t] = eval_graph51(pos51, o, i)[0]
        if t == 200:
            break
        if panel == "K":
            state.step_random_kinematics(cfg, rng)
        else:
            state.vel = c._clip_rows_norm(
                0.98 * state.vel + np.sqrt(1.0 - 0.98**2) * rng.normal(0.0, cfg.v_max / 4.0, state.vel.shape),
                cfg.v_max,
            )
            state.pos = state.pos + cfg.dt_sim * state.vel
    return model, states, outer_sq, inner_sq, split


def verify_kernel_equivalence(n_checks: int = 20):
    """Strictly verify compiled C kernels against Python core.py on perturbed states."""
    rng = np.random.default_rng(640099)
    checked = 0
    for panel, seed in [("K", 19001), ("V", 29001)]:
        model, states, outer_sq, inner_sq, split = simulate_primary_trajectory(panel, seed, "medium")
        elig = np.flatnonzero(split[:-1] == 0)[:n_checks]
        for t in elig:
            obs = states[t].copy()
            obs.pos = obs.pos + rng.normal(0.0, 2.0, obs.pos.shape)
            r = model.run_acld(obs)
            py_C = int(r.n_components_pred_viable > 1)
            py_B = len(r.predicted_viable_bridges) > 0
            py_A = int(py_C or r.lambda2_pred_viable < model.cfg.lambda2_partition_threshold or (py_B and len(r.risky_inter) > 0))
            py_T = int(py_C or py_B)
            pred51 = np.zeros((51, 3), dtype=np.float64)
            pred51[:50] = obs.pos + 0.05 * obs.vel
            c_res = eval_graph51(pred51, outer_sq[t], inner_sq[t])
            assert c_res == (py_C, py_A, py_T), f"Mismatch at {panel} {seed} t={t}: C={c_res} vs Py={(py_C, py_A, py_T)}"
            cur51 = np.zeros((51, 3), dtype=np.float64)
            cur51[:50] = obs.pos
            comp = eval_compare_batch(pred51[None], cur51[None], outer_sq[t : t + 1], inner_sq[t : t + 1])[0]
            assert (int(comp[0]), int(comp[1]), int(comp[2])) == c_res
            assert int(comp[0]) <= int(comp[3]) <= int(comp[1]) <= int(comp[2])
            checked += 1
    return checked
