"""Phase 2 (Logical V62): Independent Mathematical & Graph-Rule Verification Suite."""
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaincc, gammainccinv
from scipy.stats import norm
import networkx as nx


def test_spectral_lower_bound_and_path_extremal():
    """Verify lambda_2 >= 4/[n(n-1)] for unweighted connected graphs and exact n=51 redundancy."""
    # Exact threshold check for n=51
    n = 51
    bound_51 = 4.0 / (n * (n - 1))
    assert math.isclose(bound_51, 0.001568627450980392, rel_tol=1e-12)
    assert bound_51 > 1e-3

    # Exact path graph P_51 eigenvalue = 2*(1 - cos(pi/51))
    lam2_p51_exact = 2.0 * (1.0 - math.cos(math.pi / n))
    P51 = nx.path_graph(n)
    L = nx.laplacian_matrix(P51).toarray().astype(float)
    evals = np.linalg.eigvalsh(L)
    assert abs(evals[0]) < 1e-12
    assert math.isclose(evals[1], lam2_p51_exact, rel_tol=1e-10)
    assert evals[1] > bound_51 > 1e-3

    # Verify exact first n where bound drops below 1e-3 (n=64) and P_n drops below 1e-3 (n=100)
    first_n_bound = next(k for k in range(2, 500) if 4.0 / (k * (k - 1)) < 1e-3)
    first_n_path = next(k for k in range(2, 500) if 2.0 * (1.0 - math.cos(math.pi / k)) < 1e-3)
    assert first_n_bound == 64
    assert first_n_path == 100

    # Property check across 100 random connected 51-vertex trees/graphs
    rng = np.random.default_rng(620001)
    for _ in range(100):
        T = nx.random_labeled_tree(n, seed=int(rng.integers(0, 10**9)))
        ev = np.linalg.eigvalsh(nx.laplacian_matrix(T).toarray().astype(float))
        assert ev[1] >= bound_51 - 1e-12
        assert ev[1] > 1e-3


def test_nakagami_channel_guard_vacuity_under_nominal_parameters():
    """Prove q >= 0.90 is mathematically vacuous when jnr_db=None and d+ <= 100 m."""
    for g, eta, m, expected_cut in [(22.0, 2.4, 2.5, 197.2307), (25.0, 2.0, 3.5, 357.7523)]:
        snr0 = 10.0 ** (g / 10.0)
        x_inv = gammainccinv(m, 0.90)
        d_cut = 100.0 * (snr0 * x_inv / (m * 10.0)) ** (1.0 / eta)
        assert abs(d_cut - expected_cut) < 1e-3
        assert d_cut > 100.0  # strictly larger than max adaptive d+ = 100 m
        q_at_100 = gammaincc(m, m * 10.0 / snr0)
        assert q_at_100 > 0.997


def test_b_and_i_non_coincidence_counterexample_and_rule_nesting():
    """Construct explicit 51-vertex graph where B and I are satisfied by different edges (C=0, E=0, A=1, T=1)."""
    n = 51
    # Build two cliques (0..24) and (25..49) connected by TWO parallel risky outer edges (not bridges!)
    # plus a single leaf node 50 attached to node 0 by a SAFE inner bridge edge (0, 50).
    outer = nx.Graph()
    outer.add_nodes_from(range(n))
    inner = nx.Graph()
    inner.add_nodes_from(range(n))
    for u in range(25):
        for v in range(u + 1, 25):
            outer.add_edge(u, v)
            inner.add_edge(u, v)
    for u in range(25, 50):
        for v in range(u + 1, 50):
            outer.add_edge(u, v)
            inner.add_edge(u, v)
    # Two outer-only (risky) edges between cliques -> NOT bridges in outer, but inner is disconnected!
    outer.add_edge(24, 25)
    outer.add_edge(23, 26)
    # Safe inner bridge to vertex 50 -> IS a bridge in outer, and IS inside inner!
    outer.add_edge(0, 50)
    inner.add_edge(0, 50)

    C = int(not nx.is_connected(outer))
    bridges = list(nx.bridges(outer))
    B = int(len(bridges) > 0)
    I = int(not nx.is_connected(inner))  # equivalent to outer edge across inner components when outer connected
    # Rule E: C or exists bridge NOT in inner
    E = int(C or any(not inner.has_edge(u, v) for u, v in bridges))
    lam2 = float(np.linalg.eigvalsh(nx.laplacian_matrix(outer).toarray().astype(float))[1])
    S = int(lam2 < 1e-3)
    A = int(C or S or (B and I))
    T = int(C or B)

    assert bridges == [(0, 50)]
    assert (C, S, E, A, T) == (0, 0, 0, 1, 1)
    assert C <= E <= A <= T


def test_variance_covariance_exact_decomposition_and_between_seed_unbiasedness():
    """Verify W = D + H exactly and unbiasedness of s_z^2(Fbar_z) - W/R."""
    rng = np.random.default_rng(620002)
    Z, R, T = 24, 8, 50
    X = rng.normal(loc=0.05, scale=0.2, size=(Z, R, T))
    F = X.sum(axis=2)  # (Z, R)
    W = np.mean(np.var(F, axis=1, ddof=1))
    D = np.mean(np.sum(np.var(X, axis=1, ddof=1), axis=1))
    H_direct = 0.0
    for z in range(Z):
        cov_mat = np.cov(X[z].T, ddof=1)
        H_direct += 2.0 * np.sum(np.triu(cov_mat, k=1))
    H_direct /= Z
    assert math.isclose(W - D, H_direct, rel_tol=1e-12, abs_tol=1e-12)

    # Unbiasedness check of method-of-moments between-seed estimator under hierarchical normal model
    true_between = 4.0
    true_within = 9.0
    reps = 40000
    mu = rng.normal(0.0, math.sqrt(true_between), size=(reps, Z, 1))
    Y = mu + rng.normal(0.0, math.sqrt(true_within), size=(reps, Z, R))
    Fbar = Y.mean(axis=2)
    W_hat = Y.var(axis=2, ddof=1).mean(axis=1)
    B_hat = Fbar.var(axis=1, ddof=1) - W_hat / R
    assert abs(B_hat.mean() - true_between) < 0.05


def test_stationary_ar1_and_spatial_correlation_marginals():
    """Verify AR(1) stationary marginal variance and partial spatial correlation marginal invariance."""
    phi = 0.9
    sigma = 2.0
    rng = np.random.default_rng(620003)
    n_sim, T = 20000, 200
    e = rng.normal(0.0, sigma, size=(n_sim,))
    vars_t = [float(np.var(e))]
    for _ in range(T - 1):
        z = rng.normal(0.0, 1.0, size=(n_sim,))
        e = phi * e + sigma * math.sqrt(1.0 - phi**2) * z
        vars_t.append(float(np.var(e)))
    assert abs(np.mean(vars_t) - sigma**2) < 0.05

    # Partial spatial correlation: e_i = sigma*(sqrt(rho_s)*g + sqrt(1-rho_s)*u_i)
    for rho_s in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
        N = 50
        Sigma = (sigma**2) * ((1.0 - rho_s) * np.eye(N) + rho_s * np.ones((N, N)))
        assert np.allclose(np.diag(Sigma), sigma**2)
        evals = np.linalg.eigvalsh(Sigma)
        assert np.min(evals) >= -1e-12


def test_gilbert_elliott_burst_loss_and_exact_finite_time_cache_age():
    """Verify Eq. (4) finite-time cache-age tail and mean against exact Markov state-age recursion."""
    h = 50.0  # ms
    T = 200
    for p, a in [(0.10, 0.10), (0.10, 0.50), (0.10, 0.80), (0.20, 0.20)]:
        q01 = p * (1.0 - a) / (1.0 - p)  # receipt -> loss
        assert 0.0 <= q01 <= 1.0
        # Stationary check: pi = pi*a + (1-pi)*q01
        assert math.isclose(p, p * a + (1.0 - p) * q01, rel_tol=1e-14)

        # Exact Markov joint distribution over (lost_state in {0,1}, age in {0..T})
        # Initialize at t=0: cache holds true p_0, so age=0 regardless of lost_0, with P(lost_0=1)=p
        prob_age_ok = np.zeros(T + 1)
        prob_age_lost = np.zeros(T + 1)
        prob_age_ok[0] = 1.0 - p
        prob_age_lost[0] = p

        for t in range(1, T + 1):
            new_ok = np.zeros(T + 1)
            new_lost = np.zeros(T + 1)
            # Receipt at t resets age to 0
            new_ok[0] = (1.0 - q01) * prob_age_ok.sum() + (1.0 - a) * prob_age_lost.sum()
            # Loss at t increments age by 1
            new_lost[1:] = q01 * prob_age_ok[:-1] + a * prob_age_lost[:-1]
            prob_age_ok, prob_age_lost = new_ok, new_lost
            prob_age = prob_age_ok + prob_age_lost
            assert math.isclose(prob_age.sum(), 1.0, abs_tol=1e-14)
            # Compare every tail Pr(A_t >= k) to p * a^(k-1) for 1 <= k <= t
            for k in range(1, t + 1):
                tail = prob_age[k:].sum()
                assert math.isclose(tail, p * (a ** (k - 1)), rel_tol=1e-12, abs_tol=1e-14)
            # Compare mean h*E[A_t] to h*p*(1 - a^t)/(1 - a)
            mean_ms = h * float(np.dot(np.arange(T + 1), prob_age))
            exact_ms = h * p * (1.0 - a**t) / (1.0 - a)
            assert math.isclose(mean_ms, exact_ms, rel_tol=1e-12, abs_tol=1e-13)

    # Stationary limits cited in Manuscript Sec. 3.2
    assert abs(50.0 * 0.10 / (1.0 - 0.10) - 5.5555555556) < 1e-6
    assert abs(50.0 * 0.10 / (1.0 - 0.80) - 25.0) < 1e-12


def test_eq9_gaussian_threshold_table3_exact():
    """Independently recompute Eq. (9) Table 3 via numerical quadrature and verify all 5 rows."""
    n = 200
    thresh = 1.5
    p = float(norm.sf(thresh))
    same_time = (1e4 / n) * p * (1.0 - p)
    expected = {
        0.00: (6.681, 3.117, 0.000, 1.766),
        0.50: (6.681, 3.117, 2.369, 2.342),
        0.90: (6.681, 3.117, 24.552, 5.260),
        0.99: (6.681, 3.117, 193.642, 14.027),
        1.00: (6.681, 3.117, 620.323, 24.969),
    }
    for rho, (e_mean, e_same, e_cross, e_sd) in expected.items():
        cross = 0.0
        for k in range(1, n):
            rk = rho**k
            if rk == 0.0:
                jk = p * p
            elif rk >= 1.0:
                jk = p
            else:
                denom = math.sqrt(1.0 - rk * rk)
                jk, _ = quad(lambda z: norm.pdf(z) * norm.sf((thresh - rk * z) / denom), thresh, np.inf, epsabs=1e-11, epsrel=1e-11)
            cross += 2.0 * (n - k) * (jk - p * p)
        cross *= 1e4 / (n * n)
        sd = math.sqrt(same_time + cross)
        assert abs(100.0 * p - e_mean) < 0.001
        assert abs(same_time - e_same) < 0.001
        assert abs(cross - e_cross) < 0.002
        assert abs(sd - e_sd) < 0.002


def test_conditional_expectation_invariance_eq3():
    """Verify Eq. (3) linearity invariance on matched single-time joint marginals (exact finite check)."""
    rng = np.random.default_rng(620004)
    T = 10
    n_draws = 100000
    thresh = np.linspace(0.5, 1.8, T)
    w = np.ones(T) / T
    # Exact analytical expectation
    exact = float(np.sum(w * norm.sf(thresh)))
    # IID, AR(0.9), Fixed offset all have N(0,1) marginal at each t
    z_iid = rng.normal(0.0, 1.0, size=(n_draws, T))
    e_ar = np.empty((n_draws, T))
    e_ar[:, 0] = rng.normal(0.0, 1.0, size=n_draws)
    for t in range(1, T):
        e_ar[:, t] = 0.9 * e_ar[:, t - 1] + math.sqrt(1.0 - 0.9**2) * z_iid[:, t]
    e_off = np.repeat(rng.normal(0.0, 1.0, size=(n_draws, 1)), T, axis=1)

    for arr in (z_iid, e_ar, e_off):
        rate = ((arr > thresh[None, :]).astype(float) @ w).mean()
        assert abs(rate - exact) < 0.004  # well within MC error


def test_smooth_family_S_and_controlled_ode_C():
    """Verify smooth family S kinematic bounds and controlled family C exact interval ODE."""
    rng = np.random.default_rng(620005)
    for _ in range(50):
        v0 = rng.normal(0, 6, 3)
        v1 = rng.normal(0, 6, 3)
        if np.linalg.norm(v0) > 23:
            v0 = v0 * 23 / np.linalg.norm(v0)
        if np.linalg.norm(v1) > 23:
            v1 = v1 * 23 / np.linalg.norm(v1)
        m = 0.5 * (v0 + v1)
        d = 0.5 * (v0 - v1)
        dn = np.linalg.norm(d)
        om = min(1.2, 6.0 / dn, math.sqrt(12.0 / dn)) if dn > 1e-12 else 0.0
        ts = np.linspace(0, 30, 601)
        v = m[None, :] + d[None, :] * np.cos(om * ts)[:, None]
        a = -om * d[None, :] * np.sin(om * ts)[:, None]
        j = -(om**2) * d[None, :] * np.cos(om * ts)[:, None]
        assert np.max(np.linalg.norm(v, axis=1)) <= 23.0 + 1e-10
        assert np.max(np.linalg.norm(a, axis=1)) <= 6.0 + 1e-10
        assert np.max(np.linalg.norm(j, axis=1)) <= 12.0 + 1e-10

    # Controlled ODE exact closed-form check vs fine RK4 over h=0.05 s
    k = 0.35
    h = 0.05
    p0 = np.array([10.0, -5.0, 2.0])
    v0 = np.array([3.0, -2.0, 1.0])
    u0 = np.array([1.5, 4.0, -0.5])
    w = np.array([-4.0, 2.0, 3.0])
    ekh = math.exp(-k * h)
    # Exact analytical solution of u'=k(w-u), v'=k(u-v), p'=v with constant w
    du0 = u0 - w
    dv0 = v0 - w
    u_exact = w + du0 * ekh
    v_exact = w + (dv0 + k * h * du0) * ekh
    # Integrate v(t) = w + (dv0 + k*t*du0)*exp(-k*t) from 0 to h
    p_exact = p0 + w * h + (dv0 / k) * (1.0 - ekh) + (du0 / k) * (1.0 - (1.0 + k * h) * ekh)
    # Fine RK4 (1000 substeps)
    p, v, u = p0.copy(), v0.copy(), u0.copy()
    dt = h / 1000.0
    for _ in range(1000):
        def rhs(st):
            pp, vv, uu = st
            return vv, k * (uu - vv), k * (w - uu)
        k1 = rhs((p, v, u))
        k2 = rhs((p + 0.5*dt*k1[0], v + 0.5*dt*k1[1], u + 0.5*dt*k1[2]))
        k3 = rhs((p + 0.5*dt*k2[0], v + 0.5*dt*k2[1], u + 0.5*dt*k2[2]))
        k4 = rhs((p + dt*k3[0], v + dt*k3[1], u + dt*k3[2]))
        p = p + (dt / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        v = v + (dt / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        u = u + (dt / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
    assert np.max(np.abs(u - u_exact)) < 1e-12
    assert np.max(np.abs(v - v_exact)) < 1e-12
    assert np.max(np.abs(p - p_exact)) < 1e-12
