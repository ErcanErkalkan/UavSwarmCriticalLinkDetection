"""Programmatically generate all 6 publication-grade vector figures from verified CSV results."""
import csv
import hashlib
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

REV_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REV_ROOT / "results"
OUT_DIR = REV_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Publication-grade vector style (colorblind-safe Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_INK = "#114E62"
C_ORG = "#D55E00"
C_BLU = "#0072B2"
C_GRN = "#009E73"
C_PUR = "#CC79A7"
C_GRY = "#5A6570"
C_YEL = "#E69F00"


def make_fig1_framework():
    """Figure 1: Three-layer measurement-uncertainty propagation and evaluation framework."""
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.25
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 0.54, "\n".join(lines), ha="center", va="top", fontsize=6.95, color="#1F2933", linespacing=1.28)

    # Top row: 3 main layers
    box(0.15, 2.02, 2.85, 2.42, "1. Input Measurement & Timing",
        ["Fixed reference state $p_t, v_t$",
         "Matched laws $P$: IID, AR(0.9), Offset",
         "Spatial corr.: $\\rho_s\\in[0,1]$ & $L_c$ (m)",
         "Gilbert-Elliott burst loss (Eq. 4)",
         "Informative loss $\\beta$ & noisy vel. $\\sigma_v$",
         "AoI cache age $A_t$ & staleness"], "#EFF6F8", C_INK)

    box(3.55, 2.02, 2.90, 2.42, "2. Thresholded Graph & Rules",
        ["Forecast $\\hat{p}_{t+1} = \\tilde{p}_t + h v_t$",
         "Outer $G^+$ ($d^+$) & inner $G^-$ ($0.97 d^+$)",
         "Nominal $N=51$: $S$ & $q\\geq 0.90$ inactive",
         "Nested rules: $C \\leq E \\leq A \\leq T$",
         "Continuous margin: $M$",
         "Eligibility: Oracle $E_t$ vs. Obs. $A_{\\mathrm{obs}}$"], "#FFF5EE", C_ORG)

    box(7.00, 2.02, 2.85, 2.42, "3. Uncertainty, Risk & Mitigation",
        ["Mean invariance (Eq. 3) & $W=D+H$",
         "MC precision ($R=8\\ldots 1024$)",
         "False-alarm run lengths (ms)",
         "Asymmetric cost $L(\\lambda)$ & CIs",
         "Multi-reference robustness (6 refs)",
         "Mitigation: $\\alpha$-filt., AoI, delay"], "#F0F8F5", C_GRN)

    # Arrows between top boxes
    for x0, x1 in [(3.06, 3.49), (6.51, 6.94)]:
        ax.annotate("", xy=(x1, 3.22), xytext=(x0, 3.22),
                    arrowprops=dict(arrowstyle="-|>", color="#334E68", lw=1.5, mutation_scale=13))

    # Bottom tier bar: 5-level evidence & validation hierarchy
    ax.text(5.0, 1.56, "Evidence Separation Hierarchy (Strictly Non-Merged Across Study Tiers)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#243B53")
    tiers = [
        ("Tier 1: Synthetic", "Fixed-ref K/V, S, C\nR=8..1024, 6 refs", "#EBF4FA", C_BLU),
        ("Tier 2: Traj. Replay", "4 Dryad flights (1 s)\n15 modeled onsets", "#EFF6F8", C_INK),
        ("Tier 3: GNSS Replay", "Amazon & Zurich\nSource-sensitive", "#FDF3E7", C_YEL),
        ("Tier 4: RF Context", "Oryx & AERPAW\nRel. power only", "#F8EFF4", C_PUR),
        ("Tier 5: Field Truth", "Packet-level partition\nUNESTABLISHED", "#FDECEC", "#B42318"),
    ]
    tw = 1.82
    gap = 0.14
    x_start = 0.15
    for idx, (t_title, t_sub, fc, ec) in enumerate(tiers):
        tx = x_start + idx * (tw + gap)
        rect = patches.FancyBboxPatch(
            (tx, 0.15), tw, 1.15, boxstyle="round,pad=0.05,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.0
        )
        ax.add_patch(rect)
        ax.text(tx + tw / 2, 1.12, t_title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=ec)
        ax.text(tx + tw / 2, 0.78, t_sub, ha="center", va="top", fontsize=6.6, color="#243B53", linespacing=1.22)

    fig.tight_layout(pad=0.3)
    out = OUT_DIR / "Figure_1.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_variance_and_mc():
    """Figure 2: Upgraded variance decomposition (R=1024 + 8x128 block bands + R=8 markers) & MCSE decay."""
    df_strat = pd.read_csv(RES_DIR / "MONTE_CARLO_STRATIFIED_DENSITY.csv")
    df_blk = pd.read_csv(RES_DIR / "MONTE_CARLO_BLOCK_DIAGNOSTICS.csv")
    df_prec = pd.read_csv(RES_DIR / "MONTE_CARLO_PRECISION.csv")

    # Primary baseline (R=8) exact values for direct comparison
    v60_r8 = {
        ("K", "iid"): 0.989, ("K", "ar"): 4.085, ("K", "bias"): 5.967, ("K", "iidhold"): 0.073, ("K", "burst"): 0.698,
        ("V", "iid"): 0.252, ("V", "ar"): 1.367, ("V", "bias"): 3.025, ("V", "iidhold"): 0.005, ("V", "burst"): 0.084,
    }
    conds = ["iid", "ar", "bias", "iidhold", "burst"]
    labels = ["IID error", "AR error", "Fixed offset", "IID loss", "Burst loss"]
    y_pos = np.arange(len(conds))[::-1]

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.25)

    # Top panels: Variance decomposition K and V
    for pi, (panel, title) in enumerate([("K", "(a) Panel K: Bounded-kinematics variance"), ("V", "(b) Panel V: AR-velocity variance")]):
        ax = fig.add_subplot(gs[0, pi])
        ax.axhspan(-0.45, 1.45, color="#F0F4F8", zorder=0)
        sub_s = df_strat[df_strat.panel == panel].set_index("condition")
        sub_b = df_blk[df_blk.panel == panel]
        for yi, cname in zip(y_pos, conds):
            W = float(sub_s.loc[cname, "W_pooled"])
            D = float(sub_s.loc[cname, "D_pooled"])
            bvals = sub_b[sub_b.condition == cname]["W"].to_numpy()
            bmin, bmax = float(bvals.min()), float(bvals.max())
            ax.plot([D, W], [yi, yi], color="#627D98", lw=1.4, zorder=2)
            ax.plot([bmin, bmax], [yi, yi], color=C_ORG, lw=3.0, alpha=0.35, zorder=2)
            ax.scatter([D], [yi], facecolors="white", edgecolors=C_INK, s=36, lw=1.4, zorder=4, label="Same-time $D$ ($R=1024$)" if (pi == 0 and yi == 4) else None)
            ax.scatter([W], [yi], color=C_ORG, marker="D", s=34, zorder=5, label="Total $W$ ($R=1024$, 8-blk range)" if (pi == 0 and yi == 4) else None)
            ax.scatter([v60_r8[(panel, cname)]], [yi], color="#334E68", marker="x", s=30, lw=1.2, zorder=6, label="Primary baseline $W$ ($R=8$)" if (pi == 0 and yi == 4) else None)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if pi == 0 else [""] * len(labels))
        ax.set_xlabel("Within-seed FPR variance ($\\mathrm{pp}^2$)")
        ax.set_title(title)
        ax.set_xlim(-0.25, 6.8 if panel == "K" else 3.6)
        if pi == 0:
            ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)

    # Bottom panels: Conditional MCSE decay (log-log) for K and V
    styles = [
        ("Offset-IID_W", "Offset$-$IID $\\Delta W$ ($\\mathrm{pp}^2$)", C_ORG, "o"),
        ("AR-IID_W", "AR$-$IID $\\Delta W$ ($\\mathrm{pp}^2$)", C_BLU, "s"),
        ("Burst-IIDloss_Recall", "Burst$-$IID loss $\\Delta$Rec (pp)", C_GRN, "^"),
        ("Offset-IID_FPR", "Offset$-$IID $\\Delta$FPR (pp)", C_PUR, "D"),
    ]
    for pi, (panel, title) in enumerate([("K", "(c) Panel K: Conditional MCSE vs. $R$"), ("V", "(d) Panel V: Conditional MCSE vs. $R$")]):
        ax = fig.add_subplot(gs[1, pi])
        sub = df_prec[df_prec.panel == panel]
        for cid, lbl, col, mk in styles:
            s = sub[sub.contrast == cid].sort_values("R")
            ax.loglog(s["R"], s["cond_mcse"], marker=mk, color=col, lw=1.4, ms=4.5, label=lbl if pi == 0 else None)
            r128 = s[s["R"] == 128]
            if len(r128) and pd.notna(r128["emp_sd_across_8x128_blocks"].iloc[0]):
                ax.scatter([128], [float(r128["emp_sd_across_8x128_blocks"].iloc[0])], facecolors="none", edgecolors=col, s=55, lw=1.3, zorder=6)
        ax.axhline(0.10, color=C_GRY, ls=":", lw=1.0)
        if pi == 0:
            ax.text(8.5, 0.068, "0.10 target", fontsize=6.4, color=C_GRY, ha="left")
        else:
            ax.text(980, 0.118, "0.10 target", fontsize=6.4, color=C_GRY, ha="right")
        ax.set_xticks([8, 32, 128, 512, 1024])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Observation realizations $R$ (log scale)")
        ax.set_ylabel("Conditional MCSE (log scale)" if pi == 0 else "")
        ax.set_title(title)
        ax.set_ylim(0.008, 2.5)
        if pi == 0:
            ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.3)

    out = OUT_DIR / "Figure_2.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_spatial_and_aoi():
    """Figure 3: Partial spatial correlation boundary (rho_s) and Gilbert-Elliott AoI cache-age tails."""
    df_sp = pd.read_csv(RES_DIR / "SPATIAL_CORRELATION_DIAGNOSTICS.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.75), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})

    # Panels (a) and (b): Spatial correlation sweep for K and V
    law_cfg = [("bias", "Fixed offset", C_ORG, "D", "-"), ("ar", "AR(0.9)", C_BLU, "s", "--"), ("iid", "IID error", C_INK, "o", ":")]
    for pi, (panel, ttl) in enumerate([("K", "(a) Panel K: Spatial corr."), ("V", "(b) Panel V: Spatial corr.")]):
        ax = axes[pi]
        sub = df_sp[df_sp.panel == panel]
        for lname, lbl, col, mk, ls in law_cfg:
            s = sub[sub.temporal_law == lname].sort_values("rho_spatial")
            ax.plot(s["rho_spatial"], s["SD"], marker=mk, color=col, ls=ls, lw=1.5, ms=4.3, label=lbl if pi == 0 else None)
        ax.set_xlabel("Spatial correlation $\\rho_s$")
        if pi == 0:
            ax.set_ylabel("Within-seed FPR SD (pp)")
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_title(ttl)
        ax.set_ylim(-0.08, 2.75 if panel == "K" else 1.85)

    # Panel (c): Exact Eq. (4) AoI cache-age tail Pr(A_t >= k) at p=0.10 (h=50 ms)
    ax = axes[2]
    ks = np.arange(1, 11)
    age_ms = ks * 50.0
    for a_val, lbl, col, mk in [
        (0.10, "IID loss ($a=0.1$, $\\bar{A}=5.6$ ms)", C_INK, "o"),
        (0.50, "Burst ($a=0.5$, $\\bar{A}=10.0$ ms)", C_BLU, "s"),
        (0.80, "Burst ($a=0.8$, $\\bar{A}=25.0$ ms)", C_ORG, "D"),
    ]:
        tails = 100.0 * 0.10 * (a_val ** (ks - 1))
        ax.semilogy(age_ms, tails, marker=mk, color=col, lw=1.5, ms=4.2, label=lbl)
    ax.axvline(100.0, color=C_GRY, ls="--", lw=1.0)
    ax.text(112, 0.012, "$\\geq 100$ ms\n(2 steps)", fontsize=6.5, color=C_GRY)
    ax.set_xlabel("Cached observation age $k h$ (ms)")
    ax.set_ylabel("Tail probability $\\Pr(A_t \\geq k)$ (%)")
    ax.set_title("(c) Gilbert-Elliott AoI tail ($p=0.10$)")
    ax.set_ylim(1e-3, 180)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.1)

    fig.tight_layout(w_pad=0.8)
    out = OUT_DIR / "Figure_3.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_reference_robustness():
    """Figure 4: Reference-model label sensitivity and invariance of cross-time variance inflation."""
    df_lbl = pd.read_csv(RES_DIR / "REFERENCE_LABEL_COMPARISON.csv")
    df_perf = pd.read_csv(RES_DIR / "REFERENCE_RULE_PERFORMANCE.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Disconnected % across reference models for K and V
    ax = axes[0]
    refs = ["REF_NOMINAL", "REF_REALIZED_DIFF", "REF_REALIZED_CLIP", "REF_FIXED_100M", "REF_FIXED_80M"]
    rlbl = ["Nominal\n(adapt.)", "Realized\nFD", "Realized\nclipped", "Fixed\n100 m", "Fixed\n80 m"]
    x = np.arange(len(refs))
    w = 0.36
    k_disc = [float(df_lbl[(df_lbl.panel == "K") & (df_lbl.reference_model == r)]["disconnected_pct"].iloc[0]) for r in refs]
    v_disc = [float(df_lbl[(df_lbl.panel == "V") & (df_lbl.reference_model == r)]["disconnected_pct"].iloc[0]) for r in refs]
    k_kap = [float(df_lbl[(df_lbl.panel == "K") & (df_lbl.reference_model == r)]["curr_state_kappa"].iloc[0]) for r in refs]
    v_kap = [float(df_lbl[(df_lbl.panel == "V") & (df_lbl.reference_model == r)]["curr_state_kappa"].iloc[0]) for r in refs]

    w = 0.34
    off = 0.19
    b1 = ax.bar(x - off, k_disc, width=w, color=C_INK, label="Panel K")
    b2 = ax.bar(x + off, v_disc, width=w, color=C_ORG, label="Panel V")
    for idx in range(1, len(refs)):
        dx_k = -0.05 if v_disc[idx] > k_disc[idx] + 5 else 0.0
        dx_v = +0.05 if k_disc[idx] > v_disc[idx] + 5 else 0.0
        ax.text(x[idx] - off + dx_k, k_disc[idx] + 1.5, f"$\\kappa$={k_kap[idx]:.2f}", ha="center", va="bottom", fontsize=5.6, color=C_INK)
        ax.text(x[idx] + off + dx_v, v_disc[idx] + 1.5, f"$\\kappa$={v_kap[idx]:.2f}", ha="center", va="bottom", fontsize=5.6, color=C_ORG)
    ax.set_xticks(x)
    ax.set_xticklabels(rlbl, fontsize=7.3)
    ax.set_ylabel("Disconnected reference steps (%)")
    ax.set_ylim(0, 79)
    ax.set_title("(a) Reference-state fragility (96 traj, $t\\geq 2$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Within-seed FPR SD (IID vs Offset) across Nominal, Fixed 100 m, Fixed 80 m (matched pred)
    ax = axes[1]
    combos = [
        ("K", "REF_NOMINAL", "nominal_pred", "K\nNom."),
        ("K", "REF_FIXED_100M", "matched_pred", "K\n100 m"),
        ("K", "REF_FIXED_80M", "matched_pred", "K\n80 m"),
        ("V", "REF_NOMINAL", "nominal_pred", "V\nNom."),
        ("V", "REF_FIXED_100M", "matched_pred", "V\n100 m"),
        ("V", "REF_FIXED_80M", "matched_pred", "V\n80 m"),
    ]
    x2 = np.arange(len(combos))
    sd_iid, sd_off, h_off = [], [], []
    for p, rn, pt, _ in combos:
        s_i = df_perf[(df_perf.panel == p) & (df_perf.reference_model == rn) & (df_perf.predictor_type == pt) & (df_perf.rule == "A") & (df_perf.condition == "iid")].iloc[0]
        s_b = df_perf[(df_perf.panel == p) & (df_perf.reference_model == rn) & (df_perf.predictor_type == pt) & (df_perf.rule == "A") & (df_perf.condition == "bias")].iloc[0]
        sd_iid.append(float(s_i["acld_within_seed_sd_pp"]))
        sd_off.append(float(s_b["acld_within_seed_sd_pp"]))
        h_off.append(float(s_b["acld_H_share_pct"]))

    ax.bar(x2 - w / 2, sd_iid, width=w, color=C_BLU, label="IID error")
    ax.bar(x2 + w / 2, sd_off, width=w, color=C_ORG, label="Fixed offset")
    for idx in range(len(combos)):
        ax.text(x2[idx] + w / 2, sd_off[idx] + 0.08, f"{h_off[idx]:.0f}%", ha="center", va="bottom", fontsize=6.3, color="#7C2D12", fontweight="bold")
    ax.axvline(2.5, color=C_GRY, ls=":", lw=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([c[3] for c in combos], fontsize=7.2)
    ax.set_ylabel("ACLD within-seed FPR SD (pp)")
    ax.set_ylim(0, 4.3)
    ax.set_title("(b) Dispersion persistence (labels: $H/W$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=0.9)
    out = OUT_DIR / "Figure_4.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5_utility_and_runlengths():
    """Figure 5: Asymmetric decision cost curves L(lambda) and consecutive false-warning persistence."""
    df_cost = pd.read_csv(RES_DIR / "DECISION_COST_CURVES.csv")
    df_rl = pd.read_csv(RES_DIR / "FALSE_ALARM_RUNLENGTHS.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})

    rule_styles = [
        ("C", "C (Comp.)", C_INK, "-"),
        ("E", "E (Edge)", C_GRN, "--"),
        ("A", "A (ACLD)", C_ORG, "-."),
        ("T", "T (Tarjan)", C_PUR, ":"),
    ]
    # Panels (a) and (b): Cost curves under AR(0.9) for K and V
    for pi, (panel, ttl, xovers) in enumerate([
        ("K", "(a) Panel K cost (AR)", [(6.93, "C$\\to$E"), (34.8, "E$\\to$A"), (97.6, "A$\\to$T")]),
        ("V", "(b) Panel V cost (AR)", [(8.71, "C$\\to$E"), (29.5, "E$\\to$A"), (111.9, "A$\\to$T")]),
    ]):
        ax = axes[pi]
        sub = df_cost[(df_cost.dataset == "Primary_KV") & (df_cost.panel == panel) & (df_cost.condition == "ar")]
        for rname, lbl, col, ls in rule_styles:
            s = sub[sub.rule == rname].sort_values("lambda_FN_over_FP")
            ax.loglog(s["lambda_FN_over_FP"], s["norm_expected_cost"], color=col, ls=ls, lw=1.6, label=lbl if pi == 0 else None)
        for xv, xlbl in xovers:
            ax.axvline(xv, color=C_GRY, ls=":", lw=0.85, alpha=0.8)
        ax.set_xlabel("Hypothetical cost ratio $\\lambda = C_{\\mathrm{FN}}/C_{\\mathrm{FP}}$")
        if pi == 0:
            ax.set_ylabel("Normalized expected cost $L(\\lambda)$")
            ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)
        ax.set_title(ttl)
        ax.set_xlim(1, 500)

    # Panel (c): Consecutive false-warning run lengths for ACLD (A) across IID, AR, Fixed offset
    ax = axes[2]
    conds = ["iid", "ar", "bias"]
    clbls = ["IID\nerror", "AR(0.9)\nerror", "Fixed\noffset"]
    x = np.arange(len(conds))
    w = 0.35
    k_mean = [float(df_rl[(df_rl.panel == "K") & (df_rl.rule == "A") & (df_rl.condition == c)]["mean_run_ms"].iloc[0]) for c in conds]
    v_mean = [float(df_rl[(df_rl.panel == "V") & (df_rl.rule == "A") & (df_rl.condition == c)]["mean_run_ms"].iloc[0]) for c in conds]
    k_pct = [float(df_rl[(df_rl.panel == "K") & (df_rl.rule == "A") & (df_rl.condition == c)]["pct_FP_in_runs_ge_150ms"].iloc[0]) for c in conds]
    v_pct = [float(df_rl[(df_rl.panel == "V") & (df_rl.rule == "A") & (df_rl.condition == c)]["pct_FP_in_runs_ge_150ms"].iloc[0]) for c in conds]

    ax.bar(x - w / 2, k_mean, width=w, color=C_INK, label="Panel K (mean ms)")
    ax.bar(x + w / 2, v_mean, width=w, color=C_ORG, label="Panel V (mean ms)")
    for i in range(len(conds)):
        ax.text(x[i] - w / 2, k_mean[i] + 5, f"{k_pct[i]:.0f}%", ha="center", va="bottom", fontsize=6.4, color=C_INK, fontweight="bold")
        ax.text(x[i] + w / 2, v_mean[i] + 5, f"{v_pct[i]:.0f}%", ha="center", va="bottom", fontsize=6.4, color=C_ORG, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, fontsize=7.5)
    ax.set_ylabel("Mean FP run length (ms)")
    ax.set_ylim(0, 265)
    ax.set_title("(c) ACLD FP runs (labels: $\\geq$150 ms)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(w_pad=0.8)
    out = OUT_DIR / "Figure_5.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig6_mitigation_and_boundaries():
    """Figure 6: Constructive mitigation L(50) cost trade-offs (B1), distance-decay spatial correlation (B2a),
    and informative boundary-coupled missingness (B2b).
    """
    df_dt = pd.read_csv(RES_DIR / "MITIGATION_DELAY_TIMER.csv")
    df_ag = pd.read_csv(RES_DIR / "MITIGATION_AOI_GUARD.csv")
    df_af = pd.read_csv(RES_DIR / "MITIGATION_ALPHA_FILTER.csv")
    df_sp = pd.read_csv(RES_DIR / "DISTANCE_DECAY_SPATIAL.csv")
    df_im = pd.read_csv(RES_DIR / "INFORMATIVE_MISSINGNESS.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})

    # Panel (a): % change in L(50) vs raw baseline for ACLD (A) across Primary R=8 & V26 Ext R=32
    ax = axes[0]
    def pct_delta_l50(df, ds, pan, cond, col, base_val, tgt_val):
        b = float(df[(df.dataset == ds) & (df.panel == pan) & (df.condition == cond) & (df.rule == "A") & (df[col] == base_val)]["L_lam50"].iloc[0])
        t = float(df[(df.dataset == ds) & (df.panel == pan) & (df.condition == cond) & (df.rule == "A") & (df[col] == tgt_val)]["L_lam50"].iloc[0])
        return 100.0 * (t - b) / b

    labels = [
        "IID + $\\alpha$-filt.\n($\\alpha_f=0.25$)",
        "Burst + AoI\n($\\kappa=0.015$)",
        "Offset + $\\alpha$-filt.\n($\\alpha_f=0.25$)",
        "AR + Delay\n($k=2$)",
    ]
    k_prim = [
        pct_delta_l50(df_af, "Primary_R8", "K", "iid", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_ag, "Primary_R8", "K", "burst", "kappa_AoI", 0.0, 0.015),
        pct_delta_l50(df_af, "Primary_R8", "K", "bias", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_dt, "Primary_R8", "K", "ar", "k_steps", 1, 2),
    ]
    v_prim = [
        pct_delta_l50(df_af, "Primary_R8", "V", "iid", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_ag, "Primary_R8", "V", "burst", "kappa_AoI", 0.0, 0.015),
        pct_delta_l50(df_af, "Primary_R8", "V", "bias", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_dt, "Primary_R8", "V", "ar", "k_steps", 1, 2),
    ]
    k_v26 = [
        pct_delta_l50(df_af, "V26_Ext_R32", "K", "iid", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_ag, "V26_Ext_R32", "K", "burst", "kappa_AoI", 0.0, 0.015),
        pct_delta_l50(df_af, "V26_Ext_R32", "K", "bias", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_dt, "V26_Ext_R32", "K", "ar", "k_steps", 1, 2),
    ]
    v_v26 = [
        pct_delta_l50(df_af, "V26_Ext_R32", "V", "iid", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_ag, "V26_Ext_R32", "V", "burst", "kappa_AoI", 0.0, 0.015),
        pct_delta_l50(df_af, "V26_Ext_R32", "V", "bias", "alpha_f", 1.0, 0.25),
        pct_delta_l50(df_dt, "V26_Ext_R32", "V", "ar", "k_steps", 1, 2),
    ]
    y = np.arange(len(labels))
    h = 0.34
    ax.barh(y - h / 2, k_prim, height=h, color=C_INK, label="Panel K (Prim.)")
    ax.barh(y + h / 2, v_prim, height=h, color=C_ORG, label="Panel V (Prim.)")
    ax.scatter(k_v26, y - h / 2, marker="D", s=16, facecolors="white", edgecolors=C_INK, lw=1.0, zorder=5, label="Ext. ($R=32$)")
    ax.scatter(v_v26, y + h / 2, marker="D", s=16, facecolors="white", edgecolors=C_ORG, lw=1.0, zorder=5)
    ax.axvline(0.0, color="#222222", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta L(50)$ vs. raw ACLD (%)")
    ax.set_xlim(-78, 58)
    ax.set_title("(a) Mitigation cost ($\\lambda=50$)", fontsize=8.4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)

    # Panel (b): Distance-decay exponential spatial correlation (SD vs Lc)
    ax = axes[1]
    lc_vals = [0.0, 25.0, 50.0, 100.0, 200.0, float("inf")]
    lc_lbls = ["0", "25", "50", "100", "200", "$\\infty$"]
    x = np.arange(len(lc_vals))
    df_sp_lc = pd.to_numeric(df_sp["Lc_m"], errors="coerce")
    for pan, col, mk, lbl_b, lbl_i in [
        ("K", C_INK, "o", "K Offset", "K IID"),
        ("V", C_ORG, "s", "V Offset", "V IID"),
    ]:
        s_off = [float(df_sp[(df_sp.panel == pan) & (df_sp_lc == lc) & (df_sp.condition == "bias")]["SD_pp"].iloc[0]) for lc in lc_vals]
        s_iid = [float(df_sp[(df_sp.panel == pan) & (df_sp_lc == lc) & (df_sp.condition == "iid")]["SD_pp"].iloc[0]) for lc in lc_vals]
        ax.plot(x, s_off, marker=mk, ms=3.8, lw=1.5, color=col, label=lbl_b)
        ax.plot(x, s_iid, marker=mk, ms=3.0, lw=1.1, ls=":", color=col, alpha=0.75, label=lbl_i)
    ax.set_xticks(x)
    ax.set_xticklabels(lc_lbls, fontsize=7.0)
    ax.set_xlabel("Spatial length $L_c$ (m)")
    ax.set_ylabel("Within-seed FPR SD (pp)")
    ax.set_ylim(-0.08, 2.95)
    ax.set_title("(b) Distance-decay spatial", fontsize=8.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0, ncol=1, handlelength=1.4)

    # Panel (c): Informative boundary-coupled missingness (Recall vs beta at matched 10% loss)
    ax = axes[2]
    betas = [0.0, 2.0, 4.0]
    xb = np.arange(len(betas))
    for pan, col, mk in [("K", C_INK, "o"), ("V", C_ORG, "s")]:
        r_i = [float(df_im[(df_im.panel == pan) & (df_im.beta_coupling == b) & (df_im.condition == "iidhold") & (df_im.rule == "A")]["recall_pct"].iloc[0]) for b in betas]
        r_b = [float(df_im[(df_im.panel == pan) & (df_im.beta_coupling == b) & (df_im.condition == "burst") & (df_im.rule == "A")]["recall_pct"].iloc[0]) for b in betas]
        ax.plot(xb, r_i, marker=mk, ms=4.0, lw=1.5, color=col, label=f"{pan} IID loss")
        ax.plot(xb, r_b, marker=mk, ms=3.4, lw=1.2, ls="--", color=col, alpha=0.82, label=f"{pan} Burst")
    ax.set_xticks(xb)
    ax.set_xticklabels(["0\n(unif.)", "2\n(mod.)", "4\n(strong)"], fontsize=6.9)
    ax.set_xlabel("Boundary coupling $\\beta$ ($\\bar{p}=10\\%$)")
    ax.set_ylabel("ACLD recall (%)")
    ax.set_ylim(34, 106)
    ax.set_title("(c) Informative missingness", fontsize=8.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.9, handlelength=1.4)

    fig.tight_layout(w_pad=0.7)
    out = OUT_DIR / "Figure_6.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    figs = [
        ("Figure_1.pdf", make_fig1_framework(), "Conceptual 3-layer uncertainty & 5-tier validation schematic", "N/A (diagram)"),
        ("Figure_2.pdf", make_fig2_variance_and_mc(), "Within-seed variance decomposition (R=1024 + 8x128 blocks + R=8) and conditional MCSE decay", "MONTE_CARLO_STRATIFIED_DENSITY.csv; MONTE_CARLO_BLOCK_DIAGNOSTICS.csv; MONTE_CARLO_PRECISION.csv"),
        ("Figure_3.pdf", make_fig3_spatial_and_aoi(), "Partial spatial correlation boundary (rho_s in [0,1]) and Gilbert-Elliott AoI tail (Eq. 4)", "SPATIAL_CORRELATION_DIAGNOSTICS.csv; Eq. (4)"),
        ("Figure_4.pdf", make_fig4_reference_robustness(), "Reference-model disconnected fraction/kappa and cross-time variance persistence on static graphs", "REFERENCE_LABEL_COMPARISON.csv; REFERENCE_RULE_PERFORMANCE.csv"),
        ("Figure_5.pdf", make_fig5_utility_and_runlengths(), "Asymmetric expected decision-cost curves L(lambda) and ACLD false-warning run-length persistence", "DECISION_COST_CURVES.csv; FALSE_ALARM_RUNLENGTHS.csv"),
        ("Figure_6.pdf", make_fig6_mitigation_and_boundaries(), "Constructive mitigation L(50) cost trade-offs (B1), distance-decay spatial correlation (B2a), and informative missingness (B2b)", "MITIGATION_DELAY_TIMER.csv; MITIGATION_AOI_GUARD.csv; MITIGATION_ALPHA_FILTER.csv; DISTANCE_DECAY_SPATIAL.csv; INFORMATIVE_MISSINGNESS.csv"),
    ]
    prov_path = OUT_DIR / "FIGURE_PROVENANCE.csv"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    with prov_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure_file", "description", "source_data_files", "generator_script", "sha256", "bytes"])
        for fname, p, desc, src in figs:
            h = sha256_file(p)
            sz = p.stat().st_size
            w.writerow([fname, desc, src, "scripts/generate_figures.py", h, sz])
            print(f"Generated {fname}: {sz} B | SHA-256: {h[:16]}...")


if __name__ == "__main__":
    main()
