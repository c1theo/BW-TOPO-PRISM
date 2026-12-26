"""
300-DPI 6-Panel Publication Dashboard for BW-TOPO-PRISM (Canonical 6-Domain Multi-Physics
Structural Topology & Manufacturing-Robust Engineering Design Benchmark, 1,080 Solves).

Top row:
  (A) Worst-Case Manufacturing-Robust Objective (Eroded/Blueprint/Dilated) across 6 Domains
  (B) Robustness vs 0-1 Discreteness (M_nd %) Pareto Frontier across ALL 6 Solvers
  (C) Macro 6-Domain Robust vs Nominal Performance Bar Comparison
Bottom row (Visual Rendered Binary 0/1 Structural Topologies from BW-TOPO-PRISM, T2 Task 0):
  (D) MBB Cantilever & L-Bracket Stress-Constrained (side-by-side crisp binary silhouettes)
  (E) 2D Thermal Heat Sink & Compliant Force Inverter
  (F) Eigenfrequency-Maximized Beam & Multi-Load Bridge Arch

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")


def main() -> None:
    with open(os.path.join(RES_DIR, "topo_prism_summary.json"), "r", encoding="utf-8") as f:
        s = json.load(f)
    z = np.load(os.path.join(RES_DIR, "topo_prism_replay.npz"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.35, left=0.055, right=0.97, top=0.895, bottom=0.065)

    fig.suptitle(
        "BW-TOPO-PRISM: Exact-Adjoint Helmholtz-MMA & Three-Field Robust Topology Optimization Across 6 Multi-Physics Domains",
        fontsize=12.4, fontweight="bold", color="#0F172A", y=0.962,
    )
    fig.text(
        0.5, 0.928,
        "6 Sparse-FEM Domains x 3 Volume Tiers x 10 Tasks = 180 Unseen Designs/Solver (1,080 Solves, Equal <=96 FE Budget, +/-1-Elem Tolerance)",
        ha="center", fontsize=9.0, color="#475569",
    )

    doms = s["domains"]
    dom_lbls = ["MBB Cant.", "L-Bracket", "Heat Sink", "Inverter", "Eigenfreq", "Bridge"]
    methods = list(s["macro_6domain"].keys())
    short = {
        "BW_TOPO_PRISM": "BW-TOPO-PRISM",
        "Abl_NoRobustMinMax": "Abl: No Robust",
        "Abl_NoContinuation": "Abl: No Cont.",
        "SIMP_OC": "SIMP-OC",
        "SIMP_LBFGSB": "SIMP-LBFGSB",
        "BESO_Discrete": "BESO-Discrete",
    }
    cols = ["#059669", "#14B8A6", "#0284C7", "#2563EB", "#D97706", "#7C3AED"]

    # Panel A: Per-Domain Worst-Case Manufacturing-Robust Objective (normalized to BW-TOPO-PRISM = 1.00)
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(doms))
    w = 0.135
    for idx, (m, col) in enumerate(zip(methods, cols)):
        vals = []
        for d in doms:
            v_p = max(s["by_domain"][d]["BW_TOPO_PRISM"]["mean_robust_wc"], 1e-6)
            vals.append(min(s["by_domain"][d][m]["mean_robust_wc"] / v_p, 4.5))
        ax1.bar(x + (idx - 2.5) * w, vals, width=w, label=short[m], color=col, alpha=0.92, edgecolor="white", linewidth=0.35)
    ax1.axhline(1.0, color="#059669", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.set_ylim(0, 5.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_lbls, fontsize=8.0, rotation=18, ha="right")
    ax1.set_ylabel("Worst-Case Robust Obj. / PRISM (lower better)", fontsize=8.0, fontweight="bold")
    ax1.set_title("(A) Manufacturing-Robust Ratio Across 6 Domains", fontsize=9.5, fontweight="bold", color="#0F172A", pad=7)
    ax1.legend(fontsize=6.3, ncol=2, loc="upper right", frameon=True, framealpha=0.95)

    # Panel B: Robustness vs 0-1 Discreteness (M_nd %) Pareto Frontier
    ax2 = fig.add_subplot(gs[0, 1])
    b_offsets = {
        "BW_TOPO_PRISM": (8, 3),
        "Abl_NoRobustMinMax": (8, 2),
        "Abl_NoContinuation": (8, 2),
        "SIMP_OC": (-46, -14),
        "SIMP_LBFGSB": (-70, -4),
        "BESO_Discrete": (8, -2),
    }
    for idx, (m, col) in enumerate(zip(methods, cols)):
        mnd = s["macro_6domain"][m]["macro_mean_m_nd_pct"]
        rob = s["macro_6domain"][m]["macro_mean_robust_wc"]
        sz = 190 if m == "BW_TOPO_PRISM" else 95
        mk = "*" if m == "BW_TOPO_PRISM" else "o"
        ax2.scatter([mnd], [rob], s=sz, color=col, marker=mk, edgecolor="#0F172A", linewidth=0.7, zorder=4)
        dx_o, dy_o = b_offsets[m]
        ax2.annotate(short[m], (mnd, rob), xytext=(dx_o, dy_o), textcoords="offset points", fontsize=7.3, fontweight="bold" if m == "BW_TOPO_PRISM" else "normal")
    ax2.set_xlim(-4, 64)
    ax2.set_xlabel("0-1 Discrete Grayness M_nd (%, lower = crisper 0/1)", fontsize=8.1, fontweight="bold")
    ax2.set_ylabel("Macro Worst-Case Robust Objective (lower better)", fontsize=8.1, fontweight="bold")
    ax2.set_title("(B) Manufacturing Robustness vs Discreteness Pareto", fontsize=9.5, fontweight="bold", color="#0F172A", pad=7)

    # Panel C: Macro 6-Domain Robust & Nominal Binary Objective Bar Chart
    ax3 = fig.add_subplot(gs[0, 2])
    y_pos = np.arange(len(methods))
    rob_vals = [s["macro_6domain"][m]["macro_mean_robust_wc"] for m in methods]
    nom_vals = [s["macro_6domain"][m]["macro_mean_nom_bin"] for m in methods]
    h = 0.36
    b1 = ax3.barh(y_pos - h / 2.0, rob_vals, height=h, color=cols, alpha=0.93, edgecolor="white", label="Worst-Case (+/-1 Tol.)")
    ax3.barh(y_pos + h / 2.0, nom_vals, height=h, color=cols, alpha=0.40, edgecolor="#334155", linewidth=0.5, label="Nominal Binary 0/1")
    for bar, val in zip(b1, rob_vals):
        ax3.text(val + 0.04 * max(rob_vals), bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", fontsize=7.4, fontweight="bold")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([short[m] for m in methods], fontsize=8.0)
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(rob_vals) * 1.24)
    ax3.set_xlabel("Macro 6-Domain Objective (lower better)", fontsize=8.1, fontweight="bold")
    ax3.set_title("(C) Macro Worst-Case Robust vs Nominal Objective", fontsize=9.5, fontweight="bold", color="#0F172A", pad=7)
    ax3.legend(fontsize=6.8, loc="lower right", frameon=True, framealpha=0.95)

    # Bottom Row: Rendered 6-Domain Crisp Binary 0/1 Structures Designed by BW-TOPO-PRISM!
    pairs = [
        (0, "(D) Structural: MBB Cantilever & L-Bracket", [("MBB_Cantilever", "MBB Cantilever"), ("LBracket_StressConstrained", "L-Bracket (Stress)")]),
        (1, "(E) Thermal & Compliant: Heat Sink & Inverter", [("Thermal_HeatSink_2D", "2D Thermal Heat Sink"), ("Compliant_ForceInverter", "Compliant Inverter")]),
        (2, "(F) Dynamics & Civil: Eigenfreq & Bridge Arch", [("Vibration_Eigenfreq_Max", "Eigenfreq. Max Beam"), ("MultiLoad_BridgeArch", "Multi-Load Bridge Arch")]),
    ]
    for col_i, panel_title, dom_pair in pairs:
        sub_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, col_i], wspace=0.14)
        # Invisible parent axes solely for crisp panel title
        ax_p = fig.add_subplot(gs[1, col_i], frameon=False)
        ax_p.set_xticks([]); ax_p.set_yticks([]); ax_p.grid(False)
        ax_p.set_title(panel_title, fontsize=9.4, fontweight="bold", color="#0F172A", pad=12)
        for j, (d_key, sub_lbl) in enumerate(dom_pair):
            ax_s = fig.add_subplot(sub_gs[0, j])
            arr = z[f"{d_key}__BW_TOPO_PRISM__topo2d"].T  # (nely, nelx)
            ax_s.imshow(1.0 - arr, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest", aspect="equal")
            ax_s.set_xticks([]); ax_s.set_yticks([]); ax_s.grid(False)
            for spn in ax_s.spines.values():
                spn.set_visible(True)
                spn.set_edgecolor("#475569")
                spn.set_linewidth(0.8)
            rob_d = s["by_domain"][d_key]["BW_TOPO_PRISM"]["mean_robust_wc"]
            mnd_d = s["by_domain"][d_key]["BW_TOPO_PRISM"]["mean_m_nd_pct"]
            ax_s.set_xlabel(f"{sub_lbl}\nRob={rob_d:.3f} | M_nd={mnd_d:.1f}%", fontsize=7.5, fontweight="bold", color="#0F172A", labelpad=4)

    out_path = os.path.join(RES_DIR, "bw_topo_prism_dashboard.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({os.path.getsize(out_path):,} B)")


if __name__ == "__main__":
    main()
