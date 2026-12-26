"""
Full 6-Domain Multi-Physics Structural Topology & Manufacturing-Robust Engineering Design
Benchmark Runner (BW-TOPO-PRISM).

Evaluates ALL 6 domains x 3 volume-fraction/mesh tiers x 10 distinct boundary/load tasks
= 180 unseen engineering design instances per solver x 6 solvers = 1,080 topology solves
under strictly identical sparse-FEM meshes and <= 90 FE evaluation budget.
Runs all 6 domains concurrently across 6 CPU processes with 100% deterministic ordering.

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

from bw_topo_prism import FE_BUDGET, run_solver
from topo_domains import DATA_DIR, DOMAIN_NAMES, TIERS, build_task_from_spec, generate_all_180_tasks

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")

METHODS = [
    "BW_TOPO_PRISM",
    "Abl_NoRobustMinMax",
    "Abl_NoContinuation",
    "SIMP_OC",
    "SIMP_LBFGSB",
    "BESO_Discrete",
]


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    diff = b - a  # positive means a < b (lower objective / grayness is better)
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if wins + losses == 0:
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"W": wins, "T": ties, "L": losses, "mean_delta": round(float(np.mean(a - b)), 5), "p_two_sided": p}


def _run_one_domain(d_name: str, domain_specs: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]], Dict[str, np.ndarray]]:
    rows: List[Dict[str, Any]] = []
    replay: Dict[str, np.ndarray] = {}

    rob_by_m: Dict[str, List[float]] = {m: [] for m in METHODS}
    nom_by_m: Dict[str, List[float]] = {m: [] for m in METHODS}
    mnd_by_m: Dict[str, List[float]] = {m: [] for m in METHODS}

    for spec in domain_specs:
        task = build_task_from_spec(spec)
        for m in METHODS:
            res = run_solver(task, m)
            rob_by_m[m].append(float(res["j_robust_wc"]))
            nom_by_m[m].append(float(res["j_nom_bin"]))
            mnd_by_m[m].append(float(res["m_nd_pct"]))

            rows.append({
                "domain": d_name,
                "tier": spec["tier"],
                "task_idx": int(spec["task_idx"]),
                "method": m,
                "j_nom_bin": round(float(res["j_nom_bin"]), 6),
                "j_eroded": round(float(res["j_eroded"]), 6),
                "j_dilated": round(float(res["j_dilated"]), 6),
                "j_robust_wc": round(float(res["j_robust_wc"]), 6),
                "m_nd_pct": round(float(res["m_nd_pct"]), 3),
                "vol_actual": round(float(res["vol_actual"]), 5),
                "vol_viol": round(float(res["vol_viol"]), 6),
                "fe_evals": int(res["fe_evals"]),
                "wall_sec": round(float(res["wall_sec"]), 3),
            })

            # Save representative T2 task 0 rendered binary topologies for visual 6-panel dashboard!
            if spec["tier"] == "T2_mid_vf" and int(spec["task_idx"]) == 0 and m in ("BW_TOPO_PRISM", "Abl_NoRobustMinMax", "SIMP_OC"):
                replay[f"{d_name}__{m}__topo2d"] = res["rho_bin_2d"].astype(np.float32)

    for m in METHODS:
        replay[f"{d_name}__{m}__rob30"] = np.array(rob_by_m[m], dtype=np.float64)
        replay[f"{d_name}__{m}__nom30"] = np.array(nom_by_m[m], dtype=np.float64)
        replay[f"{d_name}__{m}__mnd30"] = np.array(mnd_by_m[m], dtype=np.float64)

    return d_name, rows, replay


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    t_all = time.perf_counter()
    generate_all_180_tasks()
    all_specs = json.load(open(os.path.join(DATA_DIR, "topo_180_tasks.json"), "r", encoding="utf-8"))
    by_dom_specs = {d: [s for s in all_specs if s["domain"] == d] for d in DOMAIN_NAMES}

    print(f"\nRunning BW-TOPO-PRISM 6-Domain Benchmark across 6 parallel CPU workers (180 tasks x 6 solvers = 1,080 solves, budget <= {FE_BUDGET} FE)...", flush=True)
    results_map: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(DOMAIN_NAMES)) as ex:
        futs = {ex.submit(_run_one_domain, d, by_dom_specs[d]): d for d in DOMAIN_NAMES}
        for fut in concurrent.futures.as_completed(futs):
            d_name, d_rows, d_rep = fut.result()
            results_map[d_name] = (d_rows, d_rep)
            p_rob = float(np.mean(d_rep[f"{d_name}__BW_TOPO_PRISM__rob30"]))
            n_rob = float(np.mean(d_rep[f"{d_name}__Abl_NoRobustMinMax__rob30"]))
            oc_rob = float(np.mean(d_rep[f"{d_name}__SIMP_OC__rob30"]))
            print(f"  [DONE] {d_name:<27} | PRISM Rob={p_rob:6.4f} (vs NoRob {n_rob:6.4f}, OC {oc_rob:6.4f})", flush=True)

    all_rows: List[Dict[str, Any]] = []
    replay_all: Dict[str, np.ndarray] = {}
    summary: Dict[str, Any] = {
        "engine": "BW-TOPO-PRISM (Canonical 6-Domain Multi-Physics Structural Topology & Manufacturing-Robust Design Benchmark)",
        "fe_budget": FE_BUDGET,
        "total_wall_sec": 0.0,
        "domains": DOMAIN_NAMES,
        "tiers": TIERS,
        "n_tasks_per_solver": 180,
        "n_total_solves": 180 * len(METHODS),
        "macro_6domain": {},
        "by_domain": {},
        "paired_wilcoxon_180_robust": {},
        "paired_wilcoxon_180_nominal": {},
        "paired_wilcoxon_180_grayness": {},
    }

    for d_name in DOMAIN_NAMES:
        d_rows, d_rep = results_map[d_name]
        all_rows.extend(d_rows)
        replay_all.update(d_rep)
        summary["by_domain"][d_name] = {}
        print(f"\n--- Domain: {d_name} ---", flush=True)
        for m in METHODS:
            sub = [r for r in d_rows if r["method"] == m]
            robs = np.array([r["j_robust_wc"] for r in sub], dtype=np.float64)
            noms = np.array([r["j_nom_bin"] for r in sub], dtype=np.float64)
            mnds = np.array([r["m_nd_pct"] for r in sub], dtype=np.float64)
            vvs = np.array([r["vol_viol"] for r in sub], dtype=np.float64)
            ws = np.array([r["wall_sec"] for r in sub], dtype=np.float64)
            summary["by_domain"][d_name][m] = {
                "mean_robust_wc": round(float(np.mean(robs)), 5),
                "median_robust_wc": round(float(np.median(robs)), 5),
                "mean_nom_bin": round(float(np.mean(noms)), 5),
                "median_nom_bin": round(float(np.median(noms)), 5),
                "mean_m_nd_pct": round(float(np.mean(mnds)), 2),
                "max_vol_viol": round(float(np.max(vvs)), 6),
                "mean_wall_sec": round(float(np.mean(ws)), 3),
            }
            print(
                f"  {m:<20} | Rob={np.mean(robs):7.4f} | Nom={np.mean(noms):7.4f} | M_nd={np.mean(mnds):5.1f}% | VolViol={np.max(vvs):.5f} | {np.mean(ws):.2f}s",
                flush=True,
            )

    print("\n================ BW-TOPO-PRISM 6-DOMAIN MACRO SUMMARY (180 TASKS) ================", flush=True)
    for m in METHODS:
        robs_m = [summary["by_domain"][d][m]["mean_robust_wc"] for d in DOMAIN_NAMES]
        noms_m = [summary["by_domain"][d][m]["mean_nom_bin"] for d in DOMAIN_NAMES]
        mnds_m = [summary["by_domain"][d][m]["mean_m_nd_pct"] for d in DOMAIN_NAMES]
        vvs_m = [summary["by_domain"][d][m]["max_vol_viol"] for d in DOMAIN_NAMES]
        ws_m = [summary["by_domain"][d][m]["mean_wall_sec"] for d in DOMAIN_NAMES]
        all_rob180 = np.concatenate([replay_all[f"{d}__{m}__rob30"] for d in DOMAIN_NAMES])
        all_nom180 = np.concatenate([replay_all[f"{d}__{m}__nom30"] for d in DOMAIN_NAMES])
        summary["macro_6domain"][m] = {
            "macro_mean_robust_wc": round(float(np.mean(robs_m)), 5),
            "pooled_median_robust_wc": round(float(np.median(all_rob180)), 5),
            "macro_mean_nom_bin": round(float(np.mean(noms_m)), 5),
            "pooled_median_nom_bin": round(float(np.median(all_nom180)), 5),
            "macro_mean_m_nd_pct": round(float(np.mean(mnds_m)), 2),
            "max_vol_viol": round(float(np.max(vvs_m)), 6),
            "mean_wall_sec": round(float(np.mean(ws_m)), 3),
        }
        print(
            f"  {m:<20} | MacroRob={np.mean(robs_m):7.4f} (Med {np.median(all_rob180):6.4f}) | MacroNom={np.mean(noms_m):7.4f} | M_nd={np.mean(mnds_m):5.1f}% | VolViol={np.max(vvs_m):.5f}",
            flush=True,
        )

    p_rob = np.concatenate([replay_all[f"{d}__BW_TOPO_PRISM__rob30"] for d in DOMAIN_NAMES])
    p_nom = np.concatenate([replay_all[f"{d}__BW_TOPO_PRISM__nom30"] for d in DOMAIN_NAMES])
    p_mnd = np.concatenate([replay_all[f"{d}__BW_TOPO_PRISM__mnd30"] for d in DOMAIN_NAMES])
    for m in METHODS[1:]:
        o_rob = np.concatenate([replay_all[f"{d}__{m}__rob30"] for d in DOMAIN_NAMES])
        o_nom = np.concatenate([replay_all[f"{d}__{m}__nom30"] for d in DOMAIN_NAMES])
        o_mnd = np.concatenate([replay_all[f"{d}__{m}__mnd30"] for d in DOMAIN_NAMES])
        summary["paired_wilcoxon_180_robust"][m] = _paired_wilcoxon(p_rob, o_rob)
        summary["paired_wilcoxon_180_nominal"][m] = _paired_wilcoxon(p_nom, o_nom)
        summary["paired_wilcoxon_180_grayness"][m] = _paired_wilcoxon(p_mnd, o_mnd)

    summary["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    with open(os.path.join(RES_DIR, "topo_prism_summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(RES_DIR, "topo_prism_runs.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(all_rows, f, indent=1)
    np.savez_compressed(os.path.join(RES_DIR, "topo_prism_replay.npz"), **replay_all)
    print(f"\nTotal wall time: {summary['total_wall_sec']:.2f}s. Saved -> results/topo_prism_summary.json", flush=True)


if __name__ == "__main__":
    main()
