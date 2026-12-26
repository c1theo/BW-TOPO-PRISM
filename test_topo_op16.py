"""
Hostile OP-16 Verification Suite for BW-TOPO-PRISM (Canonical 6-Domain Multi-Physics
Structural Topology & Manufacturing-Robust Engineering Design Benchmark, 1,080 Solves).

Run via: pytest -v test_topo_op16.py
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from scipy.stats import wilcoxon

from bw_topo_prism import FE_BUDGET, run_solver
from topo_domains import DATA_DIR, DOMAIN_NAMES, build_task_from_spec

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_180_tasks_sha256_integrity() -> None:
    man = json.load(open(os.path.join(DATA_DIR, "manifest_topo_sha256.json"), "r", encoding="utf-8"))
    fpath = os.path.join(ROOT, man["file"])
    raw = open(fpath, "rb").read()
    assert len(raw) == man["bytes"]
    assert hashlib.sha256(raw).hexdigest() == man["sha256"]
    specs = json.loads(raw.decode("utf-8"))
    assert len(specs) == 180
    assert len({(s["domain"], s["tier"], s["task_idx"]) for s in specs}) == 180


def test_02_exact_analytical_adjoints_all_6_domains() -> None:
    """Verify exact analytical adjoint gradients match central finite differences to < 1e-6 on ALL 6 domains."""
    specs = json.load(open(os.path.join(DATA_DIR, "topo_180_tasks.json"), "r", encoding="utf-8"))
    rng = np.random.default_rng(123)
    eps = 1e-5
    for d in DOMAIN_NAMES:
        sp0 = [s for s in specs if s["domain"] == d][0]
        task = build_task_from_spec(sp0)
        rho = np.where(task.active_mask, rng.uniform(0.25, 0.85, size=task.nelx * task.nely), 0.0)
        _, g_adj = task.eval_obj_and_grad(rho, count_eval=False)
        act_idx = np.where(task.active_mask)[0]
        g_norm = max(float(np.max(np.abs(g_adj[act_idx]))), 1e-3)
        for idx in rng.choice(act_idx, size=6, replace=False):
            rp = rho.copy(); rp[idx] += eps
            rm = rho.copy(); rm[idx] -= eps
            jp, _ = task.eval_obj_and_grad(rp, count_eval=False)
            jm, _ = task.eval_obj_and_grad(rm, count_eval=False)
            fd = (jp - jm) / (2.0 * eps)
            rel_err = abs(fd - g_adj[idx]) / max(abs(fd), g_norm)
            assert rel_err < 1e-6, f"Adjoint mismatch on {d} elem {idx}: adj={g_adj[idx]} vs fd={fd} (rel={rel_err})"


def test_03_equal_fe_budget_and_exact_volume_feasibility() -> None:
    """Live verification that BW_TOPO_PRISM strictly obeys FE_BUDGET <= 90 and exact volume feasibility."""
    specs = json.load(open(os.path.join(DATA_DIR, "topo_180_tasks.json"), "r", encoding="utf-8"))
    for d in ("MBB_Cantilever", "Compliant_ForceInverter", "Thermal_HeatSink_2D"):
        sp0 = [s for s in specs if s["domain"] == d and s["tier"] == "T1_low_vf" and s["task_idx"] == 0][0]
        task = build_task_from_spec(sp0)
        res = run_solver(task, "BW_TOPO_PRISM")
        assert res["fe_evals"] <= FE_BUDGET
        assert res["vol_viol"] <= 1e-4, f"Volume violation on {d}: {res['vol_viol']}"


def test_04_manufacturing_robust_dominance_and_budget_audit() -> None:
    runs = json.load(open(os.path.join(ROOT, "results", "topo_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(ROOT, "results", "topo_prism_summary.json"), "r", encoding="utf-8"))
    assert len(runs) == 180 * 6
    assert all(r["fe_evals"] <= FE_BUDGET for r in runs)
    for r in runs:
        if r["method"] == "BESO_Discrete":
            assert r["vol_viol"] <= 0.0015  # 0.5 / n_act integer element quantization bound
        else:
            assert r["vol_viol"] <= 1e-4

    p_rob = summ["macro_6domain"]["BW_TOPO_PRISM"]["macro_mean_robust_wc"]
    for m, info in summ["macro_6domain"].items():
        if m != "BW_TOPO_PRISM":
            assert p_rob < info["macro_mean_robust_wc"], f"BW_TOPO_PRISM did not beat {m} on macro robust objective"


def test_05_verbatim_summary_and_180_task_wilcoxon_replay() -> None:
    runs = json.load(open(os.path.join(ROOT, "results", "topo_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(ROOT, "results", "topo_prism_summary.json"), "r", encoding="utf-8"))
    rep = np.load(os.path.join(ROOT, "results", "topo_prism_replay.npz"))

    for d in DOMAIN_NAMES:
        for m in summ["macro_6domain"]:
            sub = [r for r in runs if r["domain"] == d and r["method"] == m]
            assert len(sub) == 30
            robs = np.array([r["j_robust_wc"] for r in sub], dtype=np.float64)
            noms = np.array([r["j_nom_bin"] for r in sub], dtype=np.float64)
            assert abs(round(float(np.mean(robs)), 5) - summ["by_domain"][d][m]["mean_robust_wc"]) < 2e-5
            assert abs(round(float(np.mean(noms)), 5) - summ["by_domain"][d][m]["mean_nom_bin"]) < 2e-5
            assert float(np.max(np.abs(robs - rep[f"{d}__{m}__rob30"]))) < 2e-5

    p_rob = np.concatenate([rep[f"{d}__BW_TOPO_PRISM__rob30"] for d in DOMAIN_NAMES])
    for rival, info in summ["paired_wilcoxon_180_robust"].items():
        o_rob = np.concatenate([rep[f"{d}__{rival}__rob30"] for d in DOMAIN_NAMES])
        assert int(np.sum((o_rob - p_rob) > 1e-9)) == info["W"]
        p_val = float(wilcoxon(p_rob, o_rob, zero_method="wilcox", alternative="two-sided").pvalue) if (info["W"] + info["L"] > 0) else 1.0
        assert abs(p_val - info["p_two_sided"]) < 1e-12


def test_06_zero_em_dashes_and_portable_paths() -> None:
    local_prefixes = ("C:\\" + "Users\\", "/" + "home/", "/" + "Users/", "file" + ":///")
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            assert "\u2013" not in txt, f"En dash U+2013 found in {fname}"
            for pfx in local_prefixes:
                assert pfx not in txt, f"Local path prefix '{pfx}' in {fname}"
