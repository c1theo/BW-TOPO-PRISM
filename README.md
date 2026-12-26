# BW-TOPO-PRISM

**Exact-Adjoint Helmholtz-MMA and Closed-Form Morphological Three-Field Robust Topology Optimization Across Six Multi-Physics Engineering Domains**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Preprint: CC-BY-4.0](https://img.shields.io/badge/Preprint-CC--BY--4.0-green.svg)](BW_TOPO_PRISM_PREPRINT.pdf)

**Author:** Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom

![BW-TOPO-PRISM 6-Panel Dashboard](results/bw_topo_prism_dashboard.png)

## Headline Verified Results (180 Unseen Engineering Tasks/Solver, 1,080 Solves, Equal <= 96 FE Budget)

Evaluated across 6 sparse-FEM multi-physics domains (`MBB_Cantilever`, `LBracket_StressConstrained`, `Thermal_HeatSink_2D`, `Compliant_ForceInverter`, `Vibration_Eigenfreq_Max`, `MultiLoad_BridgeArch`; `3` volume-fraction/mesh tiers x `10` unseen boundary/load tasks = `180` tasks/solver x `6` solvers = `1,080` solves) on BOTH nominal binary `0/1` structures AND worst-case `+/- 1`-element morphological erosion/dilation manufacturing tolerance perturbations:

| Solver | Macro Worst-Case Robust | Pooled Med. Robust | Macro Nominal `0/1` | Grayness `M_nd` | Max Vol Viol | 180-Task Robust Wilcoxon |
|---|---:|---:|---:|---:|---:|---|
| **`BW_TOPO_PRISM`** | **`8.57723`** | **`1.98955`** | **`0.62964`** | `5.01%` | **`0.000000`** | Baseline (`#1` Robust, Med, Nom) |
| `Abl_NoContinuation` | `12.21342` | `5.68719` | `7.68782` | `6.59%` | `0.000000` | `141W-1T-38L (p = 6.71e-08)` |
| `SIMP_OC` | `15.19566` | `2.20904` | `5.13419` | `39.83%` | `0.000000` | `128W-4T-48L (p = 3.12e-13)` |
| `SIMP_LBFGSB` | `15.88076` | `3.14257` | `5.04204` | `57.34%` | `0.000000` | `143W-3T-34L (p = 7.25e-16)` |
| `Abl_NoRobustMinMax` | `17.23414` | `11.57038` | `0.88363` | `4.65%` | `0.000000` | `150W-9T-21L (p = 5.76e-22)` |
| `BESO_Discrete` | `18.53250` | `10.38748` | `10.95144` | **`0.00%`** | `0.001009` | `149W-3T-28L (p = 1.48e-16)` |

## Instant Independent Verification

```bash
pip install numpy scipy matplotlib pytest
pytest -v test_topo_op16.py
```

Full preprint PDF: [BW_TOPO_PRISM_PREPRINT.pdf](BW_TOPO_PRISM_PREPRINT.pdf) | Full benchmark report: [TOPO_PRISM_REPORT.md](TOPO_PRISM_REPORT.md)
