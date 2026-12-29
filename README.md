# MACE High-Pressure & Tension EOS Study (`ddmms/ml-peg#1119` & `mace-foundations#87`)

Extreme-volume compression (`0.70–0.90 V_ref`) and tension (`1.00–1.30 V_ref`) equation-of-state study across ACWF elemental solids (`BCC`, `FCC`, `SC`, `Diamond`) using converged **GPAW** plane-wave DFT (`PBE` and `r²SCAN`, `ecut = 700 eV`, `12x12x12` Gamma-centered k-points, `800 eV` pilot verification within `< 0.01 GPa` on `Al-FCC`).

- **Upstream Benchmark PR:** [`ddmms/ml-peg#1127`](https://github.com/ddmms/ml-peg/pull/1127) (for [`ddmms/ml-peg#1119`](https://github.com/ddmms/ml-peg/issues/1119))
- **Motivational Bug:** [`ACEsuit/mace-foundations#87`](https://github.com/ACEsuit/mace-foundations/issues/87) (`fcc Al` negative pressure rollover in `mace-mh-0`)

---

## Key Findings

### 1. Step 1: Exact Failure Mechanism in `mace-mh-0` vs `mace-mh-1`
Layer-by-layer decomposition on `fcc Al` (`0.70–1.30 V_ref`, `r_min = 2.511–3.087 Å`, see [`probe_mh0_vs_mh1.py`](probe_mh0_vs_mh1.py) and [`outputs/mh0_vs_mh1_mechanistic.json`](outputs/mh0_vs_mh1_mechanistic.json)):
- **`ZBLBasis` is exact `0.0000 eV`** throughout `0.70–1.30 V0` because interatomic distances remain above the ZBL switching cutoff, so ZBL cannot prevent `0.70–0.90 V0` collapse.
- **`mh-0` collapses across ALL heads** at `0.70 V0` on `fcc Al`: `matpes_r2scan` (`-70.10 GPa`), `omat_pbe` (`-90.65 GPa`), `mp_pbe_refit_add` (`-51.97 GPa`), while `mh-1` stays monotonically repulsive (`+67.23`, `+67.95`, `+64.59 GPa`).
- Deeper 11-crystal probe ([`step3_mechanism_deep.py`](step3_mechanism_deep.py), [`outputs/step3_mechanism/mh0_vs_mh1_deep_mechanism.png`](outputs/step3_mechanism/mh0_vs_mh1_deep_mechanism.png)): the same collapse/blowup pattern (`Al-FCC`, `Sm-SC`, `Pr-SC`, `Nd-BCC`, `S-FCC`) tracks closely across **both** `matpes_r2scan` and `omat_pbe` heads within `mh-0` (shared `radial_embedding` + message-passing trunk). While `mh-1` stabilizes `Al-FCC` via stronger linear `readout_0` repulsion (`+0.893 eV/atom`), it still collapses on `Mn-FCC`/`Mn-BCC` (`dRO1 = -1.10`/`-1.29 eV/atom`) and explodes on compressed lanthanides (`Sm-SC`: `+331,587 GPa`, `dRO1 = +981.1 eV/atom`), consistent with equilibrium-biased training data blind spots analyzed in Loew *et al.* ([arXiv:2508.17792](https://arxiv.org/abs/2508.17792)) and De Breuck *et al.* ([arXiv:2610.14891](https://arxiv.org/abs/2610.14891)).

### 2. Step 2: 8-Model MLIP Leaderboard (`284/284` r²SCAN & `284/284` PBE Converged DFT Crystals)
Evaluated across all `284` GPAW-supported ACWF solids (`step2_eval_mlip.py`, [`outputs/step2_mlip_latest/mlip_leaderboard.csv`](outputs/step2_mlip_latest/mlip_leaderboard.csv)):

| Model | XC | `N` | Median Comp P MAE (GPa) | Mean Comp P MAE (GPa) | Turning Points % (`count`) | Tensile MAE (GPa) |
|---|---:|---:|---:|---:|---:|---:|
| **`mace-matpes-r2scan-0`** | r²SCAN | 284 | `4.182` | **`10.489`** | `9.51%` (27) | `1.118` |
| `mh-0__matpes_r2scan` | r²SCAN | 284 | `4.620` | `62.874` | `14.44%` (41) | `1.368` |
| `mh-1__matpes_r2scan` | r²SCAN | 284 | `3.589` | **`1205.245`** | `11.62%` (33) | `0.773` |
| **`mace-matpes-pbe-0`** | PBE | 284 | `4.420` | **`8.851`** | `5.99%` (17) | `0.901` |
| `mh-0__omat_pbe` | PBE | 284 | `3.727` | `61.510` | `13.38%` (38) | `1.133` |
| `mh-1__omat_pbe` | PBE | 284 | `3.982` | **`1067.660`** | `12.32%` (35) | `0.575` |
| **`medium-omat-0`** | PBE | 284 | **`2.838`** | `20.179` | **`3.52%` (10)** | `0.600` |
| `medium-mpa-0` | PBE | 284 | `3.236` | `13.488` | `8.10%` (23) | `1.004` |

Notably, even **`mh-1`**, which avoids `fcc Al` collapse, exhibits severe repulsive blowups on compressed lanthanides (`Sm-SC`: `+331,588 GPa`, `Pm-SC`: `+311,296 GPa`, `Nd-SC`: `+146,498 GPa`), while **`mh-0`** shows both negative-pressure collapses (`Sm-SC`: `-1,352.5 GPa`, `Pr-SC`: `-532.3 GPa`, `Al-FCC`: `-61.5 GPa`) and extreme positive blowups (`S-FCC`: `+29,586 GPa`).

### 3. Step 3: Minimal Compressed-Data Fix for `mh-0` (`step3_finetune_ablation.py`)
40-epoch fine-tuning ablation on NVIDIA L4 GPU across all **`284 / 284`** r²SCAN + PBE DFT crystals ([`outputs/step3_ablation/ablation_summary.csv`](outputs/step3_ablation/ablation_summary.csv)):

| Run | r²SCAN Comp MAE (GPa) | r²SCAN RMSE (GPa) | Unseen Elem MAE (GPa) | `Al-FCC` P(0.70) (GPa) | Sign Flips | `V0` Err (%) | `omat` Amb Drift (GPa) | `omat` Comp MAE (GPa) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_mh0` | `62.874` | `1023.453` | `12.24` | `-61.47` | `105` | `3.834` | `0.000` | `61.510` |
| `readouts_N12_replay` | `60.716` | `999.368` | `10.72` | `+31.14` | `82` | `2.833` | **`0.0001`** | `61.510` |
| `lastblk_N12_replay` | `44.235` | `764.603` | `9.39` | `+55.18` | `71` | `2.799` | `3.824` | `44.653` |
| `full_N6_replay` | `40.816` | `663.162` | `8.85` | `+18.32` | `81` | `2.897` | `1.887` | `41.634` |
| `full_N20_both_amb` | `20.511` | `288.800` | `8.07` | `+49.88` | `42` | `2.959` | `3.272` | `20.235` |
| `full_N30_both_amb` | `34.688` | `583.358` | `8.28` | `+54.10` | `68` | `2.772` | `2.281` | `35.074` |
| `full_N30_dual_dft` | `26.359` | `439.951` | `7.01` | `+24.45` | `47` | `2.776` | `3.727` | `26.505` |
| **`full_N50_dual_dft`** (`~2%` data) | **`12.746`** | **`96.109`** | **`6.86`** | **`+55.10`** | **`38`** | **`2.737`** | `3.750` | **`13.329`** |

Crucially, isolating `omat_pbe` ambient drift (`0.85–1.15 V0`) from full-range `omat_head_p_drift` (`29.9 GPa`) shows that earlier large cross-head shifts came from **fixing `omat_pbe`'s own compression collapse (`61.51 → 13.33 GPa`)**, while equilibrium `omat_pbe` ambient pressures drift by only `3.75 GPa` and equilibrium ACWF `V0`/`B0` accuracy improves (`3.834% → 2.737%`, `18.396% → 16.867%`).

![EOS Curves Comparison](outputs/step3_ablation/eos_curves_comparison.png)
![Ablation Summary](outputs/step3_ablation/ablation_summary.png)

---

## Repository Structure
- `run_gpaw_pilot.py`: Resumable MPI/serial GPAW (`PW`, `PBE` + `r²SCAN`) DFT generator with ACWF EOS cross-validation (`b0 = dv2 * v0`).
- `step2_eval_mlip.py`: Batched GPU/CPU 8-model MACE evaluator for `ml-peg#1119` metrics.
- `step3_finetune_ablation.py`: Parameter-scope (`readout_1_only`, `readouts_all`, `last_block_plus_readouts`, `full_model`) + dual-DFT / ambient replay ablation suite.
- `auto_sync.py` & `test_auto_sync.py`: Incremental crystal ingestion, quality-gated (`ruff`, `numpydoc`, `pytest`) sync to [`ddmms/ml-peg#1127`](https://github.com/ddmms/ml-peg/pull/1127), and progress tracking (`PROGRESS.md`).
- `probe_mh0_vs_mh1.py`, `reproduce_fcc_al.py`, `screen_acwf_unaries.py`: Step 1 reproduction and mechanistic decomposition scripts.
