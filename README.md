# MACE High-Pressure & Tension EOS Study (`ddmms/ml-peg#1119` & `mace-foundations#87`)

Extreme-volume compression (`0.70–0.90 V_ref`) and tension (`1.00–1.30 V_ref`) equation-of-state study across all **`284 / 284` GPAW-supported ACWF elemental solids** (`BCC`, `FCC`, `SC`, `Diamond`) using converged **GPAW** plane-wave DFT (`PBE` and `r²SCAN`, `ecut = 700 eV`, `12×12×12` Γ-centered `k`-points, `FermiDirac(0.05)`, verified against `800 eV` pilots on `Al-FCC` within `< 0.01 GPa` and ACWF all-electron PBE `V₀` within `0.2–0.4%`).

- **Upstream Benchmark PR:** [`ddmms/ml-peg#1127`](https://github.com/ddmms/ml-peg/pull/1127) (for [`ddmms/ml-peg#1119`](https://github.com/ddmms/ml-peg/issues/1119))
- **Motivational Bug:** [`ACEsuit/mace-foundations#87`](https://github.com/ACEsuit/mace-foundations/issues/87) (`fcc Al` negative-pressure rollover in `mace-mh-0`)

*(Dataset scope: `284` solids out of `384` ACWF unary XSF structures — excluding `48` noble/diatomic gases and `52` `Z > 88` actinide phases without GPAW PAW setups. Complete paired `PBE` + `r²SCAN` coverage is `284 / 284` (`100%`), including PBE-wavefunction/density warm-started r²SCAN convergence for `Cs-Diamond`, `Cs-SC`, `I-Diamond`, and `Sc-Diamond`; see [`PROGRESS.md`](PROGRESS.md).)*

---

## Key Findings

### 1. Step 1: Exact Failure Mechanism in `mace-mh-0` vs `mace-mh-1`
Layer-by-layer decomposition on `fcc Al` (`0.70–1.30 V_ref`, `r_min = 2.511–3.087 Å`, see [`probe_mh0_vs_mh1.py`](probe_mh0_vs_mh1.py) and [`outputs/mh0_vs_mh1_mechanistic.json`](outputs/mh0_vs_mh1_mechanistic.json)):
- **`ZBLBasis` is exact `0.0000 eV`** throughout `0.70–1.30 V₀` because interatomic distances remain above the ZBL switching onset, so ZBL cannot rescue `0.70–0.90 V₀` collapse.
- **`mh-0` collapses across ALL tested heads** at `0.70 V₀` on `fcc Al`: `matpes_r2scan` (`-70.10 GPa`), `omat_pbe` (`-90.65 GPa`), `mp_pbe_refit_add` (`-51.97 GPa`), while `mh-1` stays monotonically repulsive (`+67.23`, `+67.95`, `+64.59 GPa`).
- **11-crystal deep decomposition** ([`step3_mechanism_deep.py`](step3_mechanism_deep.py), [`outputs/step3_mechanism/layer_decomposition_11crystals.csv`](outputs/step3_mechanism/layer_decomposition_11crystals.csv)): the same collapse/blowup pattern (`Al-FCC`, `Sm-SC`, `Pr-SC`, `Nd-BCC`, `S-FCC`) tracks closely across **both** `matpes_r2scan` and `omat_pbe` heads within `mh-0` (shared learnable `radial_embedding` + `128`-channel message-passing trunk). While `mh-1` stabilizes `Al-FCC` via stronger linear `readout_0` repulsion (`+0.893 eV/atom`), it still collapses on `Mn-FCC`/`Mn-BCC` (`dRO1 = -1.10`/`-1.29 eV/atom`) and explodes on compressed lanthanides (`Sm-SC`: `+331,587 GPa`, `dRO1 = +981.1 eV/atom`), matching the equilibrium-biased training data blind spots analyzed in Loew *et al.* ([arXiv:2508.17792](https://arxiv.org/abs/2508.17792)) and De Breuck *et al.* ([arXiv:2610.14891](https://arxiv.org/abs/2610.14891)).

![mh-0 vs mh-1 Layer Decomposition](outputs/step3_mechanism/mh0_vs_mh1_deep_mechanism.png)

### 2. Step 2: 8-Model MLIP Leaderboard (`284/284` r²SCAN & `284/284` PBE Converged DFT Crystals)
Evaluated using the exact `ml-peg#1127` self-`V₀` protocol (`0.70–1.30 V₀_MLIP` vs `Pchip`-normalized DFT `V / V₀_DFT`, [`step2_eval_mlip.py`](step2_eval_mlip.py), [`outputs/step2_mlip_latest/mlip_leaderboard.csv`](outputs/step2_mlip_latest/mlip_leaderboard.csv), `skipped_z = 0`):

| Model | XC | `N` | Median Comp P MAE (GPa) | Mean Comp P MAE (GPa) | Turning Points % (`count`) | Tensile MAE (GPa) |
|---|---:|---:|---:|---:|---:|---:|
| **`mace-matpes-r2scan-0`** | r²SCAN | 284 | **`3.352`** | **`19.019`** | **`4.23%` (12)** | `1.067` |
| `mh-0__matpes_r2scan` | r²SCAN | 284 | `4.621` | `181.157` | `10.21%` (29) | `1.300` |
| `mh-1__matpes_r2scan` | r²SCAN | 284 | `3.391` | **`405736.268`** | `7.75%` (22) | `0.734` |
| **`mace-matpes-pbe-0`** | PBE | 284 | `3.724` | **`10.689`** | `5.28%` (15) | `0.835` |
| `mh-0__omat_pbe` | PBE | 284 | `4.241` | `184.461` | `11.97%` (34) | `1.045` |
| `mh-1__omat_pbe` | PBE | 284 | `4.052` | **`116355.719`** | `10.21%` (29) | `0.606` |
| **`medium-omat-0`** | PBE | 284 | **`3.342`** | `33.621` | **`3.17%` (9)** | `0.623` |
| `medium-mpa-0` | PBE | 284 | `4.093` | `15.590` | `8.80%` (25) | `0.956` |

Notably, even **`mh-1`**, which avoids `fcc Al` collapse, exhibits severe repulsive blowups on compressed lanthanides (`Sm-SC`: `+331,588 GPa`, `Pm-SC`: `+311,296 GPa`, `Nd-SC`: `+146,498 GPa`), while **`mh-0`** shows both negative-pressure collapses (`Sm-SC`: `-1,352.5 GPa`, `Pr-SC`: `-532.3 GPa`, `Al-FCC`: `-61.5 GPa`) and extreme positive blowups (`S-FCC`: `+29,586 GPa`).

### 3. Step 3: Minimal Compressed-Data Fix Without Forgetting Elsewhere (`step3_finetune_ablation.py`)
40-epoch fine-tuning ablation on NVIDIA L4 GPU across all **`284 / 284`** r²SCAN + PBE DFT crystals ([`outputs/step3_ablation/ablation_summary.csv`](outputs/step3_ablation/ablation_summary.csv)):

| Run | r²SCAN Comp MAE (GPa) | r²SCAN RMSE (GPa) | Unseen Elem MAE (GPa) | `Al-FCC` P(0.70) (GPa) | Sign Flips | `V₀` Err (%) | `omat` Amb Drift (GPa) | `omat` Comp MAE (GPa) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_mh0` | `62.874` | `1023.453` | `12.24` | `-61.47` | `105` | `3.834` | `0.000` | `61.510` |
| `readout1_N4_replay` | `61.152` | `998.518` | `11.61` | `+26.85` | `84` | `2.975` | **`0.0001`** | `61.510` |
| `readouts_N12_replay` | `60.716` | `999.368` | `10.72` | `+31.14` | `82` | `2.833` | **`0.0001`** | `61.510` |
| `lastblk_N12_replay` | `44.235` | `764.603` | `9.39` | `+55.18` | `71` | `2.799` | `3.824` | `44.653` |
| `full_N6_replay` | `40.816` | `663.162` | `8.85` | `+18.32` | `81` | `2.897` | `1.887` | `41.634` |
| `full_N12_replay` | `42.978` | `710.612` | `8.68` | `-6.01` | `86` | `2.938` | `1.788` | `43.908` |
| `full_N20_both_amb` | `20.511` | `288.800` | `8.07` | `+49.88` | `42` | `2.959` | `3.272` | `20.235` |
| `full_N30_both_amb` | `34.688` | `583.358` | `8.28` | `+54.10` | `68` | `2.772` | `2.281` | `35.074` |
| `full_N30_dual_dft` | `26.359` | `439.951` | `7.01` | `+24.45` | `47` | `2.776` | `3.727` | `26.505` |
| **`full_N50_dual_dft`** (`~2%` data) | **`12.746`** | **`96.109`** | **`6.86`** | **`+55.10`** | **`38`** | **`2.737`** | `3.750` | **`13.329`** |

**Why readout-only fails and ~1–2% full-model dual-replay works:**
1. Freezing the trunk (`readout1_N4_replay` / `readouts_N12_replay`) stabilizes `Al-FCC` (`-61.47 → +31.14 GPa`) with near-zero `omat_pbe` drift (`0.0001 GPa`), yet global compression MAE remains `~61 GPa` because extreme outliers (`Sm-SC`, `Nd-BCC`) stem from upstream `radial_embedding` + message-passing features.
2. Unfreezing the full model with `N = 20` (`< 0.8%`) to `N = 50` (`~2%`) compressed frames plus ambient replay on both heads (`full_N20_both_amb`, `full_N50_dual_dft`) cuts global r²SCAN MAE by **`5×`** (`62.87 → 12.75 GPa`) and RMSE by **`10×`** (`1023.5 → 96.1 GPa`) while simultaneously fixing `omat_pbe` compression MAE (`61.51 → 13.33 GPa`), keeping `omat_pbe` ambient drift (`0.85–1.15 V₀`) to `3.75 GPa`, and improving equilibrium `V₀`/`B₀` error (`3.834% → 2.737%`, `18.396% → 16.867%`).

![EOS Curves Comparison](outputs/step3_ablation/eos_curves_comparison.png)
![Ablation Summary](outputs/step3_ablation/ablation_summary.png)

---

## Reproducing Results

```bash
pip install -r requirements.txt

# Verify data integrity & pipeline unit tests
pytest test_auto_sync.py test_study_smoke.py

# Step 1: Reproduce fcc Al bug, layer decomposition, and 11-crystal deep probe
python reproduce_fcc_al.py
python probe_mh0_vs_mh1.py
python step3_mechanism_deep.py

# Step 2: Evaluate all 8 foundation models across the 284 converged DFT crystals
python step2_eval_mlip.py --dft-dir dft_pilot_gpaw --device auto

# Step 3: Run the GPU minimal-data non-forgetting fine-tuning ablation
python step3_finetune_ablation.py --dft-dir dft_pilot_gpaw --xc R2SCAN --device cuda --epochs 40
```

*(Note: Generating raw GPAW DFT points from scratch via `run_gpaw_pilot.py --pbe-warmstart` requires Linux/WSL/Colab with `gpaw` + PAW setups installed; all `5,000+` converged JSONs are already committed in [`dft_pilot_gpaw/`](dft_pilot_gpaw/).)*

---

## Repository Structure
- `reproduce_fcc_al.py`, `probe_mh0_vs_mh1.py`, `step3_mechanism_deep.py`, `screen_acwf_unaries.py`: Step 1 reproduction, layer-hook decomposition, and full ACWF unary screening.
- `run_gpaw_pilot.py`: Resumable MPI/serial GPAW (`PW`, `PBE` + `r²SCAN` with `--pbe-warmstart`) DFT generator + ACWF `V₀`/`B₀` validation (`b0 = dv2 * v0`).
- `step2_eval_mlip.py`: Batched GPU/CPU 8-model MACE evaluator (`--incremental` supported) for `ml-peg#1119` metrics.
- `step3_finetune_ablation.py`: Parameter-scope (`readout_1_only`, `readouts_all`, `last_block_plus_readouts`, `full_model`), sample-size scaling (`N = 4..50`), and dual-head non-forgetting ablation suite.
- `export_mlpeg_reference.py`, `auto_sync.py`, `test_auto_sync.py`, `test_study_smoke.py`: Reference exporter, gated `ml-peg` sync, progress summary (`PROGRESS.md`), and verification tests.
- `colab_ml_peg_1119_and_finetune.ipynb`: Reproducible Google Colab Pro notebook template for GPU ablations and GPAW DFT runs.
