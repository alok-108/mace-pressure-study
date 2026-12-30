# MACE High-Pressure & Tension EOS Study (`ddmms/ml-peg#1119` & `mace-foundations#87`)

Extreme-volume compression (`0.70–0.90 V_ref`) and tension (`1.00–1.30 V_ref`) equation-of-state study across all **`224 / 224` non-lanthanide GPAW-supported ACWF elemental solids** (`BCC`, `FCC`, `SC`, `Diamond`) using converged **GPAW** plane-wave DFT (`PBE` and `r²SCAN`, `ecut = 700 eV`, `nbands = -10`, `12×12×12` Γ-centered `k`-points, `FermiDirac(0.05)`, collinear `spinpol=True` for `Cr, Mn, Fe, Co, Ni`, verified within `< 2%` across all `204` non-magnetic solids against ACWF-GPAW PBE `V₀` with `0.143%` median difference).

- **Upstream Benchmark PR:** [`ddmms/ml-peg#1127`](https://github.com/ddmms/ml-peg/pull/1127) (for [`ddmms/ml-peg#1119`](https://github.com/ddmms/ml-peg/issues/1119))
- **Motivational Bug:** [`ACEsuit/mace-foundations#87`](https://github.com/ACEsuit/mace-foundations/issues/87) (`fcc Al` negative-pressure rollover in `mace-mh-0`)

*(Dataset scope: `224` clean non-lanthanide solids out of `384` ACWF unary XSF structures — excluding `48` noble/diatomic gases, `52` `Z > 88` actinide phases without GPAW PAW setups, and `60` lanthanide phases `La–Lu`. Complete paired `PBE` + `r²SCAN` coverage is `224 / 224` (`100%`), with `nbands=-10` fixing the alkaline-earth metallic band deficit and `spinpol=True` on all `20` `Cr–Ni` crystals; raw JSONs including lanthanide runs are preserved in `dft_pilot_gpaw/` and filtered via `--exclude-lanthanides`.)*

---

## Key Findings

### 1. Step 1: Exact Failure Mechanism in `mace-mh-0` vs `mace-mh-1`
Layer-by-layer decomposition on `fcc Al` (`0.70–1.30 V_ref`, `r_min = 2.511–3.087 Å`, see [`probe_mh0_vs_mh1.py`](probe_mh0_vs_mh1.py) and [`outputs/mh0_vs_mh1_mechanistic.json`](outputs/mh0_vs_mh1_mechanistic.json)):
- **`ZBLBasis` is exact `0.0000 eV`** throughout `0.70–1.30 V₀` because interatomic distances remain above the ZBL switching onset, so ZBL cannot rescue `0.70–0.90 V₀` collapse.
- **`mh-0` collapses across ALL tested heads** at `0.70 V₀` on `fcc Al`: `matpes_r2scan` (`-70.10 GPa`), `omat_pbe` (`-90.65 GPa`), `mp_pbe_refit_add` (`-51.97 GPa`), while `mh-1` stays monotonically repulsive (`+67.23`, `+67.95`, `+64.59 GPa`).
- **11-crystal deep decomposition** ([`step3_mechanism_deep.py`](step3_mechanism_deep.py), [`outputs/step3_mechanism/layer_decomposition_11crystals.csv`](outputs/step3_mechanism/layer_decomposition_11crystals.csv)): the same collapse/blowup pattern (`Al-FCC`, `Sm-SC`, `Pr-SC`, `Nd-BCC`, `S-FCC`) tracks closely across **both** `matpes_r2scan` and `omat_pbe` heads within `mh-0` (shared learnable `radial_embedding` + `128`-channel message-passing trunk). While `mh-1` stabilizes `Al-FCC` via stronger linear `readout_0` repulsion (`+0.893 eV/atom`), it still collapses on `Mn-FCC`/`Mn-BCC` (`dRO1 = -1.10`/`-1.29 eV/atom`) and explodes on compressed lanthanides (`Sm-SC`: `+331,587 GPa`, `dRO1 = +981.1 eV/atom`), matching the equilibrium-biased training data blind spots analyzed in Loew *et al.* ([arXiv:2508.17792](https://arxiv.org/abs/2508.17792)) and De Breuck *et al.* ([arXiv:2610.14891](https://arxiv.org/abs/2610.14891)).

![mh-0 vs mh-1 Layer Decomposition](outputs/step3_mechanism/mh0_vs_mh1_deep_mechanism.png)

### 2. Step 2: 8-Model MLIP Leaderboard (`224/224` r²SCAN & `224/224` PBE Clean Non-Lanthanide Crystals)
Evaluated using the exact `ml-peg#1127` self-`V₀` protocol (`0.70–1.30 V₀_MLIP` vs `Pchip`-normalized DFT `V / V₀_DFT`, [`step2_eval_mlip.py`](step2_eval_mlip.py), [`outputs/step2_mlip_latest/mlip_leaderboard.csv`](outputs/step2_mlip_latest/mlip_leaderboard.csv), `skipped_z = 0`):

| Model | XC | `N` | Median Comp P MAE (GPa) | Mean Comp P MAE (GPa) | Turning Points % (`count`) | Tensile MAE (GPa) |
|---|---:|---:|---:|---:|---:|---:|
| **`mace-matpes-r2scan-0`** | r²SCAN | 224 | **`3.027`** | `15.813` | **`3.57%` (8)** | `0.909` |
| `mh-0__matpes_r2scan` | r²SCAN | 224 | `4.487` | `218.215` | `6.70%` (15) | `1.232` |
| `mh-1__matpes_r2scan` | r²SCAN | 224 | `3.143` | **`10.613`** | `6.25%` (14) | **`0.580`** |
| **`mace-matpes-pbe-0`** | PBE | 224 | `3.683` | **`9.025`** | `4.91%` (11) | `0.727` |
| `mh-0__omat_pbe` | PBE | 224 | `3.211` | `226.383` | `5.36%` (12) | `0.693` |
| `mh-1__omat_pbe` | PBE | 224 | `3.345` | `15.344` | `7.59%` (17) | `0.425` |
| **`medium-omat-0`** | PBE | 224 | **`2.481`** | `31.575` | **`2.68%` (6)** | **`0.370`** |
| `medium-mpa-0` | PBE | 224 | `3.333` | `9.866` | `10.27%` (23) | `0.597` |

Excluding the 60 lanthanide solids and fixing `nbands=-10` + spin-polarized `Cr–Ni` eliminates extreme artifacts cleanly (`mh-1` mean r²SCAN Comp MAE drops `405,736 → 10.61 GPa`, `Ba-SC` MAE drops to `0.17–0.73 GPa`, and `mh-0` collapses remain clear on compressed `S-FCC`, `Mn-FCC`/`Mn-BCC`, and `Al-FCC`).

### 3. Step 3: Multi-Seed Disjoint Fine-Tuning Ablation (`step3_finetune_ablation.py`, seeds `42, 43, 44`)
40-epoch fine-tuning ablation on NVIDIA L4 GPU across the **`224 / 224`** non-lanthanide r²SCAN + PBE solids with **strictly disjoint train/test elements** (`TRAIN_ELEMENTS` excluded completely from `DEFAULT_UNSEEN_ELEM_TEST`, reporting `mean ± std` across 3 seeds as well as medians and per-crystal unseen win/loss counts in [`outputs/step3_ablation/ablation_seed_agg.csv`](outputs/step3_ablation/ablation_seed_agg.csv)):

| Run | All Mean (GPa) | All Median (GPa) | Unseen Mean (GPa) | Unseen Median (GPa) | Unseen Improved / Worsened | Sign Flips | `matpes` Amb Drift (GPa) | `omat` Amb Drift (GPa) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_mh0` | `66.913` | `4.425` | `79.462` | `4.122` | `0 / 0` | `37.0` | `0.000` | `0.000` |
| `readout1_N4_replay` | `66.979 ± 0.626` | `5.130 ± 0.132` | `79.947 ± 0.700` | `5.079 ± 0.158` | `67.3 ± 5.9 / 108.7 ± 9.2` | `24.3 ± 2.1` | `2.345 ± 0.099` | **`0.000 ± 0.000`** |
| `readouts_N12_replay` | `65.882 ± 0.073` | `4.591 ± 0.055` | `78.764 ± 0.073` | `4.794 ± 0.056` | `86.0 ± 3.6 / 87.0 ± 4.6` | `24.7 ± 0.6` | `2.098 ± 0.114` | **`0.000 ± 0.000`** |
| `lastblk_N12_replay` | `54.836 ± 0.853` | `3.732 ± 0.040` | `65.452 ± 1.035` | `4.092 ± 0.100` | `91.0 ± 4.0 / 66.7 ± 3.1` | `14.0 ± 0.0` | `2.366 ± 0.036` | `2.387 ± 0.050` |
| `full_N6_replay` | `50.300 ± 9.851` | `3.854 ± 0.053` | `59.850 ± 11.916` | `3.929 ± 0.076` | `97.7 ± 3.1 / 63.3 ± 4.2` | `24.7 ± 4.9` | `1.287 ± 0.056` | `1.213 ± 0.066` |
| `full_N12_replay` | `49.499 ± 11.617` | `3.784 ± 0.187` | `58.867 ± 13.986` | `3.859 ± 0.300` | `93.0 ± 13.5 / 65.0 ± 9.8` | `24.7 ± 8.5` | `1.312 ± 0.176` | `1.265 ± 0.156` |
| `full_N20_both_amb` | `42.634 ± 18.399` | `3.527 ± 0.401` | `50.606 ± 22.207` | `3.620 ± 0.471` | `95.3 ± 14.2 / 63.3 ± 13.6` | `21.3 ± 10.5` | `1.406 ± 0.233` | `1.342 ± 0.197` |
| `full_N30_both_amb` | `20.021 ± 4.728` | **`3.088 ± 0.086`** | `23.255 ± 5.745` | **`3.272 ± 0.051`** | **`103.0 ± 2.0 / 63.0 ± 2.6`** | **`12.0 ± 0.0`** | `1.733 ± 0.077` | `1.628 ± 0.069` |
| `full_N30_dual_dft` | `49.777 ± 8.802` | `3.825 ± 0.268` | `59.256 ± 10.628` | `4.074 ± 0.257` | `89.7 ± 10.3 / 70.0 ± 5.6` | `26.0 ± 5.6` | `1.368 ± 0.079` | `1.299 ± 0.031` |
| **`full_N50_dual_dft`** (`~2%` data) | **`16.243 ± 2.338`** | `3.120 ± 0.042` | **`18.697 ± 2.839`** | `3.307 ± 0.058` | `98.7 ± 1.2 / 69.3 ± 1.2` | **`12.0 ± 0.0`** | `1.873 ± 0.034` | `1.733 ± 0.027` |

**Key multi-seed findings on strictly disjoint elements:**
1. **Why medians & multi-seed averages matter:** Small compressed sample budgets (`N = 6..20`) exhibit high seed-to-seed variance (`unseen mean std = 11.9–22.2 GPa`) depending on which compressed archetypes are sampled. Scaling to `N = 30–50` frames (`~1–2%` of the pool) with ambient replay stabilizes every seed (`std = 2.84 GPa`), cuts global compression MAE **`4.1×`** (`66.91 → 16.24 GPa`) and disjoint unseen-element MAE **`4.25×`** (`79.46 → 18.70 GPa`), lowers the disjoint unseen-element median (`4.122 → 3.307 GPa`), cuts sign flips from `37` to `12` (`0` variance across seeds), and improves roughly **`1.4–1.6×`** more unseen crystals than it worsens (`98.7 vs 69.3` for `full_N50_dual_dft`, `103.0 vs 63.0` for `full_N30_both_amb`) while holding ambient drift to `~1.7–1.9 GPa`.
2. **Next follow-ups:** Extending this test suite from elemental solids to compressed binaries/oxides, VASP spot checks where licensed, and phonon stability under compression.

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

# Step 2: Evaluate all 8 foundation models across the 224 clean non-lanthanide DFT crystals
python step2_eval_mlip.py --dft-dir dft_pilot_gpaw --self-v0 --exclude-lanthanides --device auto

# Step 3: Run the GPU multi-seed disjoint fine-tuning ablation
python step3_finetune_ablation.py --dft-dir dft_pilot_gpaw --xc R2SCAN --device cuda --epochs 40 --seeds 42 43 44 --exclude-lanthanides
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
