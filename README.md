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

### 4. License-Free VASP Cross-Check: ACWF PBE (`224/224`) + Open MatPES r²SCAN (`6` Solids)
Without requiring a proprietary VASP license, we verified both our `PBE` and `r²SCAN` GPAW protocols directly against **openly published VASP reference data**:
1. **ACWF-VASP PBE EOS (`224/224` solids vs `results-unaries-verification-PBE-v1-vasp.json`):**
   - **`|ΔV₀ (GPAW vs VASP)|` across `204` non-`3d` solids:** median **`0.398%`**, mean **`0.542%`**, max **`3.500%`** (`|ΔB₀|`: median `1.34%`, mean `2.32%`). Only `5/204` exceed `2%` (`Ba-Diamond +3.342%`, `Hg-BCC -2.917%`, `Hg-Diamond -3.500%`, `Hg-FCC -2.353%`, `Tl-Diamond -2.021%`).
2. **Direct VASP r²SCAN Stress & Force Spot-Check on Open `MatPES-R2SCAN` (`6` solids, [`outputs/step4_ext/vasp_r2scan_vs_gpaw_summary.csv`](outputs/step4_ext/vasp_r2scan_vs_gpaw_summary.csv)):**
   - Evaluated GPAW `r²SCAN` (`ecut = 700 eV`) on **exact identical geometries** (`cell`, displaced `positions`) sampled from the CC-BY-4.0 **MatPES-r²SCAN** VASP dataset (`materialyze/matpes`, `r2scan/test.parquet`):

| Solid | `matpes_id` (`mp_id`) | `V` (`Å³`) | `P_VASP r²SCAN` (GPa) | `P_GPAW r²SCAN` (GPa) | `|ΔP|` (GPa) | Force RMSE (`eV/Å`) | `mh-0` (GPa) | `mh-1` (GPa) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`C`** | `matpes-20240214_66_12` (`mp-66`) | `10.593` | `+108.99` | `+108.20` | **`0.78`** | `0.0373` | **`-20.57`** *(collapse)* | `+122.93` |
| **`AlN`** | `matpes-20240214_1330_44` (`mp-1330`) | `18.614` | `+24.14` | `+23.61` | **`0.53`** | `0.0128` | `+27.85` | `+25.47` |
| **`MgO`** | `matpes-20240214_1265_2` (`mp-1265`) | `19.912` | `+12.62` | `+12.27` | **`0.36`** | `0.0172` | `+15.77` | `+12.32` |
| **`Si`** | `matpes-20240214_92_38` (`mp-92`) | `35.503` | `+7.42` | `+7.81` | **`0.39`** | `0.0792` | `+8.57` | `+8.88` |
| **`Cu`** | `matpes-20240214_1059259_30` (`mp-1059259`) | `22.822` | `+4.64` | `+5.45` | **`0.81`** | `0.0164` | `+12.23` | `+6.29` |
| **`SiC`** | `matpes-20240214_8062_95` (`mp-8062`) | `18.735` | `+5.05` | `+7.41` | `2.35` | `0.0577` | `+5.75` | `+7.92` |

   - **Across all `6` VASP `r²SCAN` geometries (`+4.6` to `+109.0 GPa`):** median `|ΔP (GPAW − VASP)|` is **`0.655 GPa`** (mean `0.869 GPa`) and median force RMSE is **`0.0272 eV/Å`**. Notably, on compressed diamond `C` (`+108.99 GPa` in VASP), `GPAW r²SCAN` reproduces `+108.20 GPa` (`0.78 GPa` diff), whereas `mh-0` collapses directly on its own training domain to `-20.57 GPa`. *(In [`ml-peg#1127`](https://github.com/ddmms/ml-peg/pull/1127), `Compression P MAE (r2SCAN)` still keeps `weight: 0` per ACWF conventions unless full VASP `r²SCAN` EOS curves are generated upstream.)*

---

### 5. Step 4: Compressed Binaries/Oxides EOS & High-Pressure Phonons (`step4_binaries_oxides_phonons.py`)
Extending validation beyond elemental crystals along two physical axes (while deliberately deferring unconstrained MD until these static & vibrational diagnostics are established):

#### A. Compressed Binaries & Oxides EOS (`8` compounds × `0.70–1.30 V_ref`, `144/144` GPAW `PBE` + `r²SCAN` points)
Evaluated across rock-salt/zincblende/wurtzite benchmarks (`MgO, CaO, NaCl, SiC, AlN, GaAs, TiC, ZnO`; [`outputs/step4_ext/binaries_oxides_summary.csv`](outputs/step4_ext/binaries_oxides_summary.csv), [`outputs/step4_ext/binaries_oxides_per_compound.csv`](outputs/step4_ext/binaries_oxides_per_compound.csv)):

| Model | XC | Compounds | Median Comp MAE (GPa) | Mean Comp MAE (GPa) | Turning Compounds | Median Tensile Err (GPa) |
|---|---|---:|---:|---:|---:|---:|
| `baseline_mh0` | r²SCAN | 8 | `6.160` | `5.726` | `0 / 8` | `1.386` |
| `mh-1` (`matpes_r2scan`) | r²SCAN | 8 | **`2.376`** | **`4.193`** | `0 / 8` | **`0.537`** |
| `full_N30_both_amb` (`s42`) | r²SCAN | 8 | `6.738` | `6.293` | `0 / 8` | `1.493` |
| `full_N50_dual_dft` (`3` seeds) | r²SCAN | 8 | `6.896 ± 0.393` | `6.211 ± 0.220` | `0 / 8` | `1.323 ± 0.227` |
| `baseline_mh0` | PBE | 8 | `2.436` | `3.141` | `0 / 8` | **`0.353`** |
| `mh-1` (`omat_pbe`) | PBE | 8 | **`0.573`** | **`2.130`** | `0 / 8` | `0.521` |
| `full_N50_dual_dft` (`3` seeds) | PBE | 8 | `3.656 ± 0.340` | `4.040 ± 0.081` | `0 / 8` | `0.609 ± 0.133` |

- **Key OOD finding:** Multi-component binaries/oxides do **not** exhibit unphysical negative-pressure collapse (`0/8` turning points across all models). However, fine-tuning `mh-0` **exclusively on unary solids** produces a mild OOD compression drift (`+0.5–1.2 GPa` mean MAE across seeds), confirming empirically that production EOS fine-tunes should retain binary/oxide compressed frames alongside unary solids.

#### B. High-Pressure Harmonic Phonons (`phonopy`, `2×2×2` supercells)
- **DFT Phonon Validation (`10` `GPAW PBE` displacements across `Al-FCC` `1.00/0.75 V₀`, `Cu-FCC` `1.00/0.75 V₀`, `MgO` `1.00/0.80 V₀`, `Si-Diamond` `1.00/0.80 V₀`; [`outputs/step4_ext/phonons_vs_dft.csv`](outputs/step4_ext/phonons_vs_dft.csv)):**
  - Across all `8` DFT conditions, `full_N50_dual_dft` (`3` seeds) reduces overall force RMSE (`0.0060 → 0.0040 ± 0.0003 eV/Å` r²SCAN; `0.0054 → 0.0037 ± 0.0004 eV/Å` PBE), frequency MAE (`0.4685 → 0.3878 ± 0.0275 THz`), and harmonic ZPE error (`2.272 → 1.947 ± 0.086 meV/atom`).
  - On compressed **`Al-FCC` at `0.75 V₀`** (where `mh-0` EOS collapses), `mh-0`'s over-stiff phonon curvature gives `ZPE err = 12.505 meV/atom` (`1.938 THz` MAE on r²SCAN; `10.133 meV/atom` on `omat_pbe`). Unary compression fine-tuning (`full_N50_dual_dft`, `3` seeds) cuts compressed `Al-FCC` phonon frequency error **`~2.9×`** (`0.665 ± 0.176 THz` r²SCAN; `0.569 ± 0.141 THz` PBE) and ZPE error **`~3.0×`** (`4.23 ± 1.18 meV/atom` r²SCAN; `3.59 ± 0.95 meV/atom` PBE).
  - Compressed `MgO` (`0.80 V₀`) remains sub-`0.36 THz` MAE (`~1.5–2.2 meV/atom` ZPE err vs DFT `99.23 meV/atom`).
- **`12`-Solid Dynamical Stability Screen ([`outputs/step4_ext/phonons_screen_12solids.csv`](outputs/step4_ext/phonons_screen_12solids.csv)):** Across `Al-FCC, Cu-FCC, Ag-FCC, Au-FCC, Si-Diamond, Ge-Diamond, W-BCC, Nb-BCC, Mo-BCC, MgO, SiC, NaCl`, all `11` model variants show **`0 / 12` imaginary instabilities at `1.00 V₀`** and flag soft TA modes exclusively in compressed **`Si-Diamond` (`-3.29` to `-4.38 THz`)** and **`Ge-Diamond` (`-1.63` to `-2.54 THz`)** at `0.75 V₀`, consistent with the known pressure-induced diamond → β-Sn transition (matching `GPAW_PBE_DFT` on `Si-Diamond` at `0.80 V₀`: `ω_min = -2.92 THz`, `17.85%` imaginary modes).

![Step 4 Binaries and Phonons Summary](outputs/step4_ext/step4_binaries_phonons_summary.png)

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

# Step 4: Evaluate compressed binaries/oxides EOS and high-pressure harmonic phonons (GPU)
python step4_binaries_oxides_phonons.py --dft-dir dft_pilot_gpaw --bin-dft-dir dft_binaries_gpaw --ph-dft-dir dft_phonons_gpaw --device cuda --epochs 40 --seeds 42 43 44
```

*(Note: Generating raw GPAW DFT points from scratch via `run_gpaw_pilot.py --pbe-warmstart`, `run_binary_dft.py`, or `run_phonon_dft.py` requires Linux/WSL/Colab with `gpaw` + PAW setups installed; all converged unary, binary/oxide, and phonon JSONs are committed in [`dft_pilot_gpaw/`](dft_pilot_gpaw/), [`dft_binaries_gpaw/`](dft_binaries_gpaw/), and [`dft_phonons_gpaw/`](dft_phonons_gpaw/).)*

---

## Repository Structure
- `reproduce_fcc_al.py`, `probe_mh0_vs_mh1.py`, `step3_mechanism_deep.py`, `screen_acwf_unaries.py`: Step 1 reproduction, layer-hook decomposition, and full ACWF unary screening.
- `run_gpaw_pilot.py`, `run_binary_dft.py`, `run_phonon_dft.py`, `run_matpes_vasp_gpaw.py`: Resumable MPI/serial GPAW (`PW`, `PBE` + `r²SCAN` with `--pbe-warmstart`) DFT generators for unary solids, binaries/oxides, `phonopy` `2×2×2` displacements, and license-free `MatPES` VASP `r²SCAN` cross-checks.
- `step2_eval_mlip.py`: Batched GPU/CPU 8-model MACE evaluator (`--incremental` supported) for `ml-peg#1119` metrics.
- `step3_finetune_ablation.py`, `step4_binaries_oxides_phonons.py`: Parameter-scope (`readout_1_only`..`full_model`), sample-size scaling, multi-seed disjoint ablation, binary/oxide EOS check, and high-pressure `phonopy` suite.
- `export_mlpeg_reference.py`, `auto_sync.py`, `test_auto_sync.py`, `test_study_smoke.py`: Reference exporter, gated `ml-peg` sync, progress summary (`PROGRESS.md`), and verification tests.
- `colab_ml_peg_1119_and_finetune.ipynb`: Reproducible Google Colab Pro notebook template for GPU ablations and GPAW DFT runs.
