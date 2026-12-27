# MACE High-Pressure / Tension EOS Study (`ddmms/ml-peg#1119` + `mh-0` vs `mh-1`)

Workspace directory: `C:\Users\valok\.gemini\antigravity\scratch\mace-pressure-study`

## Files
- `run_gpaw_pilot.py`: Local WSL / CPU GPAW (`PW` mode, `PBE` + `MGGA_X_R2SCAN+MGGA_C_R2SCAN`) pilot runner with `acwf_utils`-consistent Birch-Murnaghan (`b0 = dv2 * v0`) ACWF cross-validation (`0.94–1.06 V0`) and full `0.70–1.30` EOS scans saved incrementally to `dft_pilot_gpaw/`.
- `step3_finetune_ablation.py`: Step 3 minimal-data & parameter-scope fine-tuning ablation pipeline (`readout_1_only`, `readouts_all`, `last_block_plus_readouts`, `full_model`, with/without replay, ambient ACWF `V0`/`B0` retention & cross-head `omat_pbe` drift checks).
- `colab_ml_peg_1119_and_finetune.ipynb`: Ready-to-upload **Google Colab Pro** notebook (Google Drive checkpointing, quoted `"ase>=3.28.0"`, DFT convergence checks, resumable GPAW suite, GPU ablation runner).
- `ml_peg_1119_draft/`: Drop-in `ddmms/ml-peg#1119` PR scaffold (`calc_equation_of_state_extreme.py`, `analyse_equation_of_state_extreme.py`, `metrics.yml`, `test_eos_extreme.py`).
