"""Integrity and math unit tests for the 224-crystal DFT dataset and Steps 2-3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from export_mlpeg_reference import build_reference
from auto_sync import LANTHANIDES
from step2_eval_mlip import summarize_model_rows
from step3_finetune_ablation import DEFAULT_UNSEEN_ELEM_TEST, TRAIN_ELEMENTS, fit_bm_v0_b0_b1

ROOT = Path(__file__).parent


def test_published_224_crystal_reference_integrity() -> None:
    """Verify the exported reference covers all 224 non-lanthanide PBE + r2SCAN crystals cleanly."""
    ref_path = ROOT / "outputs" / "extreme_eos_reference.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    assert len(ref["PBE"]) == 224
    assert len(ref["R2SCAN"]) == 224
    assert set(ref["PBE"]) == set(ref["R2SCAN"])
    assert all(k.split("-", 1)[0] not in LANTHANIDES for k in ref["PBE"])

    for xc in ("PBE", "R2SCAN"):
        for sname, entry in ref[xc].items():
            vfs = np.asarray(entry["v_fracs"], dtype=float)
            ps = np.asarray(entry["pressures_gpa"], dtype=float)
            assert len(vfs) >= 9, f"{xc} {sname} has fewer than 9 volume points"
            assert float(vfs.min()) <= 0.75 and float(vfs.max()) >= 1.25
            assert np.all(np.isfinite(ps)), f"{xc} {sname} has non-finite pressures"


def test_published_step2_and_step3_outputs_complete() -> None:
    """Verify Step 2 8-model leaderboard and Step 3 multi-seed ablation CSVs match 224 crystals."""
    assert set(TRAIN_ELEMENTS).isdisjoint(set(DEFAULT_UNSEEN_ELEM_TEST))
    lb = pd.read_csv(ROOT / "outputs" / "step2_mlip_latest" / "mlip_leaderboard.csv")
    assert len(lb) == 8
    assert (lb["n_crystals"] == 224).all()
    assert (lb["skipped_z"] == 0).all()

    ab = pd.read_csv(ROOT / "outputs" / "step3_ablation" / "ablation_summary.csv")
    assert len(ab) == 28
    assert {-1, 42, 43, 44}.issubset(set(ab["seed"]))
    assert {"baseline_mh0", "full_N20_both_amb", "full_N50_dual_dft"}.issubset(set(ab["run"]))

    agg = pd.read_csv(ROOT / "outputs" / "step3_ablation" / "ablation_seed_agg.csv")
    assert len(agg) == 10
    assert {
        "comp_p_median_gpa_mean",
        "unseen_all_median_gpa_mean",
        "unseen_improved_mean",
        "unseen_worsened_mean",
    }.issubset(set(agg.columns))
    row_50 = agg.loc[agg["run"] == "full_N50_dual_dft"].iloc[0]
    assert float(row_50["comp_p_mae_gpa_mean"]) < 20.0
    assert float(row_50["comp_p_median_gpa_mean"]) < 3.3


def test_birch_murnaghan_and_summary_helpers(tmp_path: Path) -> None:
    """Verify BM EOS b0=dv2*v0 identity and Step 2 aggregation math."""
    v0_true, b0_ev_a3 = 16.5, 0.50
    vols = np.linspace(0.94, 1.06, 7) * v0_true
    # Harmonic/BM quadratic approximation around V0: E(V) = 0.5 * B0 * (V - V0)^2 / V0
    energies = 0.5 * b0_ev_a3 * ((vols - v0_true) ** 2) / v0_true
    fit = fit_bm_v0_b0_b1(vols, energies)
    assert fit is not None
    assert abs(fit["V0"] - v0_true) < 0.05
    assert abs(fit["B0_GPa"] - b0_ev_a3 * 160.217662) < 3.0

    rows = [
        {"comp_p_mae_gpa": 4.0, "tensile_limit_err_gpa": 1.0, "turning_flips": 0},
        {"comp_p_mae_gpa": 8.0, "tensile_limit_err_gpa": 2.0, "turning_flips": 2},
    ]
    summ = summarize_model_rows("demo", "PBE", rows)
    assert summ["n_crystals"] == 2
    assert summ["comp_p_mae_median_gpa"] == 6.0
    assert summ["turning_points_pct"] == 50.0

    sample = ROOT / "dft_pilot_gpaw"
    one = tmp_path / "dft_sub"
    one.mkdir()
    for p in list(sample.glob("Al-FCC__*.json"))[:4]:
        (one / p.name).write_bytes(p.read_bytes())
    out = build_reference(one, tmp_path / "ref.json")
    assert "Al-FCC" in out["PBE"] or "Al-FCC" in out["R2SCAN"]


def test_published_step4_binaries_and_phonons() -> None:
    """Verify Step 4 binary/oxide EOS DFT, phonon DFT, and summary outputs."""
    bin_jsons = sorted((ROOT / "dft_binaries_gpaw").glob("*.json"))
    assert len(bin_jsons) == 144
    for jf in bin_jsons:
        rec = json.loads(jf.read_text(encoding="utf-8"))
        assert rec.get("converged", True)
        assert rec.get("pressure_GPa") is not None and np.isfinite(rec["pressure_GPa"])

    ph_jsons = sorted((ROOT / "dft_phonons_gpaw").glob("*.json"))
    assert len(ph_jsons) == 10
    for jf in ph_jsons:
        rec = json.loads(jf.read_text(encoding="utf-8"))
        forces = np.asarray(rec["forces_eV_A"], dtype=float)
        assert forces.ndim == 2 and forces.shape[1] == 3 and np.all(np.isfinite(forces))

    bs = pd.read_csv(ROOT / "outputs" / "step4_ext" / "binaries_oxides_summary.csv")
    assert len(bs) == 11
    assert (bs["n_compounds"] == 8).all()
    assert (bs["turning_compounds"] == 0).all()

    ph_dft = pd.read_csv(ROOT / "outputs" / "step4_ext" / "phonons_vs_dft.csv")
    assert len(ph_dft) == 96
    al75 = ph_dft[(ph_dft["system"] == "Al-FCC") & (ph_dft["v_ratio"] == 0.75)]
    base_zpe = float(al75.loc[al75["model"] == "baseline_mh0__r2scan", "zpe_err_mev_atom"].iloc[0])
    n50_zpe = float(al75.loc[al75["model"].str.startswith("full_N50_dual_dft_") & al75["model"].str.endswith("__r2scan"), "zpe_err_mev_atom"].mean())
    assert n50_zpe < 0.5 * base_zpe

    screen = pd.read_csv(ROOT / "outputs" / "step4_ext" / "phonons_screen_12solids.csv")
    assert len(screen) == 264
    assert not screen.loc[screen["v_ratio"] == 1.00, "unstable"].any()

    vasp_r2 = pd.read_csv(ROOT / "outputs" / "step4_ext" / "vasp_r2scan_vs_gpaw_summary.csv")
    assert len(vasp_r2) == 6
    assert float(vasp_r2["abs_dp_gpaw_vasp_gpa"].median()) < 1.0
