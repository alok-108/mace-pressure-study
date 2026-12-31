"""Step 4: Compressed binaries/oxides EOS and high-pressure harmonic phonons (phonopy)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path

from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read
from ase.units import GPa
from mace.calculators import mace_mp
from mace.data import AtomicData, KeySpecification, config_from_atoms
from mace.tools import torch_geometric
import numpy as np
import pandas as pd
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import torch

from auto_sync import LANTHANIDES
import step3_finetune_ablation as s3

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs" / "step4_ext"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN_XSF_DIR = ROOT / "binary_oxide_structures"
PH_DISP_DIR = ROOT / "phonon_displacements"


def _find_v0_ratio(vf: np.ndarray, pr: np.ndarray) -> float:
    order = np.argsort(vf)
    xs, ys = np.asarray(vf, float)[order], np.asarray(pr, float)[order]
    valid = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[valid], ys[valid]
    if xs.size < 2:
        return 1.0
    crossings = np.where((ys[:-1] >= 0.0) & (ys[1:] <= 0.0))[0]
    if crossings.size == 0:
        return 1.0
    i = int(crossings[0])
    lo, hi = float(xs[i]), float(xs[i + 1])
    if xs.size >= 4:
        try:
            pchip = PchipInterpolator(xs, ys)
            return float(brentq(lambda x: float(pchip(x)), lo, hi))
        except ValueError:
            pass
    denom = float(ys[i + 1] - ys[i])
    return lo if denom == 0.0 else float(lo + (-float(ys[i])) * (hi - lo) / denom)


def _eval_smooth(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray) -> np.ndarray:
    order = np.argsort(xs)
    xs, ys = np.asarray(xs, float)[order], np.asarray(ys, float)[order]
    if xs.size >= 4:
        return np.asarray(PchipInterpolator(xs, ys, extrapolate=False)(xq), dtype=float)
    return np.interp(xq, xs, ys)


def _batched_eval(
    model: torch.nn.Module,
    z_table,
    cutoff: float,
    heads: list[str],
    active_head: str,
    frames: list[Atoms],
    device: str,
    compute_force: bool = False,
    batch_size: int = 64,
) -> tuple[np.ndarray, list[np.ndarray]]:
    key_spec = KeySpecification(info_keys={}, arrays_keys={})
    data_list = [
        AtomicData.from_config(
            config_from_atoms(at, key_specification=key_spec, head_name=active_head),
            z_table=z_table,
            cutoff=cutoff,
            heads=heads,
        )
        for at in frames
    ]
    loader = torch_geometric.dataloader.DataLoader(data_list, batch_size=batch_size, shuffle=False)
    pressures: list[float] = []
    forces_out: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        bdict = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in batch.to_dict().items()}
        out = model(bdict, compute_force=compute_force, compute_stress=True, training=False)
        s = out["stress"].detach().cpu().numpy()
        pressures.extend((-np.trace(s, axis1=1, axis2=2) / 3.0 / GPa).tolist())
        if compute_force:
            f_all = out["forces"].detach().cpu().numpy()
            ptr = batch.ptr.detach().cpu().numpy()
            for idx in range(len(ptr) - 1):
                forces_out.append(f_all[int(ptr[idx]) : int(ptr[idx + 1])])
    return np.asarray(pressures, dtype=float), forces_out


def load_binary_dft(dft_dir: Path, xc: str) -> dict[str, list[dict]]:
    by_comp: dict[str, list[dict]] = defaultdict(list)
    if not dft_dir.exists():
        return {}
    for jf in sorted(dft_dir.glob(f"*__{xc}__v*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        if rec.get("converged", True) and rec.get("pressure_GPa") is not None:
            by_comp[str(rec["structure"])].append(rec)
    complete: dict[str, list[dict]] = {}
    for sname, recs in sorted(by_comp.items()):
        vfs = [float(r["v_frac"]) for r in recs]
        if len(recs) >= 9 and min(vfs) <= 0.75 and max(vfs) >= 1.25:
            complete[sname] = sorted(recs, key=lambda r: float(r["v_frac"]))
    return complete


def evaluate_binaries_and_oxides(
    models: list[tuple[str, torch.nn.Module, object, float, list[str], str]],
    dft_dir: Path,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pbe_ref = load_binary_dft(dft_dir, "PBE")
    r2_ref = load_binary_dft(dft_dir, "R2SCAN")
    pc_rows: list[dict] = []
    summ_rows: list[dict] = []

    for label, model, z_table, cutoff, heads, xc_mode in models:
        ref = pbe_ref if xc_mode == "PBE" else r2_ref
        active_head = "omat_pbe" if (xc_mode == "PBE" and "omat_pbe" in heads) else (
            "matpes_r2scan" if (xc_mode == "R2SCAN" and "matpes_r2scan" in heads) else heads[0]
        )
        if not ref:
            continue
        names = sorted(ref)
        s_grid = np.linspace(0.85, 1.15, 13)
        eq_frames, eq_meta = [], []
        bases = {}
        for sname in names:
            base = ase_read(BIN_XSF_DIR / f"{sname}.xsf")
            bases[sname] = base
            for s in s_grid:
                at = base.copy()
                at.set_cell(base.cell * float(s), scale_atoms=True)
                eq_frames.append(at)
                eq_meta.append((sname, float(s)))
        eq_p, _ = _batched_eval(model, z_table, cutoff, heads, active_head, eq_frames, device)
        by_s: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (sname, s), pv in zip(eq_meta, eq_p):
            by_s[sname].append((s, float(pv)))

        s0_map = {
            sn: _find_v0_ratio(np.array([x[0] for x in sorted(by_s[sn])]), np.array([x[1] for x in sorted(by_s[sn])]))
            for sn in names
        }
        v_scales = (0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30)
        eval_frames, eval_meta = [], []
        for sname in names:
            base = bases[sname]
            s0 = s0_map[sname]
            for vf in v_scales:
                at = base.copy()
                at.set_cell(base.cell * (s0 * (vf ** (1.0 / 3.0))), scale_atoms=True)
                eval_frames.append(at)
                eval_meta.append((sname, float(vf)))
        ml_p_flat, _ = _batched_eval(model, z_table, cutoff, heads, active_head, eval_frames, device)
        per_s: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (sname, vf), pv in zip(eval_meta, ml_p_flat):
            per_s[sname].append((vf, float(pv)))

        model_rows = []
        for sname in names:
            pts = sorted(per_s[sname])
            vfs = np.array([p[0] for p in pts])
            mlp = np.array([p[1] for p in pts])
            rv_raw = np.array([float(r["v_frac"]) for r in ref[sname]])
            rp = np.array([float(r["pressure_GPa"]) for r in ref[sname]])
            v0_dft = _find_v0_ratio(rv_raw, rp)
            rv = rv_raw / v0_dft

            cmask = (rv >= vfs[0]) & (rv <= min(0.90, vfs[-1]))
            comp_mae = float(np.mean(np.abs(_eval_smooth(vfs, mlp, rv[cmask]) - rp[cmask]))) if cmask.any() else np.nan
            t_lo, t_hi = max(1.00, vfs[0], rv[0]), min(vfs[-1], rv[-1])
            tg = np.linspace(t_lo, t_hi, 31)
            tens_err = float(abs(np.min(_eval_smooth(vfs, mlp, tg)) - np.min(_eval_smooth(rv, rp, tg))))
            flips = int(np.sum(np.diff(mlp[vfs <= 1.00]) > 0))
            row = {
                "model": label,
                "xc": xc_mode,
                "compound": sname,
                "comp_p_mae_gpa": round(comp_mae, 4),
                "tensile_limit_err_gpa": round(tens_err, 4),
                "p_070_dft_gpa": round(float(_eval_smooth(rv, rp, np.array([0.70]))[0]), 2),
                "p_070_ml_gpa": round(float(mlp[0]), 2),
                "turning_flips": flips,
            }
            pc_rows.append(row)
            model_rows.append(row)

        maes = [r["comp_p_mae_gpa"] for r in model_rows if np.isfinite(r["comp_p_mae_gpa"])]
        tens = [r["tensile_limit_err_gpa"] for r in model_rows if np.isfinite(r["tensile_limit_err_gpa"])]
        summ_rows.append({
            "model": label,
            "xc": xc_mode,
            "n_compounds": len(model_rows),
            "comp_p_mae_median_gpa": round(float(np.median(maes)), 3),
            "comp_p_mae_mean_gpa": round(float(np.mean(maes)), 3),
            "turning_compounds": sum(1 for r in model_rows if r["turning_flips"] > 0),
            "tensile_err_median_gpa": round(float(np.median(tens)), 3),
        })

    return pd.DataFrame(summ_rows), pd.DataFrame(pc_rows)


def _phonopy_metrics(ph: Phonopy, forces_list: list[np.ndarray], mesh: tuple[int, int, int] = (16, 16, 16)) -> dict:
    ph_copy = copy.deepcopy(ph)
    ph_copy.forces = [np.asarray(f, dtype=float) for f in forces_list]
    ph_copy.produce_force_constants()
    ph_copy.symmetrize_force_constants()
    ph_copy.run_mesh(list(mesh))
    mesh_dict = ph_copy.get_mesh_dict()
    freqs = np.asarray(mesh_dict["frequencies"], dtype=float)
    weights = np.asarray(mesh_dict["weights"], dtype=float)
    ph_copy.run_thermal_properties(t_min=300.0, t_max=300.0, t_step=10.0)
    tp = ph_copy.get_thermal_properties_dict()
    nat = len(ph_copy.primitive)
    # Free energy in kJ/mol per unit cell -> meV/atom: 1 kJ/mol = 10.36427 meV/unit
    fvib_mev_atom = float(tp["free_energy"][0]) * 10.36427 / nat
    zpe_mev_atom = float(tp["zero_point_energy"][0]) * 10.36427 / nat
    # Neglect tiny translational acoustic modes around Gamma (< -0.05 THz denotes true instability)
    imag_weight_pct = 100.0 * float(np.sum((freqs < -0.10) * weights[:, None])) / float(np.sum(weights) * freqs.shape[1])
    return {
        "freqs": freqs,
        "w_min_thz": round(float(np.min(freqs)), 4),
        "w_max_thz": round(float(np.max(freqs)), 4),
        "imag_pct": round(imag_weight_pct, 3),
        "zpe_mev_atom": round(zpe_mev_atom, 3),
        "fvib_300k_mev_atom": round(fvib_mev_atom, 3),
    }


def evaluate_phonons(
    models: list[tuple[str, torch.nn.Module, object, float, list[str], str]],
    ph_dft_dir: Path,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dft_rows = []
    if (PH_DISP_DIR / "manifest.json").exists() and ph_dft_dir.exists():
        manifest = json.loads((PH_DISP_DIR / "manifest.json").read_text(encoding="utf-8"))
        grouped: dict[tuple[str, float], list[dict]] = defaultdict(list)
        for item in manifest:
            jf = ph_dft_dir / f"{Path(item['xsf']).stem}__PBE.json"
            if jf.exists():
                rec = json.loads(jf.read_text(encoding="utf-8"))
                grouped[(str(item["system"]), float(item["v_ratio"]))].append(rec)

        for (sys_name, vr), recs in sorted(grouped.items()):
            recs = sorted(recs, key=lambda r: int(r["disp_idx"]))
            yaml_path = PH_DISP_DIR / f"{sys_name}__v{vr:.2f}__phonopy_params.yaml"
            if not yaml_path.exists():
                continue
            import phonopy as ph_mod
            ph = ph_mod.load(str(yaml_path), produce_fc=False)
            if len(recs) != len(ph.supercells_with_displacements):
                continue
            dft_forces = [np.asarray(r["forces_eV_A"], dtype=float) for r in recs]
            dft_m = _phonopy_metrics(ph, dft_forces)
            dft_rows.append({
                "model": "GPAW_PBE_DFT",
                "system": sys_name,
                "v_ratio": vr,
                "w_min_thz": dft_m["w_min_thz"],
                "w_max_thz": dft_m["w_max_thz"],
                "imag_pct": dft_m["imag_pct"],
                "zpe_mev_atom": dft_m["zpe_mev_atom"],
                "fvib_300k_mev_atom": dft_m["fvib_300k_mev_atom"],
                "force_rmse_ev_a": 0.0,
                "freq_mae_thz": 0.0,
                "zpe_err_mev_atom": 0.0,
            })

            disp_atoms = [ase_read(PH_DISP_DIR / r["xsf"]) for r in recs]
            for label, model, z_table, cutoff, heads, xc_mode in models:
                if xc_mode != "PBE" and "full_N" not in label and label != "baseline_mh0":
                    pass
                active_head = "omat_pbe" if "omat_pbe" in heads else heads[0]
                if "r2scan" in label.lower() and "matpes_r2scan" in heads:
                    active_head = "matpes_r2scan"
                elif xc_mode == "R2SCAN" and "matpes_r2scan" in heads:
                    active_head = "matpes_r2scan"
                _, f_preds = _batched_eval(model, z_table, cutoff, heads, active_head, disp_atoms, device, compute_force=True)
                f_preds = [fp - np.mean(fp, axis=0, keepdims=True) for fp in f_preds]
                ml_m = _phonopy_metrics(ph, f_preds)
                f_rmse = float(np.sqrt(np.mean([np.mean((fp - fd) ** 2) for fp, fd in zip(f_preds, dft_forces)])))
                freq_mae = float(np.mean(np.abs(ml_m["freqs"] - dft_m["freqs"])))
                dft_rows.append({
                    "model": label,
                    "system": sys_name,
                    "v_ratio": vr,
                    "w_min_thz": ml_m["w_min_thz"],
                    "w_max_thz": ml_m["w_max_thz"],
                    "imag_pct": ml_m["imag_pct"],
                    "zpe_mev_atom": ml_m["zpe_mev_atom"],
                    "fvib_300k_mev_atom": ml_m["fvib_300k_mev_atom"],
                    "force_rmse_ev_a": round(f_rmse, 4),
                    "freq_mae_thz": round(freq_mae, 4),
                    "zpe_err_mev_atom": round(abs(ml_m["zpe_mev_atom"] - dft_m["zpe_mev_atom"]), 3),
                })

    # Broad 12-solid MLIP dynamical stability screen at V=1.00 V0 and V=0.75 V0
    screen_specs = [
        ("Al-FCC", ROOT / "acwf_unaries" / "Al-FCC.xsf"),
        ("Cu-FCC", ROOT / "acwf_unaries" / "Cu-FCC.xsf"),
        ("Ag-FCC", ROOT / "acwf_unaries" / "Ag-FCC.xsf"),
        ("Au-FCC", ROOT / "acwf_unaries" / "Au-FCC.xsf"),
        ("Si-Diamond", ROOT / "acwf_unaries" / "Si-Diamond.xsf"),
        ("Ge-Diamond", ROOT / "acwf_unaries" / "Ge-Diamond.xsf"),
        ("W-BCC", ROOT / "acwf_unaries" / "W-BCC.xsf"),
        ("Nb-BCC", ROOT / "acwf_unaries" / "Nb-BCC.xsf"),
        ("Mo-BCC", ROOT / "acwf_unaries" / "Mo-BCC.xsf"),
        ("MgO", BIN_XSF_DIR / "MgO.xsf"),
        ("SiC", BIN_XSF_DIR / "SiC.xsf"),
        ("NaCl", BIN_XSF_DIR / "NaCl.xsf"),
    ]
    screen_rows = []
    for label, model, z_table, cutoff, heads, xc_mode in models:
        active_head = (
            "omat_pbe"
            if (xc_mode == "PBE" and "omat_pbe" in heads)
            else ("matpes_r2scan" if (xc_mode == "R2SCAN" and "matpes_r2scan" in heads) else heads[0])
        )
        for sname, xsf_path in screen_specs:
            base = ase_read(xsf_path)
            s_grid = np.linspace(0.88, 1.12, 9)
            eq_frames = []
            for s in s_grid:
                at = base.copy()
                at.set_cell(base.cell * float(s), scale_atoms=True)
                eq_frames.append(at)
            eq_p, _ = _batched_eval(model, z_table, cutoff, heads, active_head, eq_frames, device)
            s0 = _find_v0_ratio(s_grid, eq_p)
            for vr in (1.00, 0.75):
                at = base.copy()
                at.set_cell(base.cell * (s0 * (vr ** (1.0 / 3.0))), scale_atoms=True)
                ph_at = PhonopyAtoms(symbols=at.get_chemical_symbols(), cell=at.cell.array, scaled_positions=at.get_scaled_positions())
                ph = Phonopy(ph_at, supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])
                ph.generate_displacements(distance=0.02)
                sc_atoms = [Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True) for sc in ph.supercells_with_displacements]
                _, f_preds = _batched_eval(model, z_table, cutoff, heads, active_head, sc_atoms, device, compute_force=True)
                f_preds = [fp - np.mean(fp, axis=0, keepdims=True) for fp in f_preds]
                pm = _phonopy_metrics(ph, f_preds, mesh=(12, 12, 12))
                screen_rows.append({
                    "model": label,
                    "system": sname,
                    "v_ratio": vr,
                    "w_min_thz": pm["w_min_thz"],
                    "w_max_thz": pm["w_max_thz"],
                    "imag_pct": pm["imag_pct"],
                    "unstable": bool(pm["w_min_thz"] < -0.15),
                })
    return pd.DataFrame(dft_rows), pd.DataFrame(screen_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dft-dir", type=Path, default=ROOT / "dft_pilot_gpaw")
    parser.add_argument("--bin-dft-dir", type=Path, default=ROOT / "dft_binaries_gpaw")
    parser.add_argument("--ph-dft-dir", type=Path, default=ROOT / "dft_phonons_gpaw")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Step 4 using device={device}")

    calc_mh0 = mace_mp(model="mh-0", head="matpes_r2scan", device=device, default_dtype="float64")
    base_model = calc_mh0.models[0].to(device=device, dtype=torch.float64)
    z_table = calc_mh0.z_table
    cutoff = float(calc_mh0.r_max)
    heads = list(getattr(base_model, "heads", ["matpes_r2scan", "omat_pbe"]))

    supported_z = {int(z) for z in z_table.zs}

    def load_aligned_dft(xc: str, head_name: str) -> list[Atoms]:
        frames = [
            f
            for f in s3.load_gpaw_dft_dataset(args.dft_dir, xc)
            if {int(z) for z in f.get_atomic_numbers()}.issubset(supported_z)
            and f.info["structure"].split("-")[0] not in LANTHANIDES
        ]
        if not frames:
            raise FileNotFoundError(f"No supported GPAW JSONs found in {args.dft_dir} for xc={xc}")
        with torch.no_grad():
            df_base = s3.eval_frames(base_model, z_table, cutoff, heads, frames, head_name, device=device)
        best_dist: dict[str, float] = {}
        shifts: dict[str, float] = {}
        for idx_f, at in enumerate(frames):
            sym = at.get_chemical_symbols()[0]
            dist = abs(float(at.info["v_frac"]) - 1.0)
            if sym not in best_dist or dist < best_dist[sym]:
                best_dist[sym] = dist
                shifts[sym] = float(at.info["REF_energy"]) / len(at) - float(df_base.iloc[idx_f]["pred_e_per_atom"])
        for f in frames:
            sym = f.get_chemical_symbols()[0]
            f.info["REF_energy"] = float(f.info["REF_energy"]) - len(f) * shifts[sym]
        return frames

    # Load clean 224-crystal training pool (strictly excluding lanthanides & unseen elements)
    r2_frames = load_aligned_dft("R2SCAN", "matpes_r2scan")
    pbe_frames = load_aligned_dft("PBE", "omat_pbe")
    print(
        f"Loaded Step 3 training universe: R2SCAN={len({f.info['structure'] for f in r2_frames})}, "
        f"PBE={len({f.info['structure'] for f in pbe_frames})}"
    )

    pool_r2 = [f for f in r2_frames if f.info["structure"].split("-")[0] in s3.TRAIN_ELEMENTS]
    pool_pbe = [f for f in pbe_frames if f.info["structure"].split("-")[0] in s3.TRAIN_ELEMENTS]
    replay_pool = [f for f in pool_r2 if 0.85 <= f.info["v_frac"] <= 1.15]

    # Ambient self-replay pseudo-labels on omat_pbe (matching Step 3)
    omat_ambient_replay: list[Atoms] = []
    if replay_pool:
        omat_data_all = s3.atoms_to_atomic_data(replay_pool, z_table, cutoff, heads, head_name="omat_pbe")
        oloader = torch_geometric.dataloader.DataLoader(omat_data_all, batch_size=32, shuffle=False)
        with torch.no_grad():
            for batch_o, at_chunk_idx in zip(oloader, range(0, len(replay_pool), 32)):
                b_o = batch_o.to(device)
                bdict_o = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in b_o.to_dict().items()}
                o_out = base_model(bdict_o, compute_force=True, compute_stress=True, training=False)
                es_o = o_out["energy"].detach().cpu().numpy()
                ss_o = o_out["stress"].detach().cpu().numpy()
                ptr = b_o["ptr"].detach().cpu().numpy()
                fs_o = o_out["forces"].detach().cpu().numpy()
                for j in range(len(es_o)):
                    src_at = replay_pool[at_chunk_idx + j].copy()
                    src_at.info["REF_energy"] = float(es_o[j])
                    s33 = ss_o[j]
                    src_at.info["REF_stress"] = np.array(
                        [s33[0, 0], s33[1, 1], s33[2, 2], s33[1, 2], s33[0, 2], s33[0, 1]], dtype=float
                    )
                    src_at.arrays["REF_forces"] = fs_o[ptr[j] : ptr[j + 1]].copy()
                    omat_ambient_replay.append(src_at)

    pbe_comp_map = {
        (f.info["structure"], round(float(f.info["v_frac"]), 2)): f
        for f in pool_pbe
        if float(f.info["v_frac"]) <= 0.90
    }

    models_for_eval = [
        ("baseline_mh0__r2scan", copy.deepcopy(base_model).eval(), z_table, cutoff, heads, "R2SCAN"),
        ("baseline_mh0__omat_pbe", copy.deepcopy(base_model).eval(), z_table, cutoff, heads, "PBE"),
    ]
    calc_mh1 = mace_mp(model="mh-1", head="matpes_r2scan", device=device, default_dtype="float64")
    m1 = calc_mh1.models[0].to(device=device, dtype=torch.float64).eval()
    models_for_eval.extend([
        ("mh-1__matpes_r2scan", m1, calc_mh1.z_table, float(calc_mh1.r_max), list(getattr(m1, "heads", ["matpes_r2scan", "omat_pbe"])), "R2SCAN"),
        ("mh-1__omat_pbe", m1, calc_mh1.z_table, float(calc_mh1.r_max), list(getattr(m1, "heads", ["matpes_r2scan", "omat_pbe"])), "PBE"),
    ])

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        r2_comp = [f for f in pool_r2 if float(f.info["v_frac"]) <= 0.90]

        def pick(lst, n):
            idx = rng.choice(len(lst), size=min(n, len(lst)), replace=False)
            return [lst[i] for i in idx]

        comp_50 = pick(r2_comp, 50)
        pbe_matched = [
            pbe_comp_map[(f.info["structure"], round(float(f.info["v_frac"]), 2))]
            for f in comp_50
            if (f.info["structure"], round(float(f.info["v_frac"]), 2)) in pbe_comp_map
        ]
        s3.run_finetune._omat_replay_frames = omat_ambient_replay + pbe_matched
        ft_50 = s3.run_finetune(
            base_model, z_table, cutoff, heads, comp_50, replay_pool, "full_model", "matpes_r2scan", args.epochs, 1e-4, device, seed
        ).eval()
        s3.run_finetune._omat_replay_frames = None
        models_for_eval.append((f"full_N50_dual_dft_s{seed}__r2scan", ft_50, z_table, cutoff, heads, "R2SCAN"))
        models_for_eval.append((f"full_N50_dual_dft_s{seed}__omat_pbe", ft_50, z_table, cutoff, heads, "PBE"))
        if seed == args.seeds[0]:
            comp_30 = pick(r2_comp, 30)
            s3.run_finetune._omat_replay_frames = list(omat_ambient_replay)
            ft_30 = s3.run_finetune(
                base_model, z_table, cutoff, heads, comp_30, replay_pool, "full_model", "matpes_r2scan", args.epochs, 1e-4, device, seed
            ).eval()
            s3.run_finetune._omat_replay_frames = None
            models_for_eval.append((f"full_N30_both_amb_s{seed}__r2scan", ft_30, z_table, cutoff, heads, "R2SCAN"))

    bin_sum, bin_pc = evaluate_binaries_and_oxides(models_for_eval, args.bin_dft_dir, device)
    bin_sum.to_csv(OUT_DIR / "binaries_oxides_summary.csv", index=False)
    bin_pc.to_csv(OUT_DIR / "binaries_oxides_per_compound.csv", index=False)
    print("\n=== BINARIES & OXIDES SUMMARY ===")
    print(bin_sum.to_string(index=False))

    ph_dft, ph_screen = evaluate_phonons(models_for_eval, args.ph_dft_dir, device)
    if not ph_dft.empty:
        ph_dft.to_csv(OUT_DIR / "phonons_vs_dft.csv", index=False)
        print("\n=== PHONONS VS GPAW DFT ===")
        print(ph_dft.to_string(index=False))
    ph_screen.to_csv(OUT_DIR / "phonons_screen_12solids.csv", index=False)
    print("\n=== 12-SOLID PHONON STABILITY SUMMARY (UNSTABLE FRACTION) ===")
    if not ph_screen.empty:
        stab = ph_screen.groupby(["model", "v_ratio"], as_index=False)["unstable"].sum()
        print(stab.to_string(index=False))


if __name__ == "__main__":
    main()
