"""Step 3: Mechanistic & minimal-data fine-tuning ablation for mh-0 compression collapse.

Tests how few compressed/tension DFT frames fix mh-0's negative-pressure collapse
without degrading ambient ACWF (0.94-1.06 V0) properties or other heads (e.g. omat_pbe).

Usage:
  # Local fast verification using mh-1 (matpes_r2scan) as proxy reference:
  python step3_finetune_ablation.py --teacher-smoke-test

  # Real DFT run (on Colab L4/A100 or local after GPAW/VASP pilot):
  python step3_finetune_ablation.py --dft-dir dft_pilot_gpaw --xc R2SCAN --device auto
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read
from ase.units import GPa
from mace.calculators import mace_mp
from mace.data import AtomicData, KeySpecification, config_from_atoms
from mace.modules.loss import WeightedEnergyForcesStressLoss
from mace.tools import torch_geometric

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs" / "step3_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
XSF_DIR = ROOT / "acwf_unaries"

LANTHANIDES = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}

DEFAULT_TRAIN_STRUCTS = ["Al-FCC", "Cu-FCC", "Mg-FCC", "Mo-BCC"]
EXTENDED_TRAIN_STRUCTS = [
    "Al-FCC",
    "Cu-FCC",
    "Mg-FCC",
    "Mo-BCC",
    "W-BCC",
    "Si-Diamond",
    "Fe-BCC",
    "Mn-FCC",
    "Ca-SC",
    "Ba-SC",
]
TRAIN_ELEMENTS = {s.split("-")[0] for s in EXTENDED_TRAIN_STRUCTS}
REP_PLOT_STRUCTS = [
    "Al-FCC",
    "Al-BCC",
    "Cu-FCC",
    "Si-Diamond",
    "W-BCC",
    "Fe-BCC",
    "Mn-FCC",
    "Ca-SC",
    "Ba-SC",
    "Au-FCC",
    "C-Diamond",
    "Ti-FCC",
]
DEFAULT_UNSEEN_PHASE_TEST = ["Al-BCC"]
# Strictly element-disjoint from both DEFAULT_TRAIN_STRUCTS and EXTENDED_TRAIN_STRUCTS
DEFAULT_UNSEEN_ELEM_TEST = [
    "C-Diamond",
    "Ti-FCC",
    "Pt-FCC",
    "Ge-Diamond",
    "V-BCC",
    "Nb-BCC",
    "Ta-BCC",
    "Au-FCC",
    "Ag-FCC",
    "Zn-FCC",
    "Zr-BCC",
    "S-FCC",
]
AMBIENT_ACWF_FRACS = tuple(np.round(np.linspace(0.94, 1.06, 7), 2))
ALL_VOL_FRACS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30)


def fit_bm_v0_b0_b1(volumes: np.ndarray, energies: np.ndarray) -> dict[str, float] | None:
    """Fit 3rd-order Birch-Murnaghan EOS identical to ml-peg acwf_utils."""
    volumes = np.asarray(volumes, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if volumes.size < 4:
        return None
    coeffs = np.polyfit(volumes ** (-2.0 / 3.0), energies, 3)
    d0 = np.poly1d(coeffs)
    d1 = np.polyder(d0, 1)
    d2 = np.polyder(d1, 1)
    d3 = np.polyder(d2, 1)
    for r in np.roots(d1):
        if abs(r.imag) < 1e-8 and r.real > 0 and d2(r.real) > 0:
            x = float(r.real)
            break
    else:
        return None
    dv2 = 4.0 / 9.0 * x**5 * float(d2(x))
    dv3 = -20.0 / 9.0 * x ** (13.0 / 2.0) * float(d2(x)) - 8.0 / 27.0 * x ** (15.0 / 2.0) * float(d3(x))
    v0 = x ** (-3.0 / 2.0)
    b0 = dv2 * v0
    b1 = -1.0 - v0 * dv3 / dv2
    return {"V0": float(v0), "B0_GPa": float(b0 / GPa), "B1": float(b1)}


def load_base_structure(name: str) -> Atoms:
    xsf = XSF_DIR / f"{name}.xsf"
    if xsf.exists():
        return ase_read(xsf)
    sym, phase = name.split("-")
    proto_map = {"FCC": "fcc", "BCC": "bcc", "SC": "sc", "Diamond": "diamond"}
    return bulk(sym, proto_map[phase], cubic=False)


def build_teacher_dataset(
    struct_names: list[str],
    v_fracs: tuple[float, ...],
    teacher_calc,
) -> list[Atoms]:
    """Generate reference Atoms with energy/forces/stress from teacher_calc (smoke test only)."""
    frames: list[Atoms] = []
    for sname in struct_names:
        base = load_base_structure(sname)
        for vf in v_fracs:
            at = base.copy()
            at.set_cell(base.cell * (vf ** (1.0 / 3.0)), scale_atoms=True)
            at.calc = teacher_calc
            e = float(at.get_potential_energy())
            f = at.get_forces().copy()
            s = at.get_stress(voigt=True).copy()
            at.calc = None
            at.info["REF_energy"] = e
            at.info["REF_stress"] = s
            at.arrays["REF_forces"] = f
            at.info["structure"] = sname
            at.info["v_frac"] = float(vf)
            frames.append(at)
    return frames


def load_gpaw_dft_dataset(dft_dir: Path, xc: str) -> list[Atoms]:
    """Load resumable GPAW JSON records into Atoms with REF_energy/forces/stress."""
    frames: list[Atoms] = []
    for jf in sorted(dft_dir.glob(f"*__{xc}__v*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        base = load_base_structure(rec["structure"])
        at = base.copy()
        at.set_cell(base.cell * (rec["v_frac"] ** (1.0 / 3.0)), scale_atoms=True)
        if "stress_voigt_eV_A3" in rec:
            s_voigt = np.array(rec["stress_voigt_eV_A3"], dtype=float)
        else:
            p_ev_a3 = float(rec["pressure_GPa"]) * GPa
            s_voigt = np.array([-p_ev_a3, -p_ev_a3, -p_ev_a3, 0.0, 0.0, 0.0], dtype=float)
        at.info["REF_energy"] = float(rec["energy_eV"])
        at.info["REF_stress"] = s_voigt
        at.arrays["REF_forces"] = np.array(
            rec.get("forces_eV_A", np.zeros((len(at), 3))), dtype=float
        )
        at.info["structure"] = rec["structure"]
        at.info["v_frac"] = float(rec["v_frac"])
        frames.append(at)
    return frames


def atoms_to_atomic_data(
    frames: list[Atoms],
    z_table,
    cutoff: float,
    heads: list[str],
    head_name: str,
) -> list[AtomicData]:
    key_spec = KeySpecification(
        info_keys={"energy": "REF_energy", "stress": "REF_stress"},
        arrays_keys={"forces": "REF_forces"},
    )
    out = []
    for at in frames:
        cfg = config_from_atoms(at, key_specification=key_spec, head_name=head_name)
        cfg.weight = 1.0
        out.append(AtomicData.from_config(cfg, z_table=z_table, cutoff=cutoff, heads=heads))
    return out


def configure_trainable_params(model: torch.nn.Module, scope: str) -> int:
    for p in model.parameters():
        p.requires_grad = False
    if scope == "readout_1_only":
        for name, p in model.named_parameters():
            if name.startswith("readouts.1."):
                p.requires_grad = True
    elif scope == "readouts_all":
        for name, p in model.named_parameters():
            if name.startswith("readouts."):
                p.requires_grad = True
    elif scope == "last_block_plus_readouts":
        for name, p in model.named_parameters():
            if name.startswith(("readouts.", "interactions.1.", "products.1.")):
                p.requires_grad = True
    elif scope == "full_model":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown scope: {scope}")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_finetune(
    base_model: torch.nn.Module,
    z_table,
    cutoff: float,
    heads: list[str],
    train_frames: list[Atoms],
    replay_frames: list[Atoms],
    scope: str,
    head_name: str = "matpes_r2scan",
    epochs: int = 40,
    lr: float = 2e-3,
    device: str = "cpu",
    seed: int = 42,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model).to(device=device, dtype=torch.float64)
    n_trainable = configure_trainable_params(model, scope)
    if n_trainable == 0:
        raise RuntimeError(f"No trainable parameters selected for scope={scope}")

    combined = list(train_frames) + list(replay_frames)
    data_list = atoms_to_atomic_data(combined, z_table, cutoff, heads, head_name=head_name)
    loader = torch_geometric.dataloader.DataLoader(
        data_list, batch_size=min(16, len(data_list)), shuffle=True
    )

    omat_loader = None
    if getattr(run_finetune, "_omat_replay_frames", None):
        omat_data = atoms_to_atomic_data(
            run_finetune._omat_replay_frames, z_table, cutoff, heads, head_name="omat_pbe"
        )
        omat_loader = torch_geometric.dataloader.DataLoader(
            omat_data, batch_size=min(16, len(omat_data)), shuffle=True
        )

    loss_fn = WeightedEnergyForcesStressLoss(energy_weight=1.0, forces_weight=1.0, stress_weight=25.0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    model.train()
    for _epoch in range(epochs):
        omat_iter = iter(omat_loader) if omat_loader is not None else None
        for batch in loader:
            batch = batch.to(device)
            bdict = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in batch.to_dict().items()}
            opt.zero_grad()
            out = model(bdict, compute_force=True, compute_stress=True, training=True)
            loss = loss_fn(pred=out, ref=batch)
            if omat_iter is not None:
                try:
                    obatch = next(omat_iter)
                except StopIteration:
                    omat_iter = iter(omat_loader)
                    obatch = next(omat_iter)
                obatch = obatch.to(device)
                obdict = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in obatch.to_dict().items()}
                oout = model(obdict, compute_force=True, compute_stress=True, training=True)
                loss = loss + 0.5 * loss_fn(pred=oout, ref=obatch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=5.0
            )
            opt.step()
        scheduler.step()

    model.eval()
    return model


def eval_frames(
    model: torch.nn.Module,
    z_table,
    cutoff: float,
    heads: list[str],
    frames: list[Atoms],
    head_name: str,
    device: str = "cpu",
) -> pd.DataFrame:
    data_list = atoms_to_atomic_data(frames, z_table, cutoff, heads, head_name=head_name)
    loader = torch_geometric.dataloader.DataLoader(data_list, batch_size=32, shuffle=False)
    preds_e, preds_p = [], []
    for batch in loader:
        batch = batch.to(device)
        bdict = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in batch.to_dict().items()}
        out = model(bdict, compute_force=False, compute_stress=True, training=False)
        preds_e.extend(out["energy"].detach().cpu().numpy().tolist())
        s = out["stress"].detach().cpu().numpy()
        preds_p.extend((-np.trace(s, axis1=1, axis2=2) / 3.0 / GPa).tolist())

    rows = []
    for at, pe, pp in zip(frames, preds_e, preds_p):
        ref_p = float(-np.mean(at.info["REF_stress"][:3]) / GPa)
        rows.append(
            {
                "structure": at.info["structure"],
                "v_frac": at.info["v_frac"],
                "vol_per_atom": at.get_volume() / len(at),
                "ref_e_per_atom": at.info["REF_energy"] / len(at),
                "pred_e_per_atom": pe / len(at),
                "ref_p_gpa": ref_p,
                "pred_p_gpa": pp,
                "p_err_gpa": abs(pp - ref_p),
            }
        )
    return pd.DataFrame(rows)


def summarize_eval(
    eval_df: pd.DataFrame,
    ambient_ref_df: pd.DataFrame,
    model_name: str,
    cross_head_drift_gpa: float,
    matpes_amb_drift_gpa: float = 0.0,
    omat_amb_drift_gpa: float = 0.0,
    omat_comp_p_mae_gpa: float | None = None,
    baseline_per_crystal: dict[str, float] | None = None,
    train_elements: set[str] | None = None,
) -> dict:
    comp = eval_df[eval_df["v_frac"] <= 0.90]
    sign_flips = 0
    for _s, grp in eval_df[eval_df["v_frac"] <= 1.00].sort_values("v_frac").groupby("structure"):
        dp = np.diff(grp["pred_p_gpa"].to_numpy())
        sign_flips += int(np.sum(dp > 0))

    al_070 = eval_df[(eval_df["structure"] == "Al-FCC") & (eval_df["v_frac"] == 0.70)]["pred_p_gpa"]
    al_070_p = float(al_070.iloc[0]) if len(al_070) else float("nan")

    v0_errs, b0_errs = [], []
    for sname, sgrp in eval_df.groupby("structure"):
        grp = sgrp[(sgrp["v_frac"] >= 0.94) & (sgrp["v_frac"] <= 1.06)]
        ref_grp = ambient_ref_df[(ambient_ref_df["structure"] == sname) & (ambient_ref_df["v_frac"] >= 0.94) & (ambient_ref_df["v_frac"] <= 1.06)]
        if len(grp) < 4 or len(ref_grp) < 4:
            grp = sgrp[(sgrp["v_frac"] >= 0.85) & (sgrp["v_frac"] <= 1.15)]
            ref_grp = ambient_ref_df[(ambient_ref_df["structure"] == sname) & (ambient_ref_df["v_frac"] >= 0.85) & (ambient_ref_df["v_frac"] <= 1.15)]
        if len(grp) >= 4 and len(ref_grp) >= 4:
            bm_pred = fit_bm_v0_b0_b1(grp["vol_per_atom"].to_numpy(), grp["pred_e_per_atom"].to_numpy())
            bm_ref = fit_bm_v0_b0_b1(ref_grp["vol_per_atom"].to_numpy(), ref_grp["ref_e_per_atom"].to_numpy())
            if bm_pred and bm_ref:
                v0_errs.append(100.0 * abs(bm_pred["V0"] - bm_ref["V0"]) / bm_ref["V0"])
                b0_errs.append(100.0 * abs(bm_pred["B0_GPa"] - bm_ref["B0_GPa"]) / bm_ref["B0_GPa"])

    per_solid_mae = comp.groupby("structure")["p_err_gpa"].mean()
    tr_els = train_elements if train_elements is not None else TRAIN_ELEMENTS
    unseen_all_solids = [s for s in per_solid_mae.index if s.split("-")[0] not in tr_els]
    unseen_all_vals = per_solid_mae.loc[unseen_all_solids] if unseen_all_solids else pd.Series(dtype=float)

    improved_unseen = 0
    worsened_unseen = 0
    if baseline_per_crystal is not None and len(unseen_all_vals):
        for s, val in unseen_all_vals.items():
            base_val = baseline_per_crystal.get(s)
            if base_val is None:
                continue
            if float(val) < base_val - 0.05:
                improved_unseen += 1
            elif float(val) > base_val + 0.05:
                worsened_unseen += 1

    seen_comp = comp[comp["structure"].isin(DEFAULT_TRAIN_STRUCTS)]
    unseen_ph = comp[comp["structure"].isin(DEFAULT_UNSEEN_PHASE_TEST)]
    unseen_el = comp[comp["structure"].isin(DEFAULT_UNSEEN_ELEM_TEST)]

    return {
        "run": model_name,
        "comp_p_mae_gpa": round(float(per_solid_mae.mean()), 3),
        "comp_p_median_gpa": round(float(per_solid_mae.median()), 3),
        "comp_p_rmse_gpa": round(float(np.sqrt(np.mean(comp["p_err_gpa"] ** 2))), 3),
        "unseen_all_mean_gpa": round(float(unseen_all_vals.mean()), 3) if len(unseen_all_vals) else None,
        "unseen_all_median_gpa": round(float(unseen_all_vals.median()), 3) if len(unseen_all_vals) else None,
        "unseen_improved": improved_unseen if baseline_per_crystal is not None else None,
        "unseen_worsened": worsened_unseen if baseline_per_crystal is not None else None,
        "seen_p_mae": round(float(seen_comp["p_err_gpa"].mean()), 2) if len(seen_comp) else None,
        "unseen_ph_mae": round(float(unseen_ph["p_err_gpa"].mean()), 2) if len(unseen_ph) else None,
        "unseen_el_mae": round(float(unseen_el["p_err_gpa"].mean()), 2) if len(unseen_el) else None,
        "al_fcc_p_070_gpa": round(al_070_p, 2),
        "comp_sign_flips": sign_flips,
        "ambient_v0_err_pct": round(float(np.median(v0_errs)), 3) if v0_errs else None,
        "ambient_b0_err_pct": round(float(np.median(b0_errs)), 3) if b0_errs else None,
        "matpes_amb_drift_gpa": round(float(matpes_amb_drift_gpa), 4),
        "omat_amb_drift_gpa": round(float(omat_amb_drift_gpa), 4),
        "omat_comp_p_mae_gpa": round(float(omat_comp_p_mae_gpa), 3) if omat_comp_p_mae_gpa is not None else None,
        "omat_head_p_drift_gpa": round(cross_head_drift_gpa, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-smoke-test", action="store_true")
    parser.add_argument("--dft-dir", type=Path, default=None)
    parser.add_argument("--xc", type=str, default="R2SCAN")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--exclude-lanthanides", action="store_true")
    args = parser.parse_args()

    # Enforce strict element-level train/test disjointness
    assert not (TRAIN_ELEMENTS & {s.split("-")[0] for s in DEFAULT_UNSEEN_ELEM_TEST}), "Train/test element leakage!"

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        if args.allow_cpu:
            device = "cpu"
        else:
            raise RuntimeError(
                "GPU (CUDA) requested but not available on this machine. "
                "Run on Colab Pro (L4/A100) / IITP A100 GPU, or pass --allow-cpu explicitly."
            )
    print(f"Using device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.startswith("cuda") else ""))

    mh0_calc = mace_mp(model="mh-0", head="matpes_r2scan", device=device, default_dtype="float64")
    base_model = mh0_calc.models[0]
    heads = list(base_model.heads)
    z_table = mh0_calc.z_table
    cutoff = float(mh0_calc.r_max)
    supported_z = {int(z) for z in z_table.zs}

    if args.teacher_smoke_test:
        print("Running smoke-test dataset via mh-1 (matpes_r2scan) as reference...")
        teacher = mace_mp(model="mh-1", head="matpes_r2scan", device=device, default_dtype="float64")
        all_structs = DEFAULT_TRAIN_STRUCTS + DEFAULT_UNSEEN_PHASE_TEST + DEFAULT_UNSEEN_ELEM_TEST
        eval_frames_all = build_teacher_dataset(all_structs, ALL_VOL_FRACS, teacher)
        ambient_frames = build_teacher_dataset(all_structs, AMBIENT_ACWF_FRACS, teacher)
        compressed_pool = [
            f for f in eval_frames_all if f.info["structure"] in DEFAULT_TRAIN_STRUCTS and f.info["v_frac"] <= 0.90
        ]
        compressed_ext_pool = list(compressed_pool)
        replay_pool = [f for f in ambient_frames if f.info["structure"] in DEFAULT_TRAIN_STRUCTS]
        epochs = min(args.epochs, 20)
    elif args.dft_dir is not None:
        all_dft = load_gpaw_dft_dataset(args.dft_dir, args.xc)
        all_dft = [f for f in all_dft if {int(z) for z in f.get_atomic_numbers()}.issubset(supported_z)]
        if args.exclude_lanthanides:
            all_dft = [f for f in all_dft if f.info["structure"].split("-")[0] not in LANTHANIDES]
        if not all_dft:
            raise FileNotFoundError(f"No supported GPAW JSONs found in {args.dft_dir} for xc={args.xc}")
        eval_frames_all = all_dft
        ambient_frames = [f for f in all_dft if 0.85 <= f.info["v_frac"] <= 1.15]
        compressed_pool = [
            f for f in all_dft if f.info["structure"] in DEFAULT_TRAIN_STRUCTS and f.info["v_frac"] <= 0.90
        ]
        compressed_ext_pool = [
            f for f in all_dft if f.info["structure"] in EXTENDED_TRAIN_STRUCTS and f.info["v_frac"] <= 0.90
        ]
        replay_pool = [f for f in ambient_frames if f.info["structure"] in EXTENDED_TRAIN_STRUCTS]
        if not replay_pool:
            replay_pool = [f for f in ambient_frames if f.info["structure"] in DEFAULT_TRAIN_STRUCTS]
        epochs = args.epochs
    else:
        raise SystemExit("Pass either --teacher-smoke-test or --dft-dir <path>")

    base_dev = copy.deepcopy(base_model).to(device=device, dtype=torch.float64)
    base_r2 = eval_frames(base_dev, z_table, cutoff, heads, eval_frames_all, "matpes_r2scan", device=device)

    # Align DFT REF_energy per element at v~1.00 to base_model's atomic E0 reference
    # (preserves all EOS shapes dE/dV, V0, B0, forces, stresses identically across codes)
    if args.dft_dir is not None:
        best_dist: dict[str, float] = {}
        elem_shift_per_atom: dict[str, float] = {}
        for idx_f, at in enumerate(eval_frames_all):
            sym = at.get_chemical_symbols()[0]
            dist = abs(float(at.info["v_frac"]) - 1.0)
            if sym not in best_dist or dist < best_dist[sym]:
                best_dist[sym] = dist
                pred_e_at = float(base_r2.iloc[idx_f]["pred_e_per_atom"])
                ref_e_at = float(at.info["REF_energy"]) / len(at)
                elem_shift_per_atom[sym] = ref_e_at - pred_e_at
        for f in eval_frames_all:
            sym = f.get_chemical_symbols()[0]
            f.info["REF_energy"] = float(f.info["REF_energy"]) - len(f) * elem_shift_per_atom[sym]
        base_r2["ref_e_per_atom"] = [float(f.info["REF_energy"]) / len(f) for f in eval_frames_all]
        print("Aligned per-element GPAW->mh0 E0 offsets (eV/atom):", {k: round(v, 3) for k, v in sorted(elem_shift_per_atom.items())})

    base_amb = eval_frames(base_dev, z_table, cutoff, heads, ambient_frames, "matpes_r2scan", device=device)
    base_omat = eval_frames(base_dev, z_table, cutoff, heads, eval_frames_all, "omat_pbe", device=device)

    # Ambient self-replay pseudo-labels on omat_pbe (avoid broken compressed pseudo-labels!)
    omat_ambient_replay: list[Atoms] = []
    if replay_pool:
        omat_data_all = atoms_to_atomic_data(replay_pool, z_table, cutoff, heads, head_name="omat_pbe")
        oloader = torch_geometric.dataloader.DataLoader(omat_data_all, batch_size=32, shuffle=False)
        for batch_o, at_chunk_idx in zip(oloader, range(0, len(replay_pool), 32)):
            b_o = batch_o.to(device)
            bdict_o = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in b_o.to_dict().items()}
            o_out = base_dev(bdict_o, compute_force=True, compute_stress=True, training=False)
            es_o = o_out["energy"].detach().cpu().numpy()
            ss_o = o_out["stress"].detach().cpu().numpy()
            ptr = b_o["ptr"].detach().cpu().numpy()
            fs_o = o_out["forces"].detach().cpu().numpy()
            for j in range(len(es_o)):
                src_at = replay_pool[at_chunk_idx + j].copy()
                src_at.info["REF_energy"] = float(es_o[j])
                s33 = ss_o[j]
                src_at.info["REF_stress"] = np.array([s33[0, 0], s33[1, 1], s33[2, 2], s33[1, 2], s33[0, 2], s33[0, 1]], dtype=float)
                src_at.arrays["REF_forces"] = fs_o[ptr[j] : ptr[j + 1]].copy()
                omat_ambient_replay.append(src_at)

    # Also load aligned PBE DFT compressed frames for true dual-head (R2SCAN + PBE) training
    pbe_comp_map: dict[tuple[str, float], Atoms] = {}
    all_pbe_comp: list[Atoms] = []
    if args.dft_dir is not None and args.xc != "PBE":
        all_pbe = load_gpaw_dft_dataset(args.dft_dir, "PBE")
        all_pbe = [f for f in all_pbe if {int(z) for z in f.get_atomic_numbers()}.issubset(supported_z)]
        if all_pbe:
            pbe_base_df = eval_frames(base_dev, z_table, cutoff, heads, all_pbe, "omat_pbe", device=device)
            best_pbe_dist: dict[str, float] = {}
            pbe_shift: dict[str, float] = {}
            for idx_p, at_p in enumerate(all_pbe):
                sym = at_p.get_chemical_symbols()[0]
                dist = abs(float(at_p.info["v_frac"]) - 1.0)
                if sym not in best_pbe_dist or dist < best_pbe_dist[sym]:
                    best_pbe_dist[sym] = dist
                    pbe_shift[sym] = float(at_p.info["REF_energy"]) / len(at_p) - float(pbe_base_df.iloc[idx_p]["pred_e_per_atom"])
            for at_p in all_pbe:
                sym = at_p.get_chemical_symbols()[0]
                if sym in pbe_shift and at_p.info["v_frac"] <= 0.90:
                    cp_p = at_p.copy()
                    cp_p.info["REF_energy"] = float(cp_p.info["REF_energy"]) - len(cp_p) * pbe_shift[sym]
                    pbe_comp_map[(cp_p.info["structure"], round(float(cp_p.info["v_frac"]), 2))] = cp_p
                    all_pbe_comp.append(cp_p)

    amb_mask_omat = base_omat["v_frac"].between(0.85, 1.15).to_numpy()
    base_omat_comp_mae = None
    if all_pbe_comp:
        base_pbe_comp_df = eval_frames(base_dev, z_table, cutoff, heads, all_pbe_comp, "omat_pbe", device=device)
        base_omat_comp_mae = float(base_pbe_comp_df["p_err_gpa"].mean())

    base_comp_map = (
        base_r2[base_r2["v_frac"] <= 0.90].groupby("structure")["p_err_gpa"].mean().to_dict()
    )
    results = [
        summarize_eval(
            pd.concat([base_r2, base_amb]).drop_duplicates(subset=["structure", "v_frac"]),
            base_amb,
            "baseline_mh0",
            0.0,
            matpes_amb_drift_gpa=0.0,
            omat_amb_drift_gpa=0.0,
            omat_comp_p_mae_gpa=base_omat_comp_mae,
            baseline_per_crystal=base_comp_map,
        )
    ]
    results[0]["seed"] = -1
    print("Baseline:", results[0])
    curve_frames = {"baseline_mh0": base_r2}

    configs = [
        ("readout1_N4_replay", "readout_1_only", compressed_pool, 4, True, 4e-3, "none"),
        ("readouts_N12_replay", "readouts_all", compressed_pool, 12, True, 4e-3, "none"),
        ("lastblk_N12_replay", "last_block_plus_readouts", compressed_pool, 12, True, 2e-4, "none"),
        ("full_N6_replay", "full_model", compressed_ext_pool, 6, True, 1e-4, "ambient_replay"),
        ("full_N12_replay", "full_model", compressed_ext_pool, 12, True, 1e-4, "ambient_replay"),
        ("full_N20_both_amb", "full_model", compressed_ext_pool, 20, True, 1e-4, "ambient_replay"),
        ("full_N30_both_amb", "full_model", compressed_ext_pool, 30, True, 1e-4, "ambient_replay"),
        ("full_N30_dual_dft", "full_model", compressed_ext_pool, 30, True, 1e-4, "dual_dft"),
        ("full_N50_dual_dft", "full_model", compressed_ext_pool, 50, True, 1e-4, "dual_dft"),
    ]

    per_crystal_dfs: dict[str, pd.DataFrame] = {"baseline_mh0": base_r2}
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        for label, scope, src_pool, n_comp, use_replay, lr, omat_mode in configs:
            t0 = time.time()
            idx = rng.choice(len(src_pool), size=min(n_comp, len(src_pool)), replace=False)
            train_sub = [src_pool[i] for i in idx]
            replay_sub = replay_pool if use_replay else []
            if omat_mode == "ambient_replay":
                run_finetune._omat_replay_frames = list(omat_ambient_replay) if omat_ambient_replay else None
            elif omat_mode == "dual_dft":
                pbe_matched = [
                    pbe_comp_map[(f.info["structure"], round(float(f.info["v_frac"]), 2))]
                    for f in train_sub
                    if (f.info["structure"], round(float(f.info["v_frac"]), 2)) in pbe_comp_map
                ]
                run_finetune._omat_replay_frames = omat_ambient_replay + pbe_matched
            else:
                run_finetune._omat_replay_frames = None
            ft_model = run_finetune(
                base_model,
                z_table,
                cutoff,
                heads,
                train_frames=train_sub,
                replay_frames=replay_sub,
                scope=scope,
                head_name="matpes_r2scan",
                epochs=epochs,
                lr=lr,
                device=device,
            )
            run_finetune._omat_replay_frames = None
            ev_r2 = eval_frames(ft_model, z_table, cutoff, heads, eval_frames_all, "matpes_r2scan", device=device)
            ev_amb = eval_frames(ft_model, z_table, cutoff, heads, ambient_frames, "matpes_r2scan", device=device)
            ev_omat = eval_frames(ft_model, z_table, cutoff, heads, eval_frames_all, "omat_pbe", device=device)
            matpes_amb_drift = float(np.mean(np.abs(ev_amb["pred_p_gpa"].to_numpy() - base_amb["pred_p_gpa"].to_numpy())))
            omat_drift = float(np.mean(np.abs(ev_omat["pred_p_gpa"].to_numpy() - base_omat["pred_p_gpa"].to_numpy())))
            omat_amb_drift = float(
                np.mean(np.abs(ev_omat["pred_p_gpa"].to_numpy()[amb_mask_omat] - base_omat["pred_p_gpa"].to_numpy()[amb_mask_omat]))
            ) if amb_mask_omat.any() else 0.0
            omat_comp_mae = None
            if all_pbe_comp:
                ft_pbe_comp_df = eval_frames(ft_model, z_table, cutoff, heads, all_pbe_comp, "omat_pbe", device=device)
                omat_comp_mae = float(ft_pbe_comp_df["p_err_gpa"].mean())
            row = summarize_eval(
                pd.concat([ev_r2, ev_amb]).drop_duplicates(subset=["structure", "v_frac"]),
                base_amb,
                label,
                omat_drift,
                matpes_amb_drift_gpa=matpes_amb_drift,
                omat_amb_drift_gpa=omat_amb_drift,
                omat_comp_p_mae_gpa=omat_comp_mae,
                baseline_per_crystal=base_comp_map,
            )
            row["seed"] = seed
            row["elapsed_s"] = round(time.time() - t0, 1)
            results.append(row)
            if seed == args.seeds[0]:
                per_crystal_dfs[label] = ev_r2
                if label in ("readouts_N12_replay", "full_N12_replay", "full_N30_both_amb", "full_N50_dual_dft"):
                    curve_frames[label] = ev_r2
            print("Finished:", row, flush=True)

    # Plot 12 representative crystals (safe pixel size regardless of total DFT crystal count)
    all_avail = sorted(base_r2["structure"].unique())
    plot_structs = [s for s in REP_PLOT_STRUCTS if s in all_avail]
    if len(plot_structs) < 12:
        for s in all_avail:
            if s not in plot_structs:
                plot_structs.append(s)
            if len(plot_structs) >= 12:
                break
    ncols = min(4, len(plot_structs))
    nrows = int(np.ceil(len(plot_structs) / ncols))
    fig_c, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.4 * nrows), dpi=150, squeeze=False)
    for ax, sname in zip(axes.ravel(), plot_structs):
        ref_sub = base_r2[base_r2["structure"] == sname].sort_values("v_frac")
        ax.plot(ref_sub["v_frac"], ref_sub["ref_p_gpa"], "k-o", ms=3.5, lw=1.8, label="GPAW R2SCAN")
        for cname, cdf in curve_frames.items():
            sub = cdf[cdf["structure"] == sname].sort_values("v_frac")
            ax.plot(sub["v_frac"], sub["pred_p_gpa"], "--", lw=1.4, label=cname)
        ax.axhline(0.0, color="gray", lw=0.7, ls=":")
        ax.set_title(sname, fontsize=9.5)
        ax.set_xlabel("V / V_ref")
        ax.set_ylabel("P (GPa)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.0)
    for ax in axes.ravel()[len(plot_structs):]:
        ax.axis("off")
    fig_c.tight_layout()
    fig_c.savefig(OUT_DIR / "eos_curves_comparison.png")

    # Export per-crystal compression MAE comparison across key models
    pc_rows = []
    for run_tag, df_ev in per_crystal_dfs.items():
        comp_sub = df_ev[df_ev["v_frac"] <= 0.90]
        for sname, sgrp in comp_sub.groupby("structure"):
            all_sub = df_ev[(df_ev["structure"] == sname) & (df_ev["v_frac"] <= 1.00)].sort_values("v_frac")
            flips = int(np.sum(np.diff(all_sub["pred_p_gpa"].to_numpy()) > 0))
            p070 = all_sub[all_sub["v_frac"] == 0.70]["pred_p_gpa"]
            pc_rows.append(
                {
                    "run": run_tag,
                    "structure": sname,
                    "comp_p_mae_gpa": round(float(sgrp["p_err_gpa"].mean()), 3),
                    "p_070_gpa": round(float(p070.iloc[0]), 2) if len(p070) else None,
                    "sign_flips": flips,
                }
            )
    pd.DataFrame(pc_rows).to_csv(OUT_DIR / "per_crystal_ablation.csv", index=False)

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "ablation_summary.csv", index=False)
    if len(args.seeds) > 1:
        agg_cols = [
            "comp_p_mae_gpa", "comp_p_median_gpa", "unseen_all_mean_gpa",
            "unseen_all_median_gpa", "unseen_improved", "unseen_worsened",
            "comp_sign_flips", "matpes_amb_drift_gpa", "omat_amb_drift_gpa",
        ]
        present = [c for c in agg_cols if c in res_df.columns]
        seed_agg = res_df.groupby("run", sort=False)[present].agg(["mean", "std"]).round(3)
        seed_agg.columns = [f"{c}_{st}" for c, st in seed_agg.columns]
        seed_agg.reset_index().to_csv(OUT_DIR / "ablation_seed_agg.csv", index=False)
    print("\n=== STEP 3 ABLATION SUMMARY ===")
    print(res_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    x = np.arange(len(res_df))
    w = 0.27
    ax.bar(x - w, res_df["comp_p_mae_gpa"], width=w, label="r2SCAN Comp P MAE (GPa)")
    ax.bar(x, res_df["omat_amb_drift_gpa"], width=w, label="omat_pbe Ambient Drift (0.85-1.15 V0, GPa)")
    ax.bar(x + w, res_df["matpes_amb_drift_gpa"], width=w, label="matpes_r2scan Ambient Drift (GPa)")
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["run"], rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Mean Error / Drift (GPa)")
    ax.set_title("Step 3 Fine-Tuning Ablation: Compression Fix vs Ambient Non-Forgetting")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_summary.png")
    print("Saved outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
