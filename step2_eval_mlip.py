"""Step 2 MLIP leaderboard evaluator against converged GPAW PBE and r2SCAN EOS references.

Produces the ml-peg#1119 summary metrics (median compression P MAE, unphysical turning-point
rate, and tensile limit MAE) plus per-crystal errors across all complete DFT crystals.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.io import read as ase_read
from ase.units import GPa

from auto_sync import LANTHANIDES
from mace.calculators import mace_mp
from mace.data import AtomicData, KeySpecification, config_from_atoms
from mace.tools import torch_geometric
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs" / "step2_mlip_latest"
OUT_DIR.mkdir(parents=True, exist_ok=True)
XSF_DIR = ROOT / "acwf_unaries"


def load_complete_dft_frames(
    dft_dir: Path,
    xc: str,
    exclude_elements: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, list], int]:
    """Load complete crystals (>=9 pts spanning <=0.75..>=1.25 V_ref) per crystal for one XC."""
    excl = exclude_elements or frozenset()
    by_crystal: dict[str, list] = defaultdict(list)
    for jf in sorted(dft_dir.glob(f"*__{xc}__v*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        if not rec.get("converged", True) or rec.get("pressure_GPa") is None:
            continue
        if rec["structure"].split("-", 1)[0] in excl:
            continue
        by_crystal[rec["structure"]].append(rec)

    complete: dict[str, list] = {}
    for sname, recs in sorted(by_crystal.items()):
        v_fracs = [float(r["v_frac"]) for r in recs]
        if len(recs) >= 9 and min(v_fracs) <= 0.75 and max(v_fracs) >= 1.25:
            base = ase_read(XSF_DIR / f"{sname}.xsf")
            frames = []
            for r in sorted(recs, key=lambda x: float(x["v_frac"])):
                at = base.copy()
                at.set_cell(base.cell * (float(r["v_frac"]) ** (1.0 / 3.0)), scale_atoms=True)
                at.info["structure"] = sname
                at.info["v_frac"] = float(r["v_frac"])
                at.info["ref_p_gpa"] = float(r["pressure_GPa"])
                frames.append(at)
            complete[sname] = frames
    return complete, len(complete)


def summarize_model_rows(label: str, xc: str, pc_rows: list[dict], skipped: int = 0) -> dict:
    """Aggregate ml-peg summary metrics from per-crystal evaluation rows."""
    comp_maes = [float(r["comp_p_mae_gpa"]) for r in pc_rows if np.isfinite(float(r["comp_p_mae_gpa"]))]
    tens_errs = [float(r["tensile_limit_err_gpa"]) for r in pc_rows if np.isfinite(float(r["tensile_limit_err_gpa"]))]
    turning_count = sum(1 for r in pc_rows if int(r["turning_flips"]) > 0)
    n_eval = len(pc_rows)
    return {
        "model": label,
        "xc": xc,
        "n_crystals": n_eval,
        "skipped_z": skipped,
        "comp_p_mae_median_gpa": round(float(np.median(comp_maes)), 3),
        "comp_p_mae_mean_gpa": round(float(np.mean(comp_maes)), 3),
        "turning_points_pct": round(100.0 * turning_count / max(1, n_eval), 2),
        "turning_crystals": turning_count,
        "tensile_limit_mae_median_gpa": round(float(np.median(tens_errs)), 3),
    }


def _batched_pressures(
    model: torch.nn.Module,
    z_table,
    cutoff: float,
    heads: list[str],
    active_head: str,
    frames: list,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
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
    preds_p: list[float] = []
    for batch in loader:
        batch = batch.to(device)
        bdict = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in batch.to_dict().items()}
        out = model(bdict, compute_force=False, compute_stress=True, training=False)
        s = out["stress"].detach().cpu().numpy()
        preds_p.extend((-np.trace(s, axis1=1, axis2=2) / 3.0 / GPa).tolist())
    return np.asarray(preds_p, dtype=float)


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
    return lo if denom == 0.0 else float(lo + (0.0 - float(ys[i])) * (hi - lo) / denom)


def _eval_smooth(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray) -> np.ndarray:
    order = np.argsort(xs)
    xs, ys = np.asarray(xs, float)[order], np.asarray(ys, float)[order]
    valid = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[valid], ys[valid]
    if xs.size == 0:
        return np.full_like(xq, np.nan, dtype=float)
    if xs.size >= 4:
        return np.asarray(PchipInterpolator(xs, ys, extrapolate=False)(xq), dtype=float)
    return np.interp(xq, xs, ys)


def evaluate_model(
    label: str,
    model_name: str,
    head_name: str | None,
    xc: str,
    crystals: dict[str, list],
    device: str,
    self_v0: bool = False,
) -> tuple[dict, list[dict]]:
    """Run batched MACE stress predictions across all complete crystals and score ml-peg metrics."""
    kwargs = {"model": model_name, "device": device, "default_dtype": "float64"}
    if head_name is not None:
        kwargs["head"] = head_name
    calc = mace_mp(**kwargs)
    model = calc.models[0].to(device=device, dtype=torch.float64).eval()
    z_table = calc.z_table
    cutoff = float(calc.r_max)
    heads = list(getattr(model, "heads", ["default"]))
    active_head = head_name if head_name in heads else heads[0]
    supported_z = set(int(z) for z in z_table.zs)

    valid_names = [
        sname
        for sname, frames in crystals.items()
        if set(int(z) for z in frames[0].get_atomic_numbers()).issubset(supported_z)
    ]
    skipped = len(crystals) - len(valid_names)

    dft_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    base_cells: dict[str, tuple] = {}
    for sname in valid_names:
        frames = crystals[sname]
        vf_raw = np.array([float(at.info["v_frac"]) for at in frames])
        pr_dft = np.array([float(at.info["ref_p_gpa"]) for at in frames])
        v0_dft = _find_v0_ratio(vf_raw, pr_dft) if self_v0 else 1.0
        dft_curves[sname] = (vf_raw / v0_dft, pr_dft)
        base_cells[sname] = ase_read(XSF_DIR / f"{sname}.xsf")

    if self_v0:
        s_grid = np.linspace(0.85, 1.15, 13)
        eq_frames = []
        eq_meta = []
        for sname in valid_names:
            base = base_cells[sname]
            for s in s_grid:
                at = base.copy()
                at.set_cell(base.cell * float(s), scale_atoms=True)
                eq_frames.append(at)
                eq_meta.append((sname, float(s)))
        eq_p = _batched_pressures(model, z_table, cutoff, heads, active_head, eq_frames, device)
        by_s: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (sname, s), pval in zip(eq_meta, eq_p):
            by_s[sname].append((s, float(pval)))
        s0_map: dict[str, float] = {}
        for sname in valid_names:
            pts = sorted(by_s[sname])
            s0_map[sname] = _find_v0_ratio(np.array([x[0] for x in pts]), np.array([x[1] for x in pts]))

        v_scales = (0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30)
        eval_frames = []
        eval_meta = []
        for sname in valid_names:
            base = base_cells[sname]
            s0 = s0_map[sname]
            for vf in v_scales:
                at = base.copy()
                at.set_cell(base.cell * (s0 * (vf ** (1.0 / 3.0))), scale_atoms=True)
                eval_frames.append(at)
                eval_meta.append((sname, float(vf)))
        preds_p = _batched_pressures(model, z_table, cutoff, heads, active_head, eval_frames, device)
        per_struct: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (sname, vf), pp in zip(eval_meta, preds_p):
            per_struct[sname].append((vf, float(pp)))
    else:
        eval_frames = [at for sname in valid_names for at in crystals[sname]]
        preds_p = _batched_pressures(model, z_table, cutoff, heads, active_head, eval_frames, device)
        per_struct = defaultdict(list)
        for at, pp in zip(eval_frames, preds_p):
            per_struct[at.info["structure"]].append((float(at.info["v_frac"]), float(pp)))

    pc_rows: list[dict] = []
    for sname in sorted(per_struct):
        pts = sorted(per_struct[sname], key=lambda x: x[0])
        vfs = np.array([p[0] for p in pts])
        ml_p = np.array([p[1] for p in pts])
        rv, rp = dft_curves[sname]

        if self_v0:
            comp_mask = (rv >= vfs[0]) & (rv <= min(0.90, vfs[-1]))
            if np.any(comp_mask):
                pm_at_dft = _eval_smooth(vfs, ml_p, rv[comp_mask])
                comp_mae = float(np.mean(np.abs(pm_at_dft - rp[comp_mask])))
            else:
                comp_mae = np.nan
            t_lo, t_hi = max(1.00, vfs[0], rv[0]), min(vfs[-1], rv[-1])
            if t_hi > t_lo:
                tg = np.linspace(t_lo, t_hi, 31)
                tens_err = float(abs(np.min(_eval_smooth(vfs, ml_p, tg)) - np.min(_eval_smooth(rv, rp, tg))))
            else:
                tens_err = np.nan
        else:
            comp_mask = vfs <= 0.90
            tens_mask = vfs >= 1.00
            comp_mae = float(np.mean(np.abs(ml_p[comp_mask] - rp[comp_mask]))) if comp_mask.any() else np.nan
            tens_err = float(abs(np.min(ml_p[tens_mask]) - np.min(rp[tens_mask]))) if tens_mask.any() else np.nan

        le1 = ml_p[vfs <= 1.00]
        flips = int(np.sum(np.diff(le1) > 0))

        pc_rows.append(
            {
                "model": label,
                "xc": xc,
                "structure": sname,
                "comp_p_mae_gpa": round(comp_mae, 4),
                "tensile_limit_err_gpa": round(tens_err, 4),
                "p_070_dft_gpa": round(float(rp[0]), 3),
                "p_070_ml_gpa": round(float(ml_p[0]), 3),
                "turning_flips": flips,
            }
        )

    summary = summarize_model_rows(label, xc, pc_rows, skipped=skipped)
    return summary, pc_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dft-dir", type=Path, default=ROOT / "dft_pilot_gpaw")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--incremental", action="store_true", help="Reuse cached mlip_per_crystal.csv rows.")
    parser.add_argument("--self-v0", action="store_true", help="Scale MLIPs by own V0 and DFT by own V0_DFT.")
    parser.add_argument("--exclude-lanthanides", action="store_true", help="Exclude 15 lanthanides (La..Lu) so evaluation matches the 224-crystal ML-PEG reference.")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Using device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.startswith("cuda") else ""))

    excl = LANTHANIDES if args.exclude_lanthanides else None
    pbe_crystals, n_pbe = load_complete_dft_frames(args.dft_dir, "PBE", exclude_elements=excl)
    r2_crystals, n_r2 = load_complete_dft_frames(args.dft_dir, "R2SCAN", exclude_elements=excl)
    print(f"Loaded complete crystals: PBE={n_pbe}, R2SCAN={n_r2}")

    existing_by_key: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    pc_path = OUT_DIR / "mlip_per_crystal.csv"
    if args.incremental and pc_path.exists():
        prev_df = pd.read_csv(pc_path)
        for row in prev_df.to_dict(orient="records"):
            existing_by_key[(str(row["model"]), str(row["xc"]))][str(row["structure"])] = row
        print(f"Incremental mode: loaded {len(prev_df)} cached per-crystal rows.")

    specs = [
        ("mace-matpes-r2scan-0", "mace-matpes-r2scan-0", None, "R2SCAN", r2_crystals),
        ("mh-0__matpes_r2scan", "mh-0", "matpes_r2scan", "R2SCAN", r2_crystals),
        ("mh-1__matpes_r2scan", "mh-1", "matpes_r2scan", "R2SCAN", r2_crystals),
        ("mace-matpes-pbe-0", "mace-matpes-pbe-0", None, "PBE", pbe_crystals),
        ("mh-0__omat_pbe", "mh-0", "omat_pbe", "PBE", pbe_crystals),
        ("mh-1__omat_pbe", "mh-1", "omat_pbe", "PBE", pbe_crystals),
        ("medium-omat-0", "medium-omat-0", None, "PBE", pbe_crystals),
        ("medium-mpa-0", "medium-mpa-0", None, "PBE", pbe_crystals),
    ]

    lb_rows, all_pc = [], []
    for label, mname, hname, xc, crys in specs:
        if not crys:
            continue
        cached = existing_by_key.get((label, xc), {})
        todo_crys = {k: v for k, v in crys.items() if k not in cached} if args.incremental else crys
        print(f"Evaluating {label} ({xc}, todo={len(todo_crys)}/{len(crys)} crystals)...", flush=True)
        try:
            merged = {k: cached[k] for k in crys if k in cached}
            if todo_crys:
                _, new_pc = evaluate_model(label, mname, hname, xc, todo_crys, device, self_v0=args.self_v0)
                for row in new_pc:
                    merged[str(row["structure"])] = row
            merged_rows = [merged[k] for k in sorted(merged)]
            summ = summarize_model_rows(label, xc, merged_rows)
            lb_rows.append(summ)
            all_pc.extend(merged_rows)
            print(" ->", summ, flush=True)
        except Exception as exc:
            print(f" [WARN] {label} failed: {exc}", flush=True)

    lb_df = pd.DataFrame(lb_rows)
    pc_df = pd.DataFrame(all_pc)
    lb_df.to_csv(OUT_DIR / "mlip_leaderboard.csv", index=False)
    pc_df.to_csv(OUT_DIR / "mlip_per_crystal.csv", index=False)
    print("\n=== STEP 2 MLIP LEADERBOARD ===")
    print(lb_df.to_string(index=False))


if __name__ == "__main__":
    main()
