"""Draft calculation module for ddmms/ml-peg#1119 (0.70-1.30 V0 compression & tension EOS)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import read, write
from ase.units import GPa
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from tqdm import tqdm

VOLUME_SCALE_FACTORS = tuple(np.round(np.linspace(0.70, 1.30, 13), 2))


def find_equilibrium_scale(atoms: Atoms, calc: Any, bounds: tuple[float, float] = (0.85, 1.15)) -> float:
    """Find isotropic linear scale factor s where hydrostatic pressure P(s) == 0."""
    def eval_ep(s: float) -> tuple[float, float]:
        at = atoms.copy()
        at.set_cell(atoms.cell * s, scale_atoms=True)
        at.calc = calc
        e = float(at.get_potential_energy())
        p = float(-np.trace(at.get_stress(voigt=False)) / 3.0 / GPa)
        return e, p

    grid = np.linspace(bounds[0], bounds[1], 13)
    pressures = [eval_ep(float(s))[1] for s in grid]
    for i in range(len(grid) - 1):
        if pressures[i] >= 0.0 >= pressures[i + 1]:
            return float(brentq(lambda s: eval_ep(s)[1], float(grid[i]), float(grid[i + 1])))

    res = minimize_scalar(lambda s: eval_ep(s)[0], bounds=bounds, method="bounded")
    return float(res.x)


def run_eos_extreme_for_model(
    model_name: str,
    calc: Any,
    xsf_files: list[Path],
    out_dir: Path,
) -> Path:
    """Compute E(V) and hydrostatic P(V) across 0.70-1.30 V0 (relative to model V0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[Atoms] = []

    for xsf in tqdm(xsf_files, desc=f"{model_name} eos_extreme"):
        base = read(xsf)
        label = xsf.stem
        try:
            s0 = find_equilibrium_scale(base, calc)
        except Exception as exc:
            warn(f"Equilibrium search failed for {label} ({model_name}): {exc}", stacklevel=2)
            continue

        for vf in VOLUME_SCALE_FACTORS:
            scaled = base.copy()
            scaled.set_cell(base.cell * s0 * (vf ** (1.0 / 3.0)), scale_atoms=True)
            scaled.calc = calc
            try:
                e = float(scaled.get_potential_energy())
                stress = scaled.get_stress(voigt=False)
                p_gpa = float(-np.trace(stress) / 3.0 / GPa)
            except Exception as exc:
                warn(f"Error on {label} at {vf} V0 ({model_name}): {exc}", stacklevel=2)
                e = np.nan
                p_gpa = np.nan
            scaled.calc = None
            scaled.info = {
                "label": label,
                "volume_scale": float(vf),
                "vol_per_atom": float(scaled.get_volume() / len(scaled)),
                "mlip_energy": e,
                "mlip_pressure_gpa": p_gpa,
            }
            results.append(scaled)

    out_path = out_dir / f"{model_name}_unaries_extreme.extxyz"
    write(out_path, results)
    return out_path
