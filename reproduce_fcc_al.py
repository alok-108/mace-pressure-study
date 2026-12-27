"""Reproduce ACEsuit/mace-foundations#87 (fcc Al) across 0.70-1.30 V0 and inspect mh-0 vs mh-1."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ase.build import bulk
from ase.units import GPa
from mace.calculators import mace_mp
import numpy as np
from scipy.optimize import brentq

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V_FRACS = sorted(
    set(
        [round(x, 2) for x in np.linspace(0.70, 1.30, 13)]
        + [0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.98, 1.00]
    )
)

CANDIDATES = [
    ("mace-matpes-r2scan-0", None),
    ("mh-0", "matpes_r2scan"),
    ("mh-1", "matpes_r2scan"),
    ("mace-matpes-pbe-0", None),
    ("mh-0", "omat_pbe"),
    ("mh-1", "omat_pbe"),
    ("mh-0", "mp_pbe_refit_add"),
    ("mh-1", "mp_pbe_refit_add"),
]


def inspect_model_meta(label: str, calc) -> dict:
    model = calc.models[0]
    rad = getattr(model, "radial_embedding", None)
    bessel = getattr(rad, "bessel_fn", None) if rad is not None else None
    cutoff = getattr(rad, "cutoff_fn", None) if rad is not None else None
    dist_xfm = getattr(rad, "distance_transform", None) if rad is not None else None
    pr = getattr(model, "pair_repulsion", False)
    meta = {
        "label": label,
        "model_class": type(model).__name__,
        "heads": list(getattr(model, "heads", []) or []),
        "r_max": float(model.r_max),
        "num_interactions": int(model.num_interactions),
        "num_elements": int(len(model.atomic_numbers)),
        "pair_repulsion": bool(pr),
        "pair_repulsion_fn": type(getattr(model, "pair_repulsion_fn", None)).__name__,
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "hidden_irreps": str(getattr(model.products[0].linear, "irreps_out", "")) if hasattr(model, "products") else "",
        "radial_bessel": type(bessel).__name__ if bessel is not None else None,
        "radial_cutoff": type(cutoff).__name__ if cutoff is not None else None,
        "distance_transform": type(dist_xfm).__name__ if dist_xfm is not None else None,
        "readout_types": [type(r).__name__ for r in getattr(model, "readouts", [])],
        "atomic_inter_scale": float(model.scale_shift.scale.mean()) if hasattr(model, "scale_shift") else None,
    }
    return meta


def main() -> None:
    rows = []
    meta_list = []

    for model_key, requested_head in CANDIDATES:
        label = f"{model_key}__{requested_head or 'default'}"
        try:
            kwargs = {"model": model_key, "device": "cpu", "default_dtype": "float64"}
            if requested_head is not None:
                kwargs["head"] = requested_head
            calc = mace_mp(**kwargs)
            meta_list.append(inspect_model_meta(label, calc))
        except Exception as exc:
            print(f"[ERR] loading {label}: {exc}")
            continue

        def pressure(a: float) -> float:
            atoms = bulk("Al", "fcc", a=a)
            atoms.calc = calc
            return float(-atoms.get_stress()[:3].mean() / GPa)

        # Pick highest-lattice sign-change bracket near ambient Al (~3.95-4.20 A)
        a_grid = np.linspace(4.20, 3.85, 36)
        p_grid = [pressure(float(a)) for a in a_grid]
        a0 = None
        for idx in range(len(a_grid) - 1):
            if p_grid[idx] <= 0.0 <= p_grid[idx + 1]:
                a0 = brentq(pressure, float(a_grid[idx + 1]), float(a_grid[idx]))
                break
        if a0 is None:
            print(f"[SKIP] {label}: could not find equilibrium a0 in [3.85, 4.20]; p_grid range=({min(p_grid):.2f}, {max(p_grid):.2f})")
            continue
        e_atoms = bulk("Al", "fcc", a=a0)
        e_atoms.calc = calc
        e0 = float(e_atoms.get_potential_energy())
        v0 = float(e_atoms.get_volume())

        print(f"\n=== {label} | a0={a0:.6f} A | V0={v0:.4f} A^3 | E0={e0:.6f} eV ===")
        for vf in V_FRACS:
            atoms = bulk("Al", "fcc", a=a0 * (vf ** (1.0 / 3.0)))
            atoms.calc = calc
            e = float(atoms.get_potential_energy())
            p = float(-atoms.get_stress()[:3].mean() / GPa)
            v = float(atoms.get_volume())
            rows.append(
                {
                    "model": label,
                    "v_frac": vf,
                    "a_ang": round(a0 * (vf ** (1.0 / 3.0)), 6),
                    "vol_ang3": v,
                    "energy_eV": e,
                    "delta_e_eV": e - e0,
                    "pressure_GPa": p,
                }
            )
            if vf in (0.70, 0.80, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.98, 1.00, 1.10, 1.20, 1.30):
                print(f"  V/V0={vf:4.2f} | P={p:8.3f} GPa | dE={e - e0:+.5f} eV")

    with open(OUT_DIR / "fcc_al_scan.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(OUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta_list, f, indent=2)

    print("\nSaved:", OUT_DIR / "fcc_al_scan.csv", "and", OUT_DIR / "model_metadata.json")


if __name__ == "__main__":
    main()
