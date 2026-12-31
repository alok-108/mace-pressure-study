"""Run GPAW r2SCAN single-point verification on exact open MatPES VASP r2SCAN geometries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from ase.io import read
from ase.units import GPa
from gpaw import GPAW, PW, FermiDirac
from gpaw.mpi import world


def choose_kpts(cell_lengths: np.ndarray, kspacing: float = 0.28) -> tuple[int, int, int]:
    # Match MatPES/MP VASP r2SCAN KSPACING (~0.25-0.30 A^-1) for displaced cells
    ks = [max(4, min(8, int(np.ceil(2.0 * np.pi / (L * kspacing))))) for L in cell_lengths]
    return tuple(ks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="*", default=None)
    parser.add_argument("--ecut", type=float, default=700.0)
    args = parser.parse_args()

    manifest = json.loads((args.in_dir / "manifest.json").read_text(encoding="utf-8"))
    sel = set(args.indices) if args.indices is not None else set(range(len(manifest)))

    for idx, item in enumerate(manifest):
        if idx not in sel:
            continue
        stem = f"{item['formula']}__{item['matpes_id']}"
        out_json = args.in_dir / f"{stem}__gpaw.json"
        if out_json.exists():
            continue
        atoms = read(args.in_dir / f"{stem}.extxyz")
        kpts = choose_kpts(atoms.cell.lengths())

        # PBE warmstart -> r2SCAN
        atoms.calc = GPAW(
            mode=PW(args.ecut),
            xc="PBE",
            spinpol=False,
            nbands=-10,
            kpts={"size": kpts, "gamma": True},
            occupations=FermiDirac(0.05),
            convergence={"density": 1e-6, "eigenstates": 1e-8},
            txt=None,
        )
        _ = atoms.get_potential_energy()
        atoms.calc = atoms.calc.new(xc="MGGA_X_R2SCAN+MGGA_C_R2SCAN", txt=None)
        e_r2 = float(atoms.get_potential_energy())
        f_r2 = atoms.get_forces()
        s_r2 = atoms.get_stress(voigt=True)
        p_gpa = float(-np.mean(s_r2[:3]) / GPa)
        f_vasp = np.asarray(item["vasp_forces_eV_A"], dtype=float)
        f_rmse = float(np.sqrt(np.mean((f_r2 - f_vasp) ** 2)))
        dp = float(p_gpa - item["p_vasp_r2scan_gpa"])

        rec = {
            **item,
            "ecut_eV": args.ecut,
            "kpts": list(kpts),
            "gpaw_energy_eV": e_r2,
            "p_gpaw_r2scan_gpa": round(p_gpa, 4),
            "dp_gpaw_minus_vasp_gpa": round(dp, 4),
            "force_rmse_gpaw_vs_vasp_ev_a": round(f_rmse, 4),
            "gpaw_forces_eV_A": f_r2.tolist(),
        }
        if world.rank == 0:
            out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"[VASP-XCHK] {item['formula']:5s} ({item['matpes_id']}) | "
                f"P_VASP={item['p_vasp_r2scan_gpa']:+7.2f} P_GPAW={p_gpa:+7.2f} dP={dp:+6.2f} GPa | F_rmse={f_rmse:.4f}",
                flush=True,
            )
        world.barrier()

    if world.rank == 0:
        print("MATPES_VASP_GPAW_DONE", flush=True)


if __name__ == "__main__":
    main()
