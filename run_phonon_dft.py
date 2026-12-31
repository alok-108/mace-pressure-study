"""Run GPAW PBE forces on phonopy 2x2x2 supercell displacements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read
from gpaw import GPAW, PW, FermiDirac
from gpaw.mpi import world


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ph-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="*", default=None)
    parser.add_argument("--ecut", type=float, default=600.0)
    parser.add_argument("--kpts", type=int, nargs=3, default=[6, 6, 6])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.ph_dir / "manifest.json").read_text(encoding="utf-8"))
    selected = set(args.indices) if args.indices else set(range(len(manifest)))
    kpts = tuple(int(k) for k in args.kpts)

    for idx, item in enumerate(manifest):
        if idx not in selected:
            continue
        stem = Path(item["xsf"]).stem
        out_file = args.out_dir / f"{stem}__PBE.json"
        if out_file.exists():
            continue
        atoms = read(args.ph_dir / item["xsf"])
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
        e = float(atoms.get_potential_energy())
        forces = atoms.get_forces().tolist()
        rec = {
            **item,
            "ecut_eV": args.ecut,
            "kpts": list(kpts),
            "energy_eV": e,
            "forces_eV_A": forces,
        }
        if world.rank == 0:
            out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            fmax = max(abs(x) for row in forces for x in row)
            print(f"[PH-DFT] {stem} | E={e:.4f} eV fmax={fmax:.4f} eV/A", flush=True)
        world.barrier()

    if world.rank == 0:
        print("PHONON_DFT_DONE", flush=True)


if __name__ == "__main__":
    main()
