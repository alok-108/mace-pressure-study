"""Local WSL GPAW CPU DFT pilot: ACWF cross-validation (0.94-1.06 V0) + 0.70-1.30 V0 PBE/r2SCAN."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from ase.io import read
from ase.units import GPa
from gpaw import GPAW, PW, FermiDirac
from gpaw.mpi import world

if "GPAW_SETUP_PATH" not in os.environ:
    dirs = sorted(glob.glob("/opt/gpaw-setups/gpaw-setups-*"))
    if dirs:
        os.environ["GPAW_SETUP_PATH"] = dirs[-1]


def fit_bm(volumes: np.ndarray, energies: np.ndarray) -> dict[str, float] | None:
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


def _build_pbe_warmstarted_r2scan(
    atoms,
    xc: str,
    ecut: float,
    kpts: tuple[int, int, int],
    nbands: int = -10,
    spinpol: bool = False,
) -> GPAW:
    """Converge PBE first and transfer smooth density + wavefunctions into r2SCAN."""
    from gpaw.dft import Parameters
    from gpaw.new.ase_interface import ASECalculator
    from gpaw.new.calculation import DFT
    from gpaw.new.logger import Logger

    calc_pbe = GPAW(
        mode=PW(ecut),
        xc="PBE",
        spinpol=spinpol,
        nbands=nbands,
        kpts={"size": kpts, "gamma": True},
        occupations=FermiDirac(0.05),
        eigensolver="davidson",
        convergence={"density": 1e-6},
        txt=None,
    )
    atoms.calc = calc_pbe
    atoms.get_potential_energy()

    old_params = calc_pbe.params.todict()
    old_params.pop("h", None)
    r2_kwargs = {
        **old_params,
        "xc": xc,
        "gpts": calc_pbe.dft.density.nt_sR.desc.size,
        "eigensolver": "davidson",
        "mixer": {"backend": "pulay", "beta": 0.08, "nmaxold": 5, "weight": 50.0},
        "maxiter": 333,
    }
    params = Parameters(**r2_kwargs)
    log = Logger(None, calc_pbe.comm)
    builder = params.dft_component_builder(atoms, log=log)
    dft0 = calc_pbe.dft
    kbcomm1 = dft0.ibzwfs.kpt_band_comm
    kbcomm2 = builder.communicators["D"]
    density = dft0.density.redist(
        builder.grid,
        builder.interpolation_desc,
        builder.atomdist,
        dft0.pot_calc.domain_complementary_comm,
        builder.communicators["X"],
    )
    pot_calc = builder.create_potential_calculator()
    potential = dft0.potential.redist(builder.wf_grid, builder.wf_atomdist, kbcomm1, kbcomm2)
    scf_loop = builder.create_scf_loop()
    dft_r2 = DFT.from_components(
        atoms,
        dft0.ibzwfs,
        density,
        potential,
        builder.setups,
        scf_loop,
        pot_calc,
        log,
        params=params,
        energies=dft0.energies,
    )
    return ASECalculator(params, log=log, dft=dft_r2, atoms=atoms)


def run_point(
    xsf_path: Path,
    xc: str,
    v_frac: float,
    ecut: float,
    kpts: tuple[int, int, int],
    out_dir: Path,
    pbe_warmstart: bool = False,
    nbands: int = -10,
    spinpol: bool = False,
    magmom: float = 3.0,
    overwrite: bool = False,
) -> dict:
    xc_tag = "R2SCAN" if "R2SCAN" in xc else xc
    out_file = out_dir / f"{xsf_path.stem}__{xc_tag}__v{v_frac:.2f}.json"
    if out_file.exists() and not overwrite:
        return json.loads(out_file.read_text(encoding="utf-8"))

    atoms = read(xsf_path)
    atoms.set_cell(atoms.cell * (v_frac ** (1.0 / 3.0)), scale_atoms=True)
    if spinpol:
        atoms.set_initial_magnetic_moments([float(magmom)] * len(atoms))
    if pbe_warmstart and xc_tag == "R2SCAN":
        calc = _build_pbe_warmstarted_r2scan(
            atoms, xc, ecut, kpts, nbands=nbands, spinpol=spinpol
        )
    else:
        calc = GPAW(
            mode=PW(ecut),
            xc=xc,
            spinpol=spinpol,
            nbands=nbands,
            kpts={"size": kpts, "gamma": True},
            occupations=FermiDirac(0.05),
            convergence={"density": 1e-6},
            txt=None,
        )
    atoms.calc = calc
    e = float(atoms.get_potential_energy())
    forces = atoms.get_forces().tolist()
    stress_voigt = atoms.get_stress(voigt=True).tolist()
    p_gpa = float(-np.mean(stress_voigt[:3]) / GPa)
    mag_total = float(atoms.calc.get_magnetic_moment()) if spinpol else 0.0
    rec = {
        "structure": xsf_path.stem,
        "xc": xc,
        "xc_tag": xc_tag,
        "v_frac": float(v_frac),
        "volume_ang3": float(atoms.get_volume()),
        "vol_per_atom_ang3": float(atoms.get_volume() / len(atoms)),
        "energy_eV": e,
        "energy_per_atom_eV": e / len(atoms),
        "pressure_GPa": p_gpa,
        "stress_voigt_eV_A3": stress_voigt,
        "forces_eV_A": forces,
        "ecut_eV": ecut,
        "kpts": list(kpts),
        "nbands": int(atoms.calc.get_number_of_bands()),
        "spin_polarized": bool(spinpol),
        "magnetic_moment_uB": mag_total,
    }
    if world.rank == 0:
        out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    world.barrier()
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--structs", nargs="+", default=None)
    parser.add_argument("--all-solids", action="store_true", help="Select solid ACWF unaries (Z<=88, excluding noble/diatomic gases)")
    parser.add_argument("--v-grid", choices=["full", "compact"], default="full")
    parser.add_argument("--shard", type=str, default="0/1", help="0-based k/N shard, e.g. 0/2 on Colab and 1/2 on WSL")
    parser.add_argument("--ecut", type=float, default=800.0)
    parser.add_argument("--ecut-check", action="store_true", help="Run cutoff convergence check (600,650,700,800 eV) at 0.70 V_ref on first structure")
    parser.add_argument("--kpts", nargs=3, type=int, default=[12, 12, 12])
    parser.add_argument(
        "--xcs",
        nargs="+",
        default=["PBE", "MGGA_X_R2SCAN+MGGA_C_R2SCAN"],
    )
    parser.add_argument(
        "--pbe-warmstart",
        action="store_true",
        help="Initialize r2SCAN calculations from converged PBE wavefunctions and density.",
    )
    parser.add_argument(
        "--nbands",
        type=int,
        default=-10,
        help="Number of Kohn-Sham bands (negative adds extra empty bands; default -10).",
    )
    parser.add_argument(
        "--spinpol",
        action="store_true",
        help="Run collinear spin-polarized DFT with initial magnetic moments.",
    )
    parser.add_argument(
        "--magmom",
        type=float,
        default=3.0,
        help="Initial per-atom magnetic moment in Bohr magnetons when --spinpol is set.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite existing JSON points.",
    )
    args = parser.parse_args()

    xsf_dir = args.root / "acwf_unaries"
    out_dir = args.root / "dft_pilot_gpaw"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_file = args.root / "acwf_ref" / "results-unaries-verification-PBE-v1-AE-average.json"
    ae_ref = json.loads(ref_file.read_text(encoding="utf-8")) if ref_file.exists() else {}

    NON_SOLID_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "H", "N", "O", "F", "Cl", "Br"}
    if args.structs:
        struct_list = list(args.structs)
    elif args.all_solids:
        import gpaw_data
        from ase.data import atomic_numbers

        setup_dir = Path(gpaw_data.__file__).parent / "setups"
        avail_setups = {p.name.split(".")[0] for p in setup_dir.glob("*.PBE*")}
        struct_list = []
        for p in sorted(xsf_dir.glob("*.xsf")):
            sym = p.stem.split("-")[0]
            if atomic_numbers[sym] <= 88 and sym not in NON_SOLID_GASES and sym in avail_setups:
                struct_list.append(p.stem)
    else:
        struct_list = ["Al-FCC"]

    shard_idx_str, shard_total_str = args.shard.split("/")
    shard_idx, shard_total = int(shard_idx_str), int(shard_total_str)
    if not (0 <= shard_idx < shard_total):
        raise ValueError(f"Invalid --shard {args.shard}; expected 0 <= k < N")
    struct_list = [s for i, s in enumerate(struct_list) if i % shard_total == shard_idx]

    if args.v_grid == "compact":
        v_grid = [0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30]
    else:
        v_grid = sorted(
            set(
                [round(float(x), 2) for x in np.linspace(0.70, 1.30, 13)]
                + [round(float(x), 2) for x in np.linspace(0.94, 1.06, 7)]
            )
        )

    if args.ecut_check:
        sname = struct_list[0]
        xsf = xsf_dir / f"{sname}.xsf"
        at0 = read(xsf)
        at0.set_cell(at0.cell * (0.70 ** (1.0 / 3.0)), scale_atoms=True)
        for ec in (600.0, 650.0, 700.0, 800.0):
            for xc in args.xcs:
                at = at0.copy()
                at.calc = GPAW(
                    mode=PW(ec),
                    xc=xc,
                    kpts={"size": tuple(args.kpts), "gamma": True},
                    occupations=FermiDirac(0.05),
                    convergence={"density": 1e-6},
                    txt=None,
                )
                e = float(at.get_potential_energy()) / len(at)
                p = float(-np.trace(at.get_stress(voigt=False)) / 3.0 / GPa)
                xc_tag = "R2SCAN" if "R2SCAN" in xc else xc
                if world.rank == 0:
                    print(f"[ECUT-CHECK] {sname} {xc_tag:6s} v=0.70 ecut={ec:5.1f} eV | E/at={e:+.6f} eV | P={p:+7.3f} GPa", flush=True)
        return

    if world.rank == 0:
        print(
            f"Shard {shard_idx}/{shard_total}: {len(struct_list)} structures x {len(args.xcs)} XCs x {len(v_grid)} volumes (ecut={args.ecut} eV)",
            flush=True,
        )

    for sname in struct_list:
        xsf = xsf_dir / f"{sname}.xsf"
        for xc in args.xcs:
            recs = []
            for vf in v_grid:
                try:
                    r = run_point(
                        xsf,
                        xc,
                        vf,
                        args.ecut,
                        tuple(args.kpts),
                        out_dir,
                        pbe_warmstart=args.pbe_warmstart,
                        nbands=args.nbands,
                        spinpol=args.spinpol,
                        magmom=args.magmom,
                        overwrite=args.overwrite,
                    )
                    recs.append(r)
                    if world.rank == 0:
                        print(
                            f"{sname:10s} {r['xc_tag']:6s} v={vf:.2f} | E/at={r['energy_per_atom_eV']:+.6f} eV | P={r['pressure_GPa']:+7.2f} GPa",
                            flush=True,
                        )
                except Exception as exc:
                    if world.rank == 0:
                        print(f"[SKIP-PT] {sname} {xc} v={vf:.2f}: {type(exc).__name__}: {exc}", flush=True)
                    world.barrier()
            if not recs:
                continue

            if world.rank == 0 and xc == "PBE" and ae_ref:
                acwf_pts = [r for r in recs if 0.94 <= r["v_frac"] <= 1.06]
                bm = fit_bm(
                    np.array([r["vol_per_atom_ang3"] for r in acwf_pts]),
                    np.array([r["energy_per_atom_eV"] for r in acwf_pts]),
                )
                sym, phase = sname.split("-")
                ae_key = f"{sym}-X/{phase}"
                if bm and ae_key in ae_ref.get("BM_fit_data", {}):
                    fit = ae_ref["BM_fit_data"][ae_key]
                    n = ae_ref["num_atoms_in_sim_cell"][ae_key]
                    ae_v0 = fit["min_volume"] / n
                    ae_b0 = fit["bulk_modulus_ev_ang3"] * 160.217662
                    ae_b1 = fit["bulk_deriv"]
                    print(
                        f"\n[ACWF CHECK {sname} PBE] GPAW: V0={bm['V0']:.4f} B0={bm['B0_GPa']:.2f} GPa B1={bm['B1']:.2f} "
                        f"| AE: V0={ae_v0:.4f} B0={ae_b0:.2f} GPa B1={ae_b1:.2f} "
                        f"(dV0={100*(bm['V0']-ae_v0)/ae_v0:+.2f}%, dB0={100*(bm['B0_GPa']-ae_b0)/ae_b0:+.2f}%)\n",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
