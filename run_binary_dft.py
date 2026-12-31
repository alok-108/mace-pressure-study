"""Run GPAW PBE and PBE-warmstarted r2SCAN EOS calculations for binaries & oxides."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from gpaw.mpi import world

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gpaw_pilot import run_point

V_GRID = (0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xsf-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--structures", nargs="+", required=True)
    parser.add_argument("--ecut", type=float, default=700.0)
    parser.add_argument("--kpts", type=int, nargs=3, default=[8, 8, 8])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kpts = tuple(int(k) for k in args.kpts)
    for s in args.structures:
        xsf = args.xsf_dir / f"{s}.xsf"
        for xc in ("PBE", "MGGA_X_R2SCAN+MGGA_C_R2SCAN"):
            warm = "R2SCAN" in xc
            for vf in V_GRID:
                try:
                    rec = run_point(
                        xsf, xc, vf, args.ecut, kpts, args.out_dir,
                        nbands=-10, spinpol=False, pbe_warmstart=warm,
                    )
                except Exception as exc:
                    world.barrier()
                    if world.rank == 0:
                        print(f"[BIN-RETRY] {s} {xc} v={vf:.2f}: {type(exc).__name__}", flush=True)
                    rec = run_point(
                        xsf, xc, vf, args.ecut, kpts, args.out_dir,
                        nbands=-10, spinpol=False, pbe_warmstart=not warm,
                    )
                if world.rank == 0:
                    print(
                        f"[BIN] {s:5s} {rec['xc_tag']:6s} v={vf:.2f} | P={rec['pressure_GPa']:+7.2f}",
                        flush=True,
                    )
    if world.rank == 0:
        print("BIN_BATCH_DONE", flush=True)


if __name__ == "__main__":
    main()
