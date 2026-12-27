"""Export completed GPAW DFT JSON points into ml-peg extreme_eos_reference.json schema."""

from __future__ import annotations

import json
from pathlib import Path


def build_reference(dft_dir: Path, out_file: Path) -> dict[str, dict[str, dict]]:
    ref: dict[str, dict[str, dict]] = {"PBE": {}, "R2SCAN": {}}
    by_xc_struct: dict[tuple[str, str], list[dict]] = {}

    for jf in sorted(dft_dir.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        xc_tag = rec["xc_tag"]
        if xc_tag not in ref:
            continue
        by_xc_struct.setdefault((xc_tag, rec["structure"]), []).append(rec)

    for (xc_tag, sname), recs in sorted(by_xc_struct.items()):
        recs.sort(key=lambda r: r["v_frac"])
        ref[xc_tag][sname] = {
            "v_fracs": [float(r["v_frac"]) for r in recs],
            "pressures_gpa": [float(r["pressure_GPa"]) for r in recs],
            "energies_per_atom_ev": [float(r["energy_per_atom_eV"]) for r in recs],
            "ecut_ev": float(recs[0]["ecut_eV"]),
            "kpts": recs[0]["kpts"],
        }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return ref


if __name__ == "__main__":
    root = Path(__file__).parent
    out = root / "outputs" / "extreme_eos_reference.json"
    data = build_reference(root / "dft_pilot_gpaw", out)
    print(
        f"Exported PBE structs={len(data['PBE'])}, R2SCAN structs={len(data['R2SCAN'])} -> {out}"
    )
