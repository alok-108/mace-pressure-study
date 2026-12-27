"""Fast batched screen of ACWF unaries (0.7-1.3 V0) across MACE r2SCAN models."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from urllib.request import urlretrieve

from ase.data import chemical_symbols
from ase.io import read
from ase.units import GPa
from mace.calculators import mace_mp
from mace.data import AtomicData, config_from_atoms
from mace.tools import torch_geometric
import numpy as np
import torch

ROOT = Path(__file__).parent
XSF_DIR = ROOT / "acwf_unaries"
OUT_DIR = ROOT / "outputs"
XSF_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ACWF_COMMIT = "8eb1e9a35b512780c4462ceb8f3db815096c25cf"
BASE_RAW = (
    f"https://raw.githubusercontent.com/aiidateam/acwf-verification-scripts/"
    f"{ACWF_COMMIT}/0-preliminary-do-not-run/unaries/xsfs-unaries-verification-PBE-v1"
)
PHASES = ("BCC", "FCC", "SC", "Diamond")
V_FRACS = (0.70, 0.80, 0.90, 0.95, 1.00, 1.10, 1.30)

MODELS_TO_SCREEN = [
    ("mace-matpes-r2scan-0", None),
    ("mh-0", "matpes_r2scan"),
    ("mh-1", "matpes_r2scan"),
]


def ensure_acwf_unaries(max_z: int = 96) -> list[Path]:
    tasks = []
    paths = []
    for z in range(1, max_z + 1):
        sym = chemical_symbols[z]
        for phase in PHASES:
            fname = f"{sym}-{phase}.xsf"
            dest = XSF_DIR / fname
            paths.append(dest)
            if not dest.exists():
                tasks.append((f"{BASE_RAW}/{fname}", dest))
    if tasks:
        print(f"Downloading {len(tasks)} ACWF unary XSF files...", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda pair: urlretrieve(pair[0], pair[1]), tasks))
    return sorted(p for p in paths if p.exists())


def eval_batched(calc, records_meta, atoms_list, batch_size: int = 64):
    model = calc.models[0]
    heads = list(getattr(model, "heads", ["Default"]) or ["Default"])
    head_name = getattr(calc, "head", None) or heads[0]
    data_list = []
    for meta, at in zip(records_meta, atoms_list):
        cfg = config_from_atoms(at, head_name=head_name)
        data = AtomicData.from_config(
            cfg,
            z_table=calc.z_table,
            cutoff=float(calc.r_max),
            heads=heads,
        )
        data_list.append(data)

    loader = torch_geometric.dataloader.DataLoader(data_list, batch_size=batch_size, shuffle=False)
    energies = []
    pressures = []
    for batch in loader:
        bdict = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in batch.to_dict().items()}
        out = model(bdict, compute_stress=True, compute_force=False, training=False)
        e = out["energy"].detach().cpu().numpy()
        s = out["stress"].detach().cpu().numpy()  # (B, 3, 3) eV/A^3
        p = -np.trace(s, axis1=1, axis2=2) / 3.0 / GPa
        energies.extend(e.tolist())
        pressures.extend(p.tolist())

    out_rows = []
    for meta, e_tot, p_gpa in zip(records_meta, energies, pressures):
        row = dict(meta)
        row["energy_per_atom_eV"] = e_tot / meta["n_atoms"]
        row["pressure_GPa"] = p_gpa
        out_rows.append(row)
    return out_rows


def main() -> None:
    xsf_files = ensure_acwf_unaries(96)
    print(f"Loaded {len(xsf_files)} ACWF unary XSF paths", flush=True)
    base_structs = []
    for xsf in xsf_files:
        at = read(xsf)
        base_structs.append((xsf.stem, int(at.numbers[0]), len(at), at))

    all_rows = []
    anomalies = []

    for model_key, head in MODELS_TO_SCREEN:
        label = f"{model_key}__{head or 'default'}"
        print(f"\nRunning {label}...", flush=True)
        kwargs = {"model": model_key, "device": "cpu", "default_dtype": "float64"}
        if head is not None:
            kwargs["head"] = head
        calc = mace_mp(**kwargs)
        supported_z = set(int(z) for z in calc.models[0].atomic_numbers.tolist())

        metas = []
        atoms_list = []
        for name, z0, n_at, at0 in base_structs:
            if z0 not in supported_z:
                continue
            cell0 = at0.cell.copy()
            for vf in V_FRACS:
                a = at0.copy()
                a.set_cell(cell0 * (vf ** (1.0 / 3.0)), scale_atoms=True)
                metas.append(
                    {
                        "structure": name,
                        "element": chemical_symbols[z0],
                        "Z": z0,
                        "phase": name.split("-")[1],
                        "n_atoms": n_at,
                        "model": label,
                        "v_frac": vf,
                    }
                )
                atoms_list.append(a)

        model_rows = eval_batched(calc, metas, atoms_list, batch_size=64)
        all_rows.extend(model_rows)

        # Group by structure to find anomalies
        by_struct = {}
        for r in model_rows:
            by_struct.setdefault(r["structure"], []).append(r)

        comp_len = sum(1 for vf in V_FRACS if vf <= 1.00)
        for name, srows in by_struct.items():
            srows.sort(key=lambda r: r["v_frac"])
            p_arr = [r["pressure_GPa"] for r in srows]
            p_comp = np.array(p_arr[:comp_len])
            # As V increases (0.70 -> 1.00), physical P strictly decreases -> np.diff < 0
            has_turning_point = bool(np.any(np.diff(p_comp) >= 0))
            inv_07 = bool(p_arr[0] < p_arr[comp_len - 1])
            neg_07 = bool(p_arr[0] < 0.0)
            if has_turning_point or inv_07 or neg_07:
                anomalies.append(
                    {
                        "structure": name,
                        "element": srows[0]["element"],
                        "Z": srows[0]["Z"],
                        "phase": srows[0]["phase"],
                        "model": label,
                        "P_0.70": round(p_arr[0], 3),
                        "P_0.80": round(p_arr[1], 3),
                        "P_0.90": round(p_arr[2], 3),
                        "P_1.00": round(p_arr[4], 3),
                        "turning_point": has_turning_point,
                        "inverted_vs_Vref": inv_07,
                        "negative_at_070": neg_07,
                    }
                )
        print(f"  Done {label}: {len(by_struct)} structures evaluated.", flush=True)

    with open(OUT_DIR / "acwf_unary_screen.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with open(OUT_DIR / "acwf_unary_anomalies.json", "w", encoding="utf-8") as f:
        json.dump(anomalies, f, indent=2)

    counts = Counter(a["model"] for a in anomalies)
    neg_counts = Counter(a["model"] for a in anomalies if a["negative_at_070"])
    print("\n=== SUMMARY ACROSS SUPPORTED ACWF UNARIES ===", flush=True)
    for model_key, head in MODELS_TO_SCREEN:
        label = f"{model_key}__{head or 'default'}"
        print(f"  {label}: non-monotonic/abnormal={counts[label]}, negative P at 0.70 V_ref={neg_counts[label]}", flush=True)

    # Top worst failures for mh-0
    mh0_bad = sorted([a for a in anomalies if a["model"] == "mh-0__matpes_r2scan"], key=lambda x: x["P_0.70"])
    print("\nWorst 15 mh-0__matpes_r2scan compression collapses (at 0.70 V_ref):", flush=True)
    for x in mh0_bad[:15]:
        print(f"  {x['structure']:14s} P(0.70)={x['P_0.70']:+9.2f} P(0.80)={x['P_0.80']:+8.2f} P(0.90)={x['P_0.90']:+7.2f} P(1.00)={x['P_1.00']:+7.2f}", flush=True)


if __name__ == "__main__":
    main()
