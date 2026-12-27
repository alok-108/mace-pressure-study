"""Compare mh-0 vs mh-1 architecture, ZBL pair repulsion, and layer-wise E/P on fcc Al."""

from __future__ import annotations

import json
from pathlib import Path

from ase.build import bulk
from ase.neighborlist import neighbor_list
from ase.units import GPa
from mace.calculators import mace_mp
import numpy as np

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def layer_breakdown(calc, atoms):
    model = calc.models[0]
    head_name = getattr(calc, "head", None)
    heads = list(getattr(model, "heads", ["Default"]) or ["Default"])
    head_idx = heads.index(head_name) if head_name in heads else 0

    captured = {}
    hooks = []

    if hasattr(model, "atomic_energies_fn"):
        def e0_hook(_mod, _inp, output):
            val = output[:, head_idx].sum() if output.ndim == 2 and output.shape[1] > 1 else output.sum()
            captured["E0_eV"] = float(val.detach())
        hooks.append(model.atomic_energies_fn.register_forward_hook(e0_hook))

    if getattr(model, "pair_repulsion", False) and hasattr(model, "pair_repulsion_fn"):
        def zbl_hook(_mod, _inp, output):
            captured["E_pair_ZBL_eV"] = float(output.sum().detach())
        hooks.append(model.pair_repulsion_fn.register_forward_hook(zbl_hook))

    for i, ro in enumerate(getattr(model, "readouts", [])):
        def make_ro_hook(idx):
            def fn(_mod, _inp, output):
                val = output[:, head_idx].sum() if output.ndim == 2 and output.shape[1] > 1 else output.sum()
                captured[f"ro_{idx}_raw"] = float(val.detach())
            return fn
        hooks.append(ro.register_forward_hook(make_ro_hook(i)))

    atoms = atoms.copy()
    atoms.calc = calc
    e_tot = float(atoms.get_potential_energy())
    p_tot = float(-atoms.get_stress()[:3].mean() / GPa)
    for h in hooks:
        h.remove()

    scale = float(model.scale_shift.scale[head_idx].detach()) if hasattr(model, "scale_shift") else 1.0
    shift = float(model.scale_shift.shift[head_idx].detach()) if hasattr(model, "scale_shift") else 0.0
    _, _, d = neighbor_list("ijd", atoms, cutoff=float(model.r_max))

    return {
        "r_min_ang": float(np.min(d)),
        "n_edges": int(len(d)),
        "E_total_eV": e_tot,
        "P_total_GPa": p_tot,
        "E0_eV": captured.get("E0_eV", 0.0),
        "E_pair_ZBL_eV": captured.get("E_pair_ZBL_eV", 0.0),
        "scale": scale,
        "shift": shift,
        "readout_0_scaled": captured.get("ro_0_raw", 0.0) * scale,
        "readout_1_scaled": captured.get("ro_1_raw", 0.0) * scale,
    }


def main():
    report = {}
    for model_key, head in [
        ("mace-matpes-r2scan-0", None),
        ("mh-0", "matpes_r2scan"),
        ("mh-1", "matpes_r2scan"),
    ]:
        label = f"{model_key}__{head or 'default'}"
        kwargs = {"model": model_key, "device": "cpu", "default_dtype": "float64"}
        if head:
            kwargs["head"] = head
        calc = mace_mp(**kwargs)
        model = calc.models[0]

        blocks = {}
        for name, mod in model.named_children():
            blocks[name] = {
                "type": type(mod).__name__,
                "params": int(sum(p.numel() for p in mod.parameters())),
            }

        a_eq = 4.00
        scans = []
        for vf in (0.70, 0.80, 0.88, 0.92, 0.96, 1.00, 1.10, 1.30):
            atoms = bulk("Al", "fcc", a=a_eq * (vf ** (1.0 / 3.0)))
            bd = layer_breakdown(calc, atoms)
            bd["v_frac"] = vf
            scans.append(bd)

        report[label] = {"blocks": blocks, "fcc_al_breakdown": scans}

    (OUT_DIR / "mh0_vs_mh1_mechanistic.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved mechanistic breakdown to", OUT_DIR / "mh0_vs_mh1_mechanistic.json")
    for label, data in report.items():
        print(f"\n=== {label} ===")
        print("Blocks:", {k: (v["type"], v["params"]) for k, v in data["blocks"].items()})
        for row in data["fcc_al_breakdown"]:
            print(
                f"  v={row['v_frac']:.2f} r_min={row['r_min_ang']:.3f}A | "
                f"E={row['E_total_eV']:+.4f} P={row['P_total_GPa']:+7.2f} GPa | "
                f"ZBL={row['E_pair_ZBL_eV']:+.4f} RO0={row['readout_0_scaled']:+.4f} RO1={row['readout_1_scaled']:+.4f}"
            )


if __name__ == "__main__":
    main()
