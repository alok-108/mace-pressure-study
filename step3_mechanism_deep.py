"""Step 3 Deep Mechanistic Probe: Why mh-0 fails when mh-1 doesn't (and where mh-1 blows up)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read as ase_read
from ase.neighborlist import neighbor_list
from ase.units import GPa
from mace.calculators import mace_mp

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs" / "step3_mechanism"
OUT_DIR.mkdir(parents=True, exist_ok=True)
XSF_DIR = ROOT / "acwf_unaries"
DFT_DIR = ROOT / "dft_pilot_gpaw"

PROBE_CRYSTALS = [
    "Al-FCC",
    "Al-BCC",
    "Cu-FCC",
    "W-BCC",
    "Si-Diamond",
    "Mn-FCC",
    "Mn-BCC",
    "Sm-SC",
    "Pr-SC",
    "Nd-BCC",
    "S-FCC",
]


def probe_crystal(calc, sname: str, v_frac: float) -> dict:
    atoms = ase_read(XSF_DIR / f"{sname}.xsf")
    atoms.set_cell(atoms.cell * (v_frac ** (1.0 / 3.0)), scale_atoms=True)
    model = calc.models[0]
    head_name = getattr(calc, "head", None)
    heads = list(getattr(model, "heads", ["Default"]) or ["Default"])
    head_idx = heads.index(head_name) if head_name in heads else 0

    captured = {}
    hooks = []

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

    atoms.calc = calc
    e_tot = float(atoms.get_potential_energy())
    p_tot = float(-atoms.get_stress()[:3].mean() / GPa)
    for h in hooks:
        h.remove()

    scale = float(model.scale_shift.scale[head_idx].detach()) if hasattr(model, "scale_shift") else 1.0
    _, _, d = neighbor_list("ijd", atoms, cutoff=float(model.r_max))
    n_at = len(atoms)
    return {
        "r_min_ang": float(np.min(d)) if len(d) else np.nan,
        "E_per_atom_eV": e_tot / n_at,
        "P_GPa": p_tot,
        "ZBL_per_atom_eV": captured.get("E_pair_ZBL_eV", 0.0) / n_at,
        "RO0_per_atom_eV": captured.get("ro_0_raw", 0.0) * scale / n_at,
        "RO1_per_atom_eV": captured.get("ro_1_raw", 0.0) * scale / n_at,
    }


def main() -> None:
    specs = [
        ("mace-matpes-r2scan-0", None, "mace-matpes-r2scan-0"),
        ("mh-0", "matpes_r2scan", "mh-0__matpes_r2scan"),
        ("mh-1", "matpes_r2scan", "mh-1__matpes_r2scan"),
        ("mh-0", "omat_pbe", "mh-0__omat_pbe"),
        ("mh-1", "omat_pbe", "mh-1__omat_pbe"),
    ]
    arch_info = {}
    rows = []

    for mkey, head, label in specs:
        kwargs = {"model": mkey, "device": "cpu", "default_dtype": "float64"}
        if head:
            kwargs["head"] = head
        calc = mace_mp(**kwargs)
        model = calc.models[0]
        arch_info[label] = {
            "total_params": int(sum(p.numel() for p in model.parameters())),
            "r_max": float(model.r_max),
            "pair_repulsion": bool(getattr(model, "pair_repulsion", False)),
            "radial_embedding_trainable": int(sum(p.numel() for p in model.radial_embedding.parameters() if p.requires_grad)),
            "interactions_0_out": str(getattr(model.interactions[0], "node_feats_out_irreps", "")),
            "readout_0_type": type(model.readouts[0]).__name__,
            "readout_1_type": type(model.readouts[1]).__name__,
        }
        print(f"Probing {label}...", flush=True)
        for sname in PROBE_CRYSTALS:
            p10 = probe_crystal(calc, sname, 1.00)
            p07 = probe_crystal(calc, sname, 0.70)
            rows.append(
                {
                    "model": label,
                    "structure": sname,
                    "r_min_070": round(p07["r_min_ang"], 4),
                    "P_100_GPa": round(p10["P_GPa"], 2),
                    "P_070_GPa": round(p07["P_GPa"], 2),
                    "dE_070_100": round(p07["E_per_atom_eV"] - p10["E_per_atom_eV"], 4),
                    "dZBL_070_100": round(p07["ZBL_per_atom_eV"] - p10["ZBL_per_atom_eV"], 4),
                    "dRO0_070_100": round(p07["RO0_per_atom_eV"] - p10["RO0_per_atom_eV"], 4),
                    "dRO1_070_100": round(p07["RO1_per_atom_eV"] - p10["RO1_per_atom_eV"], 4),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "layer_decomposition_11crystals.csv", index=False)
    (OUT_DIR / "arch_metadata.json").write_text(json.dumps(arch_info, indent=2), encoding="utf-8")

    # Summary print for r2SCAN comparison
    r2_df = df[df["model"].isin(["mace-matpes-r2scan-0", "mh-0__matpes_r2scan", "mh-1__matpes_r2scan"])]
    print("\n=== MECHANISTIC DELTA (0.70 V0 minus 1.00 V0, eV/atom) ===")
    print(r2_df.to_string(index=False))

    # Plot dRO0 vs dRO1 + dZBL for mh-0 vs mh-1 across key crystals
    plot_crystals = ["Al-FCC", "Al-BCC", "Cu-FCC", "Si-Diamond", "Mn-FCC", "Pr-SC", "Nd-BCC", "Sm-SC", "S-FCC"]
    sub0 = df[(df["model"] == "mh-0__matpes_r2scan") & (df["structure"].isin(plot_crystals))].set_index("structure").loc[plot_crystals]
    sub1 = df[(df["model"] == "mh-1__matpes_r2scan") & (df["structure"].isin(plot_crystals))].set_index("structure").loc[plot_crystals]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    x = np.arange(len(plot_crystals))
    w = 0.28
    axes[0].bar(x - w, sub0["dRO0_070_100"], width=w, label="dRO0 (linear)")
    axes[0].bar(x, sub0["dRO1_070_100"], width=w, label="dRO1 (nonlinear)")
    axes[0].bar(x + w, sub0["dZBL_070_100"], width=w, label="dZBL (pair rep.)")
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_xticks(x, plot_crystals, rotation=32, ha="right", fontsize=8.5)
    axes[0].set_ylim(-6, 6)
    axes[0].set_ylabel("Energy shift (0.70 - 1.00 V0, eV/atom)")
    axes[0].set_title("mh-0 (matpes_r2scan): dRO1 drops negative, dZBL=0")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, sub1["dRO0_070_100"].clip(-6, 12), width=w, label="dRO0 (linear)")
    axes[1].bar(x, sub1["dRO1_070_100"].clip(-6, 12), width=w, label="dRO1 (nonlinear)")
    axes[1].bar(x + w, sub1["dZBL_070_100"].clip(-6, 12), width=w, label="dZBL (pair rep.)")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_xticks(x, plot_crystals, rotation=32, ha="right", fontsize=8.5)
    axes[1].set_ylim(-6, 12)
    axes[1].set_ylabel("Energy shift (0.70 - 1.00 V0, eV/atom, clipped at 12)")
    axes[1].set_title("mh-1 (matpes_r2scan): stiff dRO0, blowup in Sm-SC/S-FCC")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Why mh-0 Collapses Under Compression While mh-1 Mostly Doesn't (ZBL = 0 across covalent radii)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mh0_vs_mh1_deep_mechanism.png")
    plt.close(fig)
    print("\nSaved figure to", OUT_DIR / "mh0_vs_mh1_deep_mechanism.png")


if __name__ == "__main__":
    main()
