"""Draft analysis module for ddmms/ml-peg#1119 (compression pressure error + tensile limit)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_structure_metrics(
    v_fracs: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray,
) -> dict[str, float]:
    """Compute ml-peg#1119 metrics for a single crystal curve."""
    order = np.argsort(v_fracs)
    vf = np.asarray(v_fracs, dtype=float)[order]
    pm = np.asarray(p_model, dtype=float)[order]
    pr = np.asarray(p_ref, dtype=float)[order]

    comp_mask = vf <= 0.90
    exp_mask = vf >= 1.00

    comp_mae = float(np.mean(np.abs(pm[comp_mask] - pr[comp_mask]))) if np.any(comp_mask) else float("nan")
    comp_rmse = float(np.sqrt(np.mean((pm[comp_mask] - pr[comp_mask]) ** 2))) if np.any(comp_mask) else float("nan")

    comp_side = vf <= 1.00
    dp = np.diff(pm[comp_side])
    turning_points = int(np.sum(dp > 0.0))

    if np.any(exp_mask):
        exp_vf = vf[exp_mask]
        exp_pm = pm[exp_mask]
        exp_pr = pr[exp_mask]
        idx_m = int(np.argmin(exp_pm))
        idx_r = int(np.argmin(exp_pr))
        tensile_p_err = float(abs(exp_pm[idx_m] - exp_pr[idx_r]))
        tensile_v_err = float(abs(exp_vf[idx_m] - exp_vf[idx_r]))
    else:
        tensile_p_err = float("nan")
        tensile_v_err = float("nan")

    return {
        "compression_p_mae_gpa": comp_mae,
        "compression_p_rmse_gpa": comp_rmse,
        "compression_turning_points": float(turning_points),
        "tensile_limit_p_err_gpa": tensile_p_err,
        "tensile_limit_v_err": tensile_v_err,
    }


def summarize_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-structure metrics to a model-level leaderboard table."""
    rows = []
    for model, mdf in df.groupby("model"):
        struct_metrics = [
            compute_structure_metrics(
                grp["v_frac"].to_numpy(),
                grp["pred_p_gpa"].to_numpy(),
                grp["ref_p_gpa"].to_numpy(),
            )
            for _, grp in mdf.groupby("structure")
        ]
        sm = pd.DataFrame(struct_metrics)
        rows.append(
            {
                "model": model,
                "Median Compression P MAE (GPa)": round(float(sm["compression_p_mae_gpa"].median()), 3),
                "Median Compression P RMSE (GPa)": round(float(sm["compression_p_rmse_gpa"].median()), 3),
                "Unphysical Turning Points (%)": round(
                    100.0 * float((sm["compression_turning_points"] > 0).mean()), 1
                ),
                "Median Tensile Limit Error (GPa)": round(float(sm["tensile_limit_p_err_gpa"].median()), 3),
                "Median Tensile V/V0 Error": round(float(sm["tensile_limit_v_err"].median()), 3),
            }
        )
    return pd.DataFrame(rows)
