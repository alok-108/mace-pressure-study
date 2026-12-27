"""Unit tests for ddmms/ml-peg#1119 extreme EOS analysis."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyse_equation_of_state_extreme import compute_structure_metrics, summarize_benchmark


def test_detects_non_monotonic_collapse():
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_ref = np.array([60.0, 30.0, 10.0, 0.0, -7.0, -11.0, -13.0])
    p_bad = np.array([-70.0, -12.0, 3.0, 0.0, -5.0, -9.0, -11.0])

    m = compute_structure_metrics(vf, p_bad, p_ref)
    assert m["compression_turning_points"] >= 2
    assert m["compression_p_mae_gpa"] > 50.0


def test_summarize_benchmark_leaderboard():
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_ref = np.array([60.0, 30.0, 10.0, 0.0, -7.0, -11.0, -13.0])
    df = pd.DataFrame(
        [
            {"model": "good", "structure": "Al-FCC", "v_frac": float(v), "pred_p_gpa": float(p), "ref_p_gpa": float(p)}
            for v, p in zip(vf, p_ref)
        ]
        + [
            {"model": "bad", "structure": "Al-FCC", "v_frac": float(v), "pred_p_gpa": float(-p if v < 1 else p), "ref_p_gpa": float(p)}
            for v, p in zip(vf, p_ref)
        ]
    )
    board = summarize_benchmark(df).set_index("model")
    assert board.loc["good", "Median Compression P MAE (GPa)"] == 0.0
    assert board.loc["good", "Unphysical Turning Points (%)"] == 0.0
    assert board.loc["bad", "Unphysical Turning Points (%)"] == 100.0
