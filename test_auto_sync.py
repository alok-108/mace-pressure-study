"""Multi-pass stress tests for auto_sync.py (archives, filters, idempotency, git gate)."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from auto_sync import (
    ingest_colab_archives,
    scan_dft_dir,
    sync_once,
)

V_COMPACT = (0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30)


def _make_dft_bytes(struct: str, xc: str, vf: float, p: float = 10.0) -> bytes:
    return json.dumps(
        {
            "structure": struct,
            "xc_tag": xc,
            "v_frac": vf,
            "pressure_GPa": p,
            "energy_per_atom_eV": -3.5,
        }
    ).encode("utf-8")


def _write_complete_crystal(dft_dir: Path, struct: str) -> None:
    dft_dir.mkdir(parents=True, exist_ok=True)
    for xc in ("PBE", "R2SCAN"):
        for vf in V_COMPACT:
            (dft_dir / f"{struct}__{xc}__v{vf:.2f}.json").write_bytes(
                _make_dft_bytes(struct, xc, vf, p=50.0 * (1.0 - vf))
            )


def test_archive_ingestion_blocks_traversal_and_corrupt_json(tmp_path: Path) -> None:
    dl = tmp_path / "downloads"
    dl.mkdir()
    dft = tmp_path / "dft_pilot_gpaw"
    arc = dl / "shard0_backup.tar.gz"

    staging = tmp_path / "staging"
    staging.mkdir()
    with tarfile.open(arc, "w:gz") as tf:
        for name, data in [
            ("dft_pilot_gpaw/Al-FCC__PBE__v0.70.json", _make_dft_bytes("Al-FCC", "PBE", 0.70)),
            ("../../evil__PBE__v0.70.json", _make_dft_bytes("Al-FCC", "PBE", 0.70)),
            ("dft_pilot_gpaw/bad_nan.json", _make_dft_bytes("Al-FCC", "PBE", 0.70, p=float("nan")).replace(b"NaN", b"null")),
            ("dft_pilot_gpaw/Cu-FCC__R2SCAN__v0.80.json", b"{corrupt"),
        ]:
            p = staging / Path(name).name
            p.write_bytes(data)
            tf.add(p, arcname=name)

    state: dict = {}
    added_first = ingest_colab_archives(dl, dft, state)
    assert added_first == 1
    assert (dft / "Al-FCC__PBE__v0.70.json").exists()
    assert not (dft / "evil__PBE__v0.70.json").exists()
    assert not (tmp_path / "evil__PBE__v0.70.json").exists()

    # Second run must be 100% idempotent
    added_second = ingest_colab_archives(dl, dft, state)
    assert added_second == 0


def test_incomplete_crystal_excluded_from_complete(tmp_path: Path) -> None:
    dft = tmp_path / "dft_pilot_gpaw"
    _write_complete_crystal(dft, "Al-FCC")
    # Half-finished Cu-FCC: 9 PBE, only 3 R2SCAN
    for vf in V_COMPACT:
        (dft / f"Cu-FCC__PBE__v{vf:.2f}.json").write_bytes(_make_dft_bytes("Cu-FCC", "PBE", vf))
    for vf in V_COMPACT[:3]:
        (dft / f"Cu-FCC__R2SCAN__v{vf:.2f}.json").write_bytes(_make_dft_bytes("Cu-FCC", "R2SCAN", vf))

    grouped, complete, in_prog = scan_dft_dir(dft)
    assert complete == ["Al-FCC"]
    assert in_prog == ["Cu-FCC"]
    assert len(grouped["Cu-FCC"]["R2SCAN"]) == 3


def _init_repo_with_remote(work: Path, bare: Path) -> None:
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    subprocess.run(["git", "init", str(work)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(work), "remote", "add", "origin", str(bare)], check=True)
    (work / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(work), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "init"], check=True, capture_output=True)


def test_quality_gate_blocks_bad_pr_and_pushes_valid_milestone(tmp_path: Path, monkeypatch) -> None:
    study = tmp_path / "study"
    study.mkdir()
    mlpeg = tmp_path / "mlpeg"
    dl = tmp_path / "downloads"
    dl.mkdir()
    _init_repo_with_remote(study, tmp_path / "study.git")
    _init_repo_with_remote(mlpeg, tmp_path / "mlpeg.git")

    # Populate minimal ml-peg benchmark tree + test
    for rel in (
        "ml_peg/calcs/bulk_crystal/equation_of_state_extreme",
        "ml_peg/analysis/bulk_crystal/equation_of_state_extreme",
        "ml_peg/app/bulk_crystal/equation_of_state_extreme",
        "tests",
    ):
        (mlpeg / rel).mkdir(parents=True, exist_ok=True)
    (mlpeg / "ml_peg/calcs/bulk_crystal/equation_of_state_extreme/calc_equation_of_state_extreme.py").write_text('"""Calc."""\n', encoding="utf-8")
    (mlpeg / "ml_peg/analysis/bulk_crystal/equation_of_state_extreme/analyse_equation_of_state_extreme.py").write_text('"""Analyse."""\n', encoding="utf-8")
    (mlpeg / "ml_peg/app/bulk_crystal/equation_of_state_extreme/app_equation_of_state_extreme.py").write_text('"""App."""\n', encoding="utf-8")
    test_file = mlpeg / "tests/test_equation_of_state_extreme.py"

    _write_complete_crystal(study / "dft_pilot_gpaw", "Al-FCC")

    # 1. Failing pytest must block PR commit/push!
    test_file.write_text("def test_fail():\n    assert False\n", encoding="utf-8")
    import auto_sync
    monkeypatch.setattr(
        auto_sync,
        "verify_ml_peg_gate",
        lambda mdir, py, rf: (False, "simulated pytest failure") if "assert False" in test_file.read_text() else (True, "ok"),
    )
    with pytest.raises(RuntimeError, match="blocked PR push"):
        sync_once(
            study, mlpeg, dl, Path(sys.executable), None,
            milestone_step=1, push_study=True, push_mlpeg=True,
        )

    # 2. Fixing test must commit & push mlpeg cleanly (study already pushed on step 1)!
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    res1 = sync_once(
        study, mlpeg, dl, Path(sys.executable), None,
        milestone_step=1, push_study=True, push_mlpeg=True,
    )
    assert res1["complete_crystals"] == 1
    assert res1["pr_committed"] is True
    assert res1["study_git"] == "No staged changes to commit"
    assert "Committed & pushed" in res1["mlpeg_git"]
    study_log = subprocess.run(
        ["git", "-C", str(tmp_path / "study.git"), "log", "--oneline"],
        check=True, capture_output=True, text=True,
    ).stdout
    assert "sync 1 complete crystals" in study_log

    # 3. Idempotent re-run must not create empty commits
    res2 = sync_once(
        study, mlpeg, dl, Path(sys.executable), None,
        milestone_step=1, push_study=True, push_mlpeg=True,
    )
    assert res2["pr_committed"] is False
    assert "waiting for milestone" in res2["mlpeg_git"]


def test_ingest_remote_colab_branch(tmp_path: Path) -> None:
    bare = tmp_path / "study.git"
    local = tmp_path / "local"
    colab = tmp_path / "colab_vm"
    _init_repo_with_remote(local, bare)
    subprocess.run(["git", "-C", str(local), "push", "-u", "origin", "HEAD:main"], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(bare), str(colab)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(colab), "config", "user.email", "c@example.com"], check=True)
    subprocess.run(["git", "-C", str(colab), "config", "user.name", "Colab"], check=True)
    subprocess.run(["git", "-C", str(colab), "checkout", "-b", "colab-shard0"], check=True, capture_output=True)
    _write_complete_crystal(colab / "dft_pilot_gpaw", "Cu-FCC")
    (colab / "dft_pilot_gpaw" / "bad_file.json").write_bytes(b"{bad")
    subprocess.run(["git", "-C", str(colab), "add", "dft_pilot_gpaw"], check=True)
    subprocess.run(["git", "-C", str(colab), "commit", "-m", "colab batch"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(colab), "push", "-u", "origin", "colab-shard0"], check=True, capture_output=True)

    from auto_sync import ingest_remote_branch
    added = ingest_remote_branch(local, local / "dft_pilot_gpaw", remote="origin", branch="colab-shard0")
    assert added == 18
    assert not (local / "dft_pilot_gpaw" / "bad_file.json").exists()
    # Second run is idempotent
    assert ingest_remote_branch(local, local / "dft_pilot_gpaw", remote="origin", branch="colab-shard0") == 0
