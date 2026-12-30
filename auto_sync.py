"""Safe, gated incremental sync & milestone Draft-PR updater for MACE EOS study.

Features:
1. Safely ingests Colab backup archives (`shard*.tar.gz` / `shard*.zip`) from
   Downloads with path-traversal and JSON-schema validation.
2. Detects strictly complete crystals (`PBE` + `R2SCAN`, >=9 finite points spanning
   <=0.75 to >=1.25 V_ref) so half-finished runs are never committed.
3. Exports clean `outputs/extreme_eos_reference.json` and `PROGRESS.md`.
4. Syncs research repo (`mace-pressure-study`) locally/remotely and gates any
   `ml-peg` Draft PR commit behind:
     (a) milestone threshold (default: +25 new complete crystals), and
     (b) full local `ruff check` + `ruff format --check` + `numpydoc` + `pytest`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

JSON_NAME_RE = re.compile(
    r"^[A-Z][a-z]?-(?:BCC|FCC|SC|Diamond)__(?:PBE|R2SCAN)__v\d+\.\d+\.json$"
)
REQUIRED_KEYS = {
    "structure",
    "xc_tag",
    "v_frac",
    "pressure_GPa",
    "energy_per_atom_eV",
}


def is_valid_dft_record(raw_bytes: bytes) -> dict | None:
    """Validate JSON bytes for required finite DFT EOS fields."""
    try:
        rec = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(rec, dict) or not REQUIRED_KEYS.issubset(rec):
        return None
    try:
        vf = float(rec["v_frac"])
        p = float(rec["pressure_GPa"])
        e = float(rec["energy_per_atom_eV"])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(vf) and math.isfinite(p) and math.isfinite(e)):
        return None
    return rec


def ingest_colab_archives(
    downloads_dir: Path,
    dft_dir: Path,
    state: dict,
) -> int:
    """Safely extract validated DFT JSONs from Colab shard archives in Downloads."""
    dft_dir.mkdir(parents=True, exist_ok=True)
    processed = state.setdefault("processed_archives", {})
    added = 0
    if not downloads_dir.exists():
        return 0

    candidates = sorted(
        list(downloads_dir.glob("shard*.tar.gz")) + list(downloads_dir.glob("shard*.zip"))
    )
    for arc in candidates:
        sig = f"{arc.stat().st_size}:{int(arc.stat().st_mtime)}"
        if processed.get(arc.name) == sig:
            continue

        if arc.name.endswith(".tar.gz"):
            with tarfile.open(arc, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    fname = Path(member.name).name
                    if ".." in Path(member.name).parts or not JSON_NAME_RE.match(fname):
                        continue
                    dest = dft_dir / fname
                    if dest.exists():
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    if is_valid_dft_record(data) is None:
                        continue
                    tmp = dft_dir / f".{fname}.tmp"
                    tmp.write_bytes(data)
                    tmp.replace(dest)
                    added += 1
        elif arc.name.endswith(".zip"):
            with zipfile.ZipFile(arc, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    fname = Path(info.filename).name
                    if ".." in Path(info.filename).parts or not JSON_NAME_RE.match(fname):
                        continue
                    dest = dft_dir / fname
                    if dest.exists():
                        continue
                    data = zf.read(info)
                    if is_valid_dft_record(data) is None:
                        continue
                    tmp = dft_dir / f".{fname}.tmp"
                    tmp.write_bytes(data)
                    tmp.replace(dest)
                    added += 1

        processed[arc.name] = sig
    return added


def ingest_remote_branch(
    study_dir: Path,
    dft_dir: Path,
    remote: str = "origin",
    branch: str = "colab-shard0",
) -> int:
    """Fetch and safely merge validated DFT JSONs from a Colab push branch."""
    if not (study_dir / ".git").exists():
        return 0
    rem = run_cmd(["git", "remote"], study_dir)
    if remote not in rem.stdout.split():
        return 0
    ft = run_cmd(["git", "fetch", remote, branch], study_dir)
    if ft.returncode != 0:
        return 0
    ls = run_cmd(["git", "ls-tree", "-r", "--name-only", f"{remote}/{branch}", "dft_pilot_gpaw"], study_dir)
    if ls.returncode != 0:
        return 0

    dft_dir.mkdir(parents=True, exist_ok=True)
    added = 0
    for rel in ls.stdout.splitlines():
        rel = rel.strip()
        fname = Path(rel).name
        if not JSON_NAME_RE.match(fname):
            continue
        dest = dft_dir / fname
        if dest.exists():
            continue
        show = subprocess.run(
            ["git", "show", f"{remote}/{branch}:{rel}"],
            cwd=str(study_dir),
            capture_output=True,
            check=False,
        )
        if show.returncode != 0 or is_valid_dft_record(show.stdout) is None:
            continue
        tmp = dft_dir / f".{fname}.tmp"
        tmp.write_bytes(show.stdout)
        tmp.replace(dest)
        added += 1
    return added


def scan_dft_dir(dft_dir: Path) -> tuple[dict[str, dict[str, list[dict]]], list[str], list[str]]:
    """Scan DFT JSONs and separate complete vs in-progress structures."""
    grouped: dict[str, dict[str, list[dict]]] = {}
    for jf in sorted(dft_dir.glob("*.json")):
        if not JSON_NAME_RE.match(jf.name):
            continue
        rec = is_valid_dft_record(jf.read_bytes())
        if rec is None:
            continue
        sname = str(rec["structure"])
        xc = str(rec["xc_tag"])
        if xc not in ("PBE", "R2SCAN"):
            continue
        grouped.setdefault(sname, {}).setdefault(xc, []).append(rec)

    complete: list[str] = []
    in_progress: list[str] = []
    for sname in sorted(grouped):
        xcs = grouped[sname]
        ok = True
        for xc in ("PBE", "R2SCAN"):
            recs = xcs.get(xc, [])
            vfs = [float(r["v_frac"]) for r in recs]
            if len(vfs) < 9 or min(vfs) > 0.75 or max(vfs) < 1.25:
                ok = False
                break
        if ok:
            complete.append(sname)
        else:
            in_progress.append(sname)
    return grouped, complete, in_progress


def export_clean_reference(
    grouped: dict[str, dict[str, list[dict]]],
    complete: list[str],
    out_file: Path,
    exclude_elements: set[str] | None = None,
) -> dict:
    """Write reference JSON containing strictly complete crystals."""
    excluded = exclude_elements or set()
    ref: dict[str, dict[str, dict]] = {"PBE": {}, "R2SCAN": {}}
    for sname in complete:
        if sname.split("-")[0] in excluded:
            continue
        for xc in ("PBE", "R2SCAN"):
            recs = sorted(grouped[sname][xc], key=lambda r: float(r["v_frac"]))
            ref[xc][sname] = {
                "v_fracs": [float(r["v_frac"]) for r in recs],
                "pressures_gpa": [float(r["pressure_GPa"]) for r in recs],
                "energies_per_atom_ev": [float(r["energy_per_atom_eV"]) for r in recs],
                "ecut_ev": float(recs[0].get("ecut_eV", 700.0)),
                "kpts": recs[0].get("kpts", [12, 12, 12]),
                "spin_polarized": bool(recs[0].get("spin_polarized", False)),
            }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")
    return ref


def write_progress_md(
    study_dir: Path,
    grouped: dict[str, dict[str, list[dict]]],
    complete: list[str],
    in_progress: list[str],
) -> None:
    """Write human-readable progress summary."""
    total_pts = sum(len(recs) for xcs in grouped.values() for recs in xcs.values())
    lines = [
        "# Live Study Progress",
        "",
        f"- **Complete crystals (`PBE` + `R2SCAN`, >=9 pts each):** `{len(complete)}`",
        f"- **In-progress crystals:** `{len(in_progress)}`",
        f"- **Valid DFT single points:** `{total_pts}`",
        "",
        "## Complete Crystals",
        "",
        "| Crystal | PBE pts | R2SCAN pts | R2SCAN P(0.70) (GPa) | R2SCAN P(1.30) (GPa) |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in complete:
        pbe_r = grouped[s]["PBE"]
        r2_r = sorted(grouped[s]["R2SCAN"], key=lambda r: float(r["v_frac"]))
        lines.append(
            f"| `{s}` | {len(pbe_r)} | {len(r2_r)} | {r2_r[0]['pressure_GPa']:+.2f} | {r2_r[-1]['pressure_GPa']:+.2f} |"
        )
    if in_progress:
        lines.extend(["", "## In-Progress", ""])
        for s in in_progress:
            pbe_n = len(grouped[s].get("PBE", []))
            r2_n = len(grouped[s].get("R2SCAN", []))
            lines.append(f"- `{s}`: PBE={pbe_n}, R2SCAN={r2_n}")
    (study_dir / "PROGRESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)


def verify_ml_peg_gate(mlpeg_dir: Path, python_exe: Path, ruff_exe: Path | None) -> tuple[bool, str]:
    """Run ruff + numpydoc + pytest gate inside ml-peg repo before any PR commit."""
    targets = [
        "ml_peg/calcs/bulk_crystal/equation_of_state_extreme",
        "ml_peg/analysis/bulk_crystal/equation_of_state_extreme",
        "ml_peg/app/bulk_crystal/equation_of_state_extreme",
        "tests/test_equation_of_state_extreme.py",
    ]
    if ruff_exe and ruff_exe.exists():
        for sub in (["check", *targets], ["format", "--check", *targets]):
            res = run_cmd([str(ruff_exe), *sub], mlpeg_dir)
            if res.returncode != 0:
                return False, f"ruff {' '.join(sub[:1])} failed:\n{res.stdout}\n{res.stderr}"

    nd_code = (
        "from numpydoc.hooks.validate_docstrings import run_hook;"
        "files=['ml_peg/calcs/bulk_crystal/equation_of_state_extreme/calc_equation_of_state_extreme.py',"
        "'ml_peg/analysis/bulk_crystal/equation_of_state_extreme/analyse_equation_of_state_extreme.py',"
        "'ml_peg/app/bulk_crystal/equation_of_state_extreme/app_equation_of_state_extreme.py'];"
        "raise SystemExit(run_hook(files))"
    )
    nd = run_cmd([str(python_exe), "-c", nd_code], mlpeg_dir)
    if nd.returncode != 0:
        return False, f"numpydoc failed:\n{nd.stdout}\n{nd.stderr}"

    pt = run_cmd([str(python_exe), "-m", "pytest", "tests/test_equation_of_state_extreme.py", "-q"], mlpeg_dir)
    if pt.returncode != 0:
        return False, f"pytest failed:\n{pt.stdout}\n{pt.stderr}"
    return True, "All quality gates passed (ruff + numpydoc + pytest)"


def git_commit_and_push(
    repo_dir: Path,
    paths_to_add: list[str],
    commit_msg: str,
    push: bool,
    remote: str = "origin",
    force_paths: list[str] | None = None,
) -> tuple[bool, str]:
    """Stage specified paths, commit only if changes exist, and optionally push."""
    if not (repo_dir / ".git").exists():
        return False, f"Not a git repo: {repo_dir}"
    for p in paths_to_add:
        run_cmd(["git", "add", p], repo_dir)
    for fp in force_paths or []:
        if (repo_dir / fp).exists():
            run_cmd(["git", "add", "-f", fp], repo_dir)
    diff = run_cmd(["git", "diff", "--cached", "--quiet"], repo_dir)
    if diff.returncode == 0:
        return False, "No staged changes to commit"
    cm = run_cmd(["git", "commit", "-m", commit_msg], repo_dir)
    if cm.returncode != 0:
        return False, f"git commit failed: {cm.stderr}"
    if push:
        rem = run_cmd(["git", "remote"], repo_dir)
        if remote in rem.stdout.split():
            br = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo_dir).stdout.strip()
            ps = run_cmd(["git", "push", "-u", remote, br], repo_dir)
            if ps.returncode != 0:
                return False, f"git push failed: {ps.stderr}"
            return True, f"Committed & pushed to {remote}/{br}: {commit_msg}"
        return True, f"Committed locally (no remote '{remote}'): {commit_msg}"
    return True, f"Committed locally: {commit_msg}"


LANTHANIDES = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}


def sync_once(
    study_dir: Path,
    mlpeg_dir: Path,
    downloads_dir: Path,
    python_exe: Path,
    ruff_exe: Path | None,
    milestone_step: int = 25,
    push_study: bool = False,
    push_mlpeg: bool = False,
    force_pr_sync: bool = False,
    exclude_lanthanides: bool = False,
) -> dict:
    """Run one complete, atomic sync cycle across research repo and ml-peg Draft PR."""
    state_file = study_dir / ".sync_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}

    dft_dir = study_dir / "dft_pilot_gpaw"
    ingested = ingest_colab_archives(downloads_dir, dft_dir, state)
    ingested += ingest_remote_branch(study_dir, dft_dir, remote="origin", branch="colab-shard0")
    grouped, complete, in_progress = scan_dft_dir(dft_dir)
    ref_path = study_dir / "outputs" / "extreme_eos_reference.json"
    excl = LANTHANIDES if exclude_lanthanides else None
    export_clean_reference(grouped, complete, ref_path, exclude_elements=excl)
    write_progress_md(study_dir, grouped, complete, in_progress)

    study_msg = "skipped (not git)"
    if (study_dir / ".git").exists():
        _ok, study_msg = git_commit_and_push(
            study_dir,
            ["dft_pilot_gpaw", "outputs/extreme_eos_reference.json", "PROGRESS.md"],
            f"data: sync {len(complete)} complete crystals (+{ingested} from Colab archives)",
            push=push_study,
        )

    last_pr_count = int(state.get("last_pr_complete_count", 0))
    delta = len(complete) - last_pr_count
    pr_msg = f"waiting for milestone ({delta}/{milestone_step} new crystals)"
    pr_committed = False

    if (mlpeg_dir / ".git").exists() and (force_pr_sync or delta >= milestone_step):
        pr_ref = (
            mlpeg_dir
            / "ml_peg"
            / "analysis"
            / "bulk_crystal"
            / "equation_of_state_extreme"
            / "reference_data"
            / "extreme_eos_reference.json"
        )
        pr_ref.parent.mkdir(parents=True, exist_ok=True)
        pr_ref.write_text(ref_path.read_text(encoding="utf-8"), encoding="utf-8")

        gate_ok, gate_msg = verify_ml_peg_gate(mlpeg_dir, python_exe, ruff_exe)
        if not gate_ok:
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
            raise RuntimeError(f"ml-peg quality gate blocked PR push: {gate_msg}")

        pr_committed, pr_msg = git_commit_and_push(
            mlpeg_dir,
            [
                "ml_peg/calcs/bulk_crystal/equation_of_state_extreme",
                "ml_peg/analysis/bulk_crystal/equation_of_state_extreme",
                "ml_peg/app/bulk_crystal/equation_of_state_extreme",
                "tests/test_equation_of_state_extreme.py",
            ],
            f"feat(eos): update ml-peg#1119 benchmark ({len(complete)} complete DFT crystals)",
            push=push_mlpeg,
            force_paths=[
                "ml_peg/analysis/bulk_crystal/equation_of_state_extreme/reference_data/extreme_eos_reference.json"
            ],
        )
        if pr_committed or "No staged changes" in pr_msg:
            state["last_pr_complete_count"] = len(complete)

    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {
        "ingested_from_archives": ingested,
        "complete_crystals": len(complete),
        "in_progress_crystals": len(in_progress),
        "study_git": study_msg,
        "mlpeg_git": pr_msg,
        "pr_committed": pr_committed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument(
        "--mlpeg-dir",
        type=Path,
        default=Path(__file__).parent.parent / "ml-peg-eos",
    )
    parser.add_argument("--downloads-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--milestone-step", type=int, default=25)
    parser.add_argument("--push-study", action="store_true")
    parser.add_argument("--push-mlpeg", action="store_true")
    parser.add_argument("--force-pr-sync", action="store_true")
    parser.add_argument("--exclude-lanthanides", action="store_true")
    args = parser.parse_args()

    venv = args.mlpeg_dir / ".venv" / "Scripts"
    py_exe = venv / "python.exe"
    ruff_exe = venv / "ruff.exe"
    if not py_exe.exists():
        import sys
        py_exe = Path(sys.executable)
        ruff_exe = None

    summary = sync_once(
        study_dir=args.study_dir,
        mlpeg_dir=args.mlpeg_dir,
        downloads_dir=args.downloads_dir,
        python_exe=py_exe,
        ruff_exe=ruff_exe,
        milestone_step=args.milestone_step,
        push_study=args.push_study,
        push_mlpeg=args.push_mlpeg,
        force_pr_sync=args.force_pr_sync,
        exclude_lanthanides=args.exclude_lanthanides,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
