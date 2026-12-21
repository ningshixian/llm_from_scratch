"""TorchCode-style CLI drill runner for LLM whiteboard interview prep.

Usage:
    python -m tools.drill_cli list
    python -m tools.drill_cli start <id> [--force]
    python -m tools.drill_cli check <id>
    python -m tools.drill_cli diff <id>
    python -m tools.drill_cli reset <id>
    python -m tools.drill_cli status
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import pathlib
import shutil
import subprocess
import sys

from tools.registry import PROBLEM_MAP, PROBLEMS, DrillProblem

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKSPACE_DIR = REPO_ROOT / "03_drill" / "workspace"
PROGRESS_PATH = REPO_ROOT / "03_drill" / "progress.json"


def _load_progress() -> dict:
    if not PROGRESS_PATH.exists():
        return {}
    try:
        return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_progress(progress: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.write_text(
        json.dumps(progress, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _get_problem(problem_id: str) -> DrillProblem:
    if problem_id not in PROBLEM_MAP:
        choices = ", ".join(PROBLEM_MAP)
        raise SystemExit(f"Unknown problem '{problem_id}'. Available: {choices}")
    return PROBLEM_MAP[problem_id]


def cmd_list(_args: argparse.Namespace) -> int:
    progress = _load_progress()
    print(f"{'ID':<15} {'DOMAIN':<20} {'STATUS':<8} {'TITLE':<35} REFERENCE")
    print("-" * 120)
    for p in PROBLEMS:
        rec = progress.get(p.id, {})
        status = f"PASS({rec['pass_count']})" if rec.get("passed") else "TODO"
        print(f"{p.id:<15} {p.domain:<20} {status:<8} {p.title:<35} {p.reference_path}")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    p = _get_problem(args.id)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    dst = WORKSPACE_DIR / f"{p.id}.py"
    src = REPO_ROOT / p.template_path
    if dst.exists() and not args.force:
        print(f"Workspace file already exists: {dst.relative_to(REPO_ROOT)}")
        print("Use --force or `reset` to overwrite it.")
        return 0
    shutil.copy2(src, dst)
    print(f"Ready: {dst.relative_to(REPO_ROOT)}")
    print(f"Check: python -m tools.drill_cli check {p.id}")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    p = _get_problem(args.id)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    dst = WORKSPACE_DIR / f"{p.id}.py"
    shutil.copy2(REPO_ROOT / p.template_path, dst)
    print(f"Reset: {dst.relative_to(REPO_ROOT)}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    p = _get_problem(args.id)
    target = WORKSPACE_DIR / f"{p.id}.py"
    if not target.exists():
        print(f"Workspace file not found: {target.relative_to(REPO_ROOT)}")
        print(f"Run `python -m tools.drill_cli start {p.id}` first.")
        return 1

    env = os.environ.copy()
    env["DRILL_TARGET_FILE"] = str(target)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(REPO_ROOT / p.test_path)],
        cwd=str(REPO_ROOT),
        env=env,
    )
    if proc.returncode == 0:
        progress = _load_progress()
        prev = progress.get(p.id, {})
        progress[p.id] = {
            "passed": True,
            "pass_count": int(prev.get("pass_count", 0)) + 1,
            "last_passed_at": dt.datetime.now().isoformat(timespec="seconds"),
            "notes": prev.get("notes", ""),
        }
        _save_progress(progress)
        print(f"\n[PASS] {p.id} recorded in 03_drill/progress.json")
    return proc.returncode


def cmd_diff(args: argparse.Namespace) -> int:
    p = _get_problem(args.id)
    ws = WORKSPACE_DIR / f"{p.id}.py"
    ref = REPO_ROOT / p.reference_path
    print(f"Reference implementation: {p.reference_path}")
    if not ws.exists():
        print(f"No workspace file yet ({ws.relative_to(REPO_ROOT)}).")
        return 0
    ws_lines = ws.read_text(encoding="utf-8").splitlines(keepends=True)
    ref_lines = ref.read_text(encoding="utf-8").splitlines(keepends=True)
    diff = difflib.unified_diff(
        ws_lines,
        ref_lines,
        fromfile=str(ws.relative_to(REPO_ROOT)),
        tofile=p.reference_path,
    )
    text = "".join(diff)
    print(text if text else "(Workspace matches reference exactly.)")
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    progress = _load_progress()
    passed = [p for p in PROBLEMS if progress.get(p.id, {}).get("passed")]
    print(f"Drill Progress: {len(passed)} / {len(PROBLEMS)} passed")
    if passed:
        print("\nSolved:")
        for p in passed:
            rec = progress[p.id]
            print(
                f"  - {p.id:<15} passes={rec.get('pass_count', 1)} "
                f"last={rec.get('last_passed_at', '-')}"
            )
    todo = [p.id for p in PROBLEMS if p not in passed]
    if todo:
        print(f"\nRemaining ({len(todo)}): {', '.join(todo)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM Interview OS Drill CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all drill problems").set_defaults(func=cmd_list)

    p_start = sub.add_parser("start", help="Create workspace file from template")
    p_start.add_argument("id")
    p_start.add_argument("--force", action="store_true")
    p_start.set_defaults(func=cmd_start)

    p_check = sub.add_parser("check", help="Run golden pytest suite on workspace file")
    p_check.add_argument("id")
    p_check.set_defaults(func=cmd_check)

    p_diff = sub.add_parser("diff", help="Diff workspace file against reference solution")
    p_diff.add_argument("id")
    p_diff.set_defaults(func=cmd_diff)

    p_reset = sub.add_parser("reset", help="Reset workspace file from template")
    p_reset.add_argument("id")
    p_reset.set_defaults(func=cmd_reset)

    sub.add_parser("status", help="Show overall drill progress").set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
