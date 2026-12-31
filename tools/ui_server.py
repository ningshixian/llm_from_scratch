"""Lightweight offline local Web UI server for LLM Interview OS.

Built solely with Python's standard library (zero extra runtime dependencies).

Usage:
    uv run python -m tools.ui_server [--host 127.0.0.1] [--port 8765] [--no-open]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tools.drill_cli import (
    REPO_ROOT,
    WORKSPACE_DIR,
    _load_progress,
    _save_progress,
)
from tools.registry import PROBLEM_MAP, PROBLEMS

WEB_DIR = REPO_ROOT / "tools" / "web"
HANDBOOK_DIR = REPO_ROOT / "01_handbook"
WHITEBOARD_DIR = REPO_ROOT / "02_whiteboard"
POSTTRAIN_DIR = REPO_ROOT / "04_posttrain_lab"
EXPERIMENTS_DIR = POSTTRAIN_DIR / "experiments"
LAB_README_PATH = POSTTRAIN_DIR / "README.md"

PROGRESS_LOCK = threading.Lock()

ASSET_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}

HANDBOOK_TITLE_OVERRIDES = {
    "01_handbook/raw_notes/01_optimizers_summary.md": "优化算法与优化器总结",
}

REF_TO_DRILL_ID = {p.reference_path: p.id for p in PROBLEMS}


class PathSafetyError(ValueError):
    """Raised when a requested path is invalid or escapes its allowed root."""

    def __init__(self, message: str, status: int = HTTPStatus.FORBIDDEN):
        super().__init__(message)
        self.status = status


def _resolve_safe(rel_path: str, allowed_root: pathlib.Path, *, suffixes: tuple[str, ...] | None = None) -> pathlib.Path:
    if not rel_path or "\x00" in rel_path:
        raise PathSafetyError("Missing or invalid path", status=HTTPStatus.BAD_REQUEST)
    if rel_path.startswith("/") or rel_path.startswith("\\"):
        raise PathSafetyError("Absolute paths are not allowed", status=HTTPStatus.FORBIDDEN)
    raw = pathlib.Path(rel_path)
    if raw.is_absolute():
        raise PathSafetyError("Absolute paths are not allowed", status=HTTPStatus.FORBIDDEN)

    root_resolved = allowed_root.resolve()
    candidate = (REPO_ROOT / raw).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise PathSafetyError("Path escapes allowed directory", status=HTTPStatus.FORBIDDEN) from exc

    if suffixes and candidate.suffix not in suffixes:
        raise PathSafetyError(f"Only {', '.join(suffixes)} files are allowed", status=HTTPStatus.FORBIDDEN)
    return candidate


def _strip_heading_markup(raw: str) -> str:
    import re
    cleaned = re.sub(r"<[^>]+>", "", raw)
    cleaned = re.sub(r"[*_`]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_title(path: pathlib.Path) -> str:
    try:
        rel = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        if rel in HANDBOOK_TITLE_OVERRIDES:
            return HANDBOOK_TITLE_OVERRIDES[rel]
    except ValueError:
        pass
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[:40]
        for prefix in ("# ", "## "):
            for line in lines:
                stripped = line.strip()
                if stripped.startswith(prefix):
                    title = _strip_heading_markup(stripped[len(prefix):])
                    if title:
                        return title
    except OSError:
        pass
    return path.stem


def _list_handbook() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for p in sorted(HANDBOOK_DIR.glob("*.md")):
        if p.name.startswith("."):
            continue
        items.append({
            "path": p.relative_to(REPO_ROOT).as_posix(),
            "title": _extract_title(p),
            "group": "core",
        })
    raw_dir = HANDBOOK_DIR / "raw_notes"
    if raw_dir.exists():
        for p in sorted(raw_dir.glob("*.md")):
            if p.name.startswith("."):
                continue
            items.append({
                "path": p.relative_to(REPO_ROOT).as_posix(),
                "title": _extract_title(p),
                "group": "raw_notes",
            })
    return items


def _list_whiteboard() -> list[dict[str, Any]]:
    with PROGRESS_LOCK:
        progress = _load_progress()
    items: list[dict[str, Any]] = []
    for p in sorted(WHITEBOARD_DIR.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        if "__pycache__" in p.parts or ".ipynb_checkpoints" in p.parts:
            continue
        if p.suffix not in {".py", ".md"}:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        rel_wb = p.relative_to(WHITEBOARD_DIR)
        domain = rel_wb.parts[0] if len(rel_wb.parts) > 1 else "other"
        drill_id = REF_TO_DRILL_ID.get(rel)
        items.append({
            "path": rel,
            "domain": domain,
            "name": "/".join(rel_wb.parts[1:]) if len(rel_wb.parts) > 1 else p.name,
            "drill_id": drill_id,
            "has_workspace": bool(drill_id and (WORKSPACE_DIR / f"{drill_id}.py").exists()),
            "progress": progress.get(drill_id, {}) if drill_id else {},
            "runnable": p.suffix == ".py",
        })
    return items


LAB_ROOT_ORDER = (
    "model.py",
    "losses.py",
    "data.py",
    "optim.py",
    "tokenizer_chat.py",
    "utils.py",
    "pipeline.py",
    "stage_ppo.py",
    "stage_distill.py",
    "stage_agent_rl.py",
    "eval_suite.py",
    "chat_cli.py",
)
_LAB_ORDER_INDEX = {name: idx for idx, name in enumerate(LAB_ROOT_ORDER)}
_SKIP_PARTS = {"__pycache__", ".pytest_cache", ".venv"}


def _list_posttrain_lab() -> list[dict[str, Any]]:
    items: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    if not POSTTRAIN_DIR.exists():
        return []
    for p in POSTTRAIN_DIR.rglob("*"):
        if not p.is_file() or p.name.startswith("."):
            continue
        if any(part in _SKIP_PARTS for part in p.parts):
            continue
        if p.suffix not in {".py", ".sh"}:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        rel_lab = p.relative_to(POSTTRAIN_DIR)
        rel_lab_str = rel_lab.as_posix()
        if len(rel_lab.parts) == 1 and p.suffix == ".py":
            sort_key = (0, _LAB_ORDER_INDEX.get(p.name, len(LAB_ROOT_ORDER)), rel)
        elif rel_lab.parts[0] == "tests" and p.suffix == ".py":
            sort_key = (1, 0, rel)
        elif rel_lab.parts[0] == "scripts" and p.suffix == ".sh":
            sort_key = (2, 0, rel)
        else:
            sort_key = (3, 0, rel)
        items.append((sort_key, {
            "path": rel,
            "title": rel_lab_str,
            "kind": "python" if p.suffix == ".py" else "shell",
            "editable": False,
        }))
    items.sort(key=lambda pair: pair[0])
    return [entry for _, entry in items]


def _list_experiments() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if EXPERIMENTS_DIR.exists():
        for p in sorted(EXPERIMENTS_DIR.glob("*.md")):
            if p.name.startswith("."):
                continue
            items.append({
                "path": p.relative_to(REPO_ROOT).as_posix(),
                "title": _extract_title(p),
                "editable": True,
            })
    if LAB_README_PATH.exists():
        items.append({
            "path": LAB_README_PATH.relative_to(REPO_ROOT).as_posix(),
            "title": _extract_title(LAB_README_PATH),
            "editable": False,
        })
    return items


def _run_subprocess(cmd: list[str], cwd: pathlib.Path, env: dict[str, str] | None, timeout: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "duration_ms": duration_ms,
        }
    except subprocess.TimeoutExpired as exc:
        duration_ms = int((time.perf_counter() - t0) * 1000)
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
        note = f"Execution timed out ({timeout}s)"
        return {
            "returncode": -1,
            "stdout": stdout,
            "stderr": f"{stderr}\n{note}".strip() if stderr else note,
            "duration_ms": duration_ms,
        }


class InterviewOSHandler(BaseHTTPRequestHandler):
    server_version = "InterviewOS/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy per-request logs during tests and normal local use.
        return

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        *,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _send_error(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"error": message}, status=status)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            raise PathSafetyError("Invalid Content-Length", status=HTTPStatus.BAD_REQUEST)
        if length < 0 or length > 2 * 1024 * 1024:
            raise PathSafetyError("Request body size out of bounds", status=HTTPStatus.BAD_REQUEST)
        if length == 0:
            return {}
        data = self.rfile.read(length)
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PathSafetyError("Invalid JSON body", status=HTTPStatus.BAD_REQUEST) from exc
        if not isinstance(parsed, dict):
            raise PathSafetyError("JSON body must be an object", status=HTTPStatus.BAD_REQUEST)
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                index_file = WEB_DIR / "index.html"
                self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/assets/"):
                subpath = path[len("/assets/"):]
                asset_file = _resolve_safe(f"tools/web/{subpath}", WEB_DIR, suffixes=tuple(ASSET_TYPES))
                if not asset_file.is_file():
                    self._send_error("Asset not found", HTTPStatus.NOT_FOUND)
                    return
                cache = "public, max-age=86400" if subpath.startswith("vendor/") else "no-store"
                self._send_bytes(
                    asset_file.read_bytes(),
                    ASSET_TYPES[asset_file.suffix],
                    cache_control=cache,
                )
                return

            if path == "/api/overview":
                with PROGRESS_LOCK:
                    progress = _load_progress()
                passed = sum(1 for p in PROBLEMS if progress.get(p.id, {}).get("passed"))
                self._send_json({
                    "counts": {
                        "handbook": len(_list_handbook()),
                        "whiteboard": len(_list_whiteboard()),
                        "drills_total": len(PROBLEMS),
                        "drills_passed": passed,
                        "experiments": len(_list_experiments()),
                        "posttrain_lab": len(_list_posttrain_lab()),
                    },
                    "progress": progress,
                })
                return

            if path == "/api/handbook":
                self._send_json({"items": _list_handbook()})
                return

            if path == "/api/handbook/file":
                rel = (qs.get("path") or [""])[0]
                target = _resolve_safe(rel, HANDBOOK_DIR, suffixes=(".md",))
                if not target.is_file():
                    self._send_error("Handbook file not found", HTTPStatus.NOT_FOUND)
                    return
                self._send_json({
                    "path": target.relative_to(REPO_ROOT).as_posix(),
                    "title": _extract_title(target),
                    "content": target.read_text(encoding="utf-8"),
                })
                return

            if path == "/api/whiteboard":
                self._send_json({"items": _list_whiteboard()})
                return

            if path == "/api/whiteboard/file":
                rel = (qs.get("path") or [""])[0]
                is_lab_py = rel.startswith("04_posttrain_lab/")
                if is_lab_py:
                    target = _resolve_safe(rel, POSTTRAIN_DIR, suffixes=(".py",))
                    runnable = False
                else:
                    target = _resolve_safe(rel, WHITEBOARD_DIR, suffixes=(".py", ".md"))
                    runnable = target.suffix == ".py"
                if not target.is_file():
                    self._send_error("Whiteboard file not found", HTTPStatus.NOT_FOUND)
                    return
                canonical = target.relative_to(REPO_ROOT).as_posix()
                self._send_json({
                    "path": canonical,
                    "content": target.read_text(encoding="utf-8"),
                    "drill_id": REF_TO_DRILL_ID.get(canonical),
                    "runnable": runnable,
                    "kind": "markdown" if target.suffix == ".md" else "python",
                    "external_lab": is_lab_py,
                })
                return

            if path == "/api/drills":
                with PROGRESS_LOCK:
                    progress = _load_progress()
                items = []
                for p in PROBLEMS:
                    ws = WORKSPACE_DIR / f"{p.id}.py"
                    items.append({
                        "id": p.id,
                        "domain": p.domain,
                        "title": p.title,
                        "reference_path": p.reference_path,
                        "has_workspace": ws.exists(),
                        "progress": progress.get(p.id, {}),
                    })
                self._send_json({"items": items})
                return

            if path.startswith("/api/drills/"):
                drill_id = path[len("/api/drills/"):]
                if "/" in drill_id or drill_id not in PROBLEM_MAP:
                    self._send_error(f"Unknown drill id: {drill_id}", HTTPStatus.NOT_FOUND)
                    return
                p = PROBLEM_MAP[drill_id]
                ws = WORKSPACE_DIR / f"{p.id}.py"
                tpl = REPO_ROOT / p.template_path
                ref = REPO_ROOT / p.reference_path
                has_ws = ws.exists()
                code = ws.read_text(encoding="utf-8") if has_ws else tpl.read_text(encoding="utf-8")
                with PROGRESS_LOCK:
                    progress = _load_progress().get(p.id, {})
                self._send_json({
                    "problem": {
                        "id": p.id,
                        "domain": p.domain,
                        "title": p.title,
                        "reference_path": p.reference_path,
                        "template_path": p.template_path,
                        "test_path": p.test_path,
                    },
                    "code": code,
                    "has_workspace": has_ws,
                    "reference_code": ref.read_text(encoding="utf-8"),
                    "progress": progress,
                })
                return

            if path == "/api/experiments":
                self._send_json({
                    "items": _list_experiments(),
                    "lab_files": _list_posttrain_lab(),
                })
                return

            if path == "/api/experiments/file":
                rel = (qs.get("path") or [""])[0]
                if rel == LAB_README_PATH.relative_to(REPO_ROOT).as_posix():
                    target = LAB_README_PATH.resolve()
                    editable = False
                    kind = "markdown"
                    title = _extract_title(target)
                elif rel.startswith("04_posttrain_lab/experiments/"):
                    target = _resolve_safe(rel, EXPERIMENTS_DIR, suffixes=(".md",))
                    editable = True
                    kind = "markdown"
                    title = _extract_title(target)
                else:
                    target = _resolve_safe(rel, POSTTRAIN_DIR, suffixes=(".py", ".sh"))
                    editable = False
                    kind = "python" if target.suffix == ".py" else "shell"
                    title = target.relative_to(POSTTRAIN_DIR).as_posix()
                if not target.is_file():
                    self._send_error("Experiment file not found", HTTPStatus.NOT_FOUND)
                    return
                self._send_json({
                    "path": target.relative_to(REPO_ROOT).as_posix(),
                    "title": title,
                    "content": target.read_text(encoding="utf-8"),
                    "kind": kind,
                    "editable": editable,
                })
                return

            self._send_error("Not found", HTTPStatus.NOT_FOUND)
        except PathSafetyError as exc:
            self._send_error(str(exc), exc.status)
        except Exception as exc:
            self._send_error(f"Internal server error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/whiteboard/run":
                rel = body.get("path", "")
                if not isinstance(rel, str):
                    self._send_error("Invalid path", HTTPStatus.BAD_REQUEST)
                    return
                target = _resolve_safe(rel, WHITEBOARD_DIR, suffixes=(".py",))
                if not target.is_file():
                    self._send_error("Whiteboard script not found", HTTPStatus.NOT_FOUND)
                    return
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                result = _run_subprocess(
                    [sys.executable, str(target)],
                    cwd=target.parent,
                    env=env,
                    timeout=20,
                )
                self._send_json(result)
                return

            if path.startswith("/api/drills/"):
                parts = path[len("/api/drills/"):].split("/")
                if len(parts) != 2 or parts[0] not in PROBLEM_MAP:
                    self._send_error("Invalid drill endpoint", HTTPStatus.NOT_FOUND)
                    return
                drill_id, action = parts
                p = PROBLEM_MAP[drill_id]
                ws = WORKSPACE_DIR / f"{p.id}.py"
                tpl = REPO_ROOT / p.template_path

                if action == "save":
                    code = body.get("code")
                    if not isinstance(code, str):
                        self._send_error("Field 'code' must be a string", HTTPStatus.BAD_REQUEST)
                        return
                    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
                    ws.write_text(code, encoding="utf-8")
                    self._send_json({"ok": True})
                    return

                if action == "reset":
                    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(tpl, ws)
                    self._send_json({"ok": True, "code": ws.read_text(encoding="utf-8")})
                    return

                if action == "check":
                    if "code" in body:
                        code = body.get("code")
                        if not isinstance(code, str):
                            self._send_error("Field 'code' must be a string", HTTPStatus.BAD_REQUEST)
                            return
                        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
                        ws.write_text(code, encoding="utf-8")
                    elif not ws.exists():
                        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(tpl, ws)

                    env = os.environ.copy()
                    env["DRILL_TARGET_FILE"] = str(ws)
                    env["PYTHONIOENCODING"] = "utf-8"
                    result = _run_subprocess(
                        [sys.executable, "-m", "pytest", "-q", str(REPO_ROOT / p.test_path)],
                        cwd=REPO_ROOT,
                        env=env,
                        timeout=25,
                    )
                    passed = result["returncode"] == 0
                    with PROGRESS_LOCK:
                        progress_all = _load_progress()
                        if passed:
                            prev = progress_all.get(p.id, {})
                            progress_all[p.id] = {
                                "passed": True,
                                "pass_count": int(prev.get("pass_count", 0)) + 1,
                                "last_passed_at": dt.datetime.now().isoformat(timespec="seconds"),
                                "notes": prev.get("notes", ""),
                            }
                            _save_progress(progress_all)
                        record = progress_all.get(p.id, {})
                        passed_total = sum(1 for item in PROBLEMS if progress_all.get(item.id, {}).get("passed"))

                    self._send_json({
                        "passed": passed,
                        "returncode": result["returncode"],
                        "stdout": result["stdout"],
                        "stderr": result["stderr"],
                        "duration_ms": result["duration_ms"],
                        "progress": record,
                        "drills_passed": passed_total,
                    })
                    return

                self._send_error(f"Unknown drill action: {action}", HTTPStatus.NOT_FOUND)
                return

            if path == "/api/experiments/save":
                rel = body.get("path", "")
                content = body.get("content")
                if not isinstance(rel, str) or not isinstance(content, str):
                    self._send_error("Fields 'path' and 'content' must be strings", HTTPStatus.BAD_REQUEST)
                    return
                target = _resolve_safe(rel, EXPERIMENTS_DIR, suffixes=(".md",))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                self._send_json({"ok": True})
                return

            if path == "/api/experiments/run-tests":
                test_file = POSTTRAIN_DIR / "tests" / "test_lab.py"
                if not test_file.is_file():
                    self._send_error("Post-training lab test file not found", HTTPStatus.NOT_FOUND)
                    return
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                result = _run_subprocess(
                    [sys.executable, "-m", "pytest", "-q", str(test_file)],
                    cwd=REPO_ROOT,
                    env=env,
                    timeout=45,
                )
                self._send_json({"passed": result["returncode"] == 0, **result})
                return

            self._send_error("Not found", HTTPStatus.NOT_FOUND)
        except PathSafetyError as exc:
            self._send_error(str(exc), exc.status)
        except Exception as exc:
            self._send_error(f"Internal server error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), InterviewOSHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the local LLM Interview OS Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args(argv)

    server = create_server(args.host, args.port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"LLM Interview OS Web UI running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
