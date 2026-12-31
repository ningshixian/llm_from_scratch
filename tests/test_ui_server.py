"""Integration and security tests for the local LLM Interview OS Web UI server."""

from __future__ import annotations

import json
import pathlib
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from tools.ui_server import create_server

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROGRESS_PATH = REPO_ROOT / "03_drill" / "progress.json"
SWIGLU_WS = REPO_ROOT / "03_drill" / "workspace" / "swiglu.py"


@pytest.fixture()
def ui_base_url():
    server = create_server("127.0.0.1", 0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _req(url: str, *, method: str = "GET", payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read().decode("utf-8")


def test_static_assets_served(ui_base_url: str):
    status, ctype, html = _req(f"{ui_base_url}/")
    assert status == 200 and "text/html" in ctype and "LLM Interview OS" in html

    status, ctype, css = _req(f"{ui_base_url}/assets/styles.css")
    assert status == 200 and "text/css" in ctype and "--accent" in css

    status, ctype, js = _req(f"{ui_base_url}/assets/app.js")
    assert status == 200 and "javascript" in ctype and "switchView" in js

    for vendor_asset, expected_ct in (
        ("vendor/marked.umd.js", "javascript"),
        ("vendor/katex.min.js", "javascript"),
        ("vendor/katex.min.css", "text/css"),
    ):
        status, ctype, body = _req(f"{ui_base_url}/assets/{vendor_asset}")
        assert status == 200 and expected_ct in ctype and len(body) > 1000

    # Verify woff2 binary font endpoint and asset traversal protection
    font_req = urllib.request.Request(f"{ui_base_url}/assets/vendor/fonts/KaTeX_Main-Regular.woff2")
    with urllib.request.urlopen(font_req, timeout=10) as resp:
        assert resp.status == 200 and "woff2" in resp.headers.get("Content-Type", "")
        assert len(resp.read()) > 1000

    status, _, _ = _req(f"{ui_base_url}/assets/../ui_server.py")
    assert status in (400, 403, 404)


def test_catalog_and_file_endpoints(ui_base_url: str):
    status, _, body = _req(f"{ui_base_url}/api/overview")
    overview = json.loads(body)
    assert status == 200
    assert overview["counts"]["drills_total"] == 15
    assert overview["counts"]["handbook"] == 8
    assert overview["counts"]["posttrain_lab"] >= 15

    status, _, body = _req(f"{ui_base_url}/api/handbook")
    hb_items = json.loads(body)["items"]
    assert status == 200 and len(hb_items) == 8
    opt_item = next(it for it in hb_items if it["path"].endswith("01_optimizers_summary.md"))
    assert opt_item["title"] == "优化算法与优化器总结"
    hb_path = urllib.parse.quote(hb_items[0]["path"])
    status, _, body = _req(f"{ui_base_url}/api/handbook/file?path={hb_path}")
    assert status == 200 and "# " in json.loads(body)["content"]

    status, _, body = _req(f"{ui_base_url}/api/whiteboard")
    wb_items = json.loads(body)["items"]
    assert status == 200 and len(wb_items) > 40
    drill_item = next(it for it in wb_items if it["drill_id"] == "bpe")
    assert "progress" in drill_item and "has_workspace" in drill_item

    wb_path = urllib.parse.quote("02_whiteboard/01_primitives/06_bpe_minimal.py")
    status, _, body = _req(f"{ui_base_url}/api/whiteboard/file?path={wb_path}")
    wb_file = json.loads(body)
    assert status == 200 and wb_file["drill_id"] == "bpe" and wb_file["runnable"] is True

    # Read-only viewing of 04_posttrain_lab/*.py works, non-runnable
    lab_path = urllib.parse.quote("04_posttrain_lab/model.py")
    status, _, body = _req(f"{ui_base_url}/api/whiteboard/file?path={lab_path}")
    lab_file = json.loads(body)
    assert status == 200 and lab_file["runnable"] is False and lab_file["external_lab"] is True

    # Traversal outside 02_whiteboard and 04_posttrain_lab still blocked
    status, _, _ = _req(f"{ui_base_url}/api/whiteboard/file?path={urllib.parse.quote('tools/ui_server.py')}")
    assert status in (400, 403)

    status, _, body = _req(f"{ui_base_url}/api/drills")
    assert status == 200 and len(json.loads(body)["items"]) == 15

    status, _, body = _req(f"{ui_base_url}/api/drills/rmsnorm")
    drill = json.loads(body)
    assert status == 200 and drill["problem"]["id"] == "rmsnorm" and "RMSNorm" in drill["reference_code"]

    status, _, body = _req(f"{ui_base_url}/api/experiments")
    exp_payload = json.loads(body)
    exp_items = exp_payload["items"]
    lab_files = exp_payload["lab_files"]
    assert status == 200 and len(exp_items) == 5
    assert len(lab_files) >= 15
    lab_paths = {it["path"] for it in lab_files}
    assert "04_posttrain_lab/model.py" in lab_paths
    assert "04_posttrain_lab/scripts/week1_ablation.sh" in lab_paths

    exp_path = urllib.parse.quote("04_posttrain_lab/README.md")
    status, _, body = _req(f"{ui_base_url}/api/experiments/file?path={exp_path}")
    exp_readme = json.loads(body)
    assert status == 200 and exp_readme["editable"] is False and exp_readme["kind"] == "markdown"

    lab_py_path = urllib.parse.quote("04_posttrain_lab/model.py")
    status, _, body = _req(f"{ui_base_url}/api/experiments/file?path={lab_py_path}")
    lab_py = json.loads(body)
    assert status == 200 and lab_py["editable"] is False and lab_py["kind"] == "python" and "class " in lab_py["content"]

    lab_sh_path = urllib.parse.quote("04_posttrain_lab/scripts/week1_ablation.sh")
    status, _, body = _req(f"{ui_base_url}/api/experiments/file?path={lab_sh_path}")
    lab_sh = json.loads(body)
    assert status == 200 and lab_sh["editable"] is False and lab_sh["kind"] == "shell"


def test_path_traversal_and_readonly_protection(ui_base_url: str):
    bad_paths = [
        "../pyproject.toml",
        "01_handbook/../pyproject.toml",
        "/etc/passwd",
        "02_whiteboard/01_primitives/01_swiglu.py",
    ]
    for p in bad_paths:
        q = urllib.parse.quote(p)
        status, _, _ = _req(f"{ui_base_url}/api/handbook/file?path={q}")
        assert status in (400, 403), f"Expected 400/403 for handbook path {p}, got {status}"

    # Read-only targets cannot be overwritten via /api/experiments/save
    for target in (
        "04_posttrain_lab/README.md",
        "04_posttrain_lab/model.py",
        "04_posttrain_lab/scripts/week1_ablation.sh",
        "02_whiteboard/01_primitives/01_swiglu.py",
        "../evil.md",
    ):
        status, _, _ = _req(
            f"{ui_base_url}/api/experiments/save",
            method="POST",
            payload={"path": target, "content": "hacked"},
        )
        assert status in (400, 403), f"Expected 400/403 when saving {target}, got {status}"

    status, _, _ = _req(
        f"{ui_base_url}/api/whiteboard/run",
        method="POST",
        payload={"path": "../tools/drill_cli.py"},
    )
    assert status in (400, 403)


def test_experiments_run_tests_endpoint(ui_base_url: str):
    status, _, body = _req(f"{ui_base_url}/api/experiments/run-tests", method="POST", payload={})
    res = json.loads(body)
    assert status == 200
    assert res["passed"] is True
    assert res["returncode"] == 0


def test_whiteboard_run_endpoint(ui_base_url: str):
    status, _, body = _req(
        f"{ui_base_url}/api/whiteboard/run",
        method="POST",
        payload={"path": "02_whiteboard/01_primitives/06_bpe_minimal.py"},
    )
    res = json.loads(body)
    assert status == 200
    assert res["returncode"] == 0
    assert "Merges:" in res["stdout"]


def test_drill_check_fail_then_pass_and_restore(ui_base_url: str):
    had_ws = SWIGLU_WS.exists()
    orig_ws = SWIGLU_WS.read_text(encoding="utf-8") if had_ws else None
    orig_progress = PROGRESS_PATH.read_text(encoding="utf-8") if PROGRESS_PATH.exists() else None

    try:
        # 1. Reset to template -> must fail with NotImplementedError
        status, _, body = _req(f"{ui_base_url}/api/drills/swiglu/reset", method="POST", payload={})
        assert status == 200 and "NotImplementedError" in json.loads(body)["code"]

        status, _, body = _req(f"{ui_base_url}/api/drills/swiglu/check", method="POST", payload={})
        fail_res = json.loads(body)
        assert status == 200 and fail_res["passed"] is False
        assert "NotImplementedError" in (fail_res["stdout"] + fail_res["stderr"])

        # 2. Submit valid implementation -> must pass
        valid_code = """import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU_MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
"""
        status, _, body = _req(
            f"{ui_base_url}/api/drills/swiglu/check",
            method="POST",
            payload={"code": valid_code},
        )
        pass_res = json.loads(body)
        assert status == 200 and pass_res["passed"] is True
        assert pass_res["drills_passed"] >= 1
    finally:
        if had_ws and orig_ws is not None:
            SWIGLU_WS.write_text(orig_ws, encoding="utf-8")
        elif SWIGLU_WS.exists():
            SWIGLU_WS.unlink()
        if orig_progress is not None:
            PROGRESS_PATH.write_text(orig_progress, encoding="utf-8")
