"""Shared loader for drill golden pytest suites."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys


def load_drill_module(default_relative_path: str):
    """Load the module specified by DRILL_TARGET_FILE, falling back to repo reference."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
    target = os.environ.get("DRILL_TARGET_FILE")
    path = pathlib.Path(target) if target else (repo_root / default_relative_path)
    if not path.exists():
        raise FileNotFoundError(f"Drill target file not found: {path}")

    mod_name = f"drill_target_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module
