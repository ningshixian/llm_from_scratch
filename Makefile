.PHONY: sync test test-whiteboard test-lab drill-list drill-status ui

sync:
	uv sync

test:
	uv run pytest

test-whiteboard:
	uv run pytest tests/test_whiteboard_smoke.py

test-lab:
	uv run pytest 04_posttrain_lab/tests/test_lab.py

drill-list:
	uv run python -m tools.drill_cli list

drill-status:
	uv run python -m tools.drill_cli status

ui:
	uv run python -m tools.ui_server
