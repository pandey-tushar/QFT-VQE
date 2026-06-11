# Quality gates (run before committing; no auto-hooks — changes are reviewed
# manually). Override PY to point at another interpreter, e.g. PY=python.
PY ?= .venv/bin/python

.PHONY: test test-fast lint type check

test:
	$(PY) -m pytest tests/ -v

test-fast:
	$(PY) -m pytest tests/ -v -m "not slow"

lint:
	$(PY) -m ruff check qft_vqe tests run_experiment.py plot_results.py analyze_results.py

type:
	$(PY) -m mypy qft_vqe

check: lint type test-fast
