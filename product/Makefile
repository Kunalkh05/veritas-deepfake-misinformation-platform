PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup provision test smoke run train-smoke evaluate check clean-local

setup:
	arch -arm64 uv venv .venv --python /Library/Frameworks/Python.framework/Versions/3.13/bin/python3
	arch -arm64 uv pip install --python .venv/bin/python -e ".[vision,dev]"
	cd sdk && npm install --no-audit --no-fund && npm run build
	cd web && npm install --no-audit --no-fund

provision:
	arch -arm64 $(PYTHON) -m veritas.cli provision --list

test:
	arch -arm64 $(PYTEST) -v

smoke:
	arch -arm64 $(PYTHON) -m veritas.cli analyze --claim "This footage was recorded in Nagpur today" --as-of "2026-12-25T12:00:00+05:30" --use-fixtures

run:
	arch -arm64 $(PYTHON) -m veritas.cli serve --host 127.0.0.1 --port 8000

train-smoke:
	arch -arm64 $(PYTHON) -m veritas.cli train-smoke --out-dir .cache/train_smoke

evaluate:
	arch -arm64 $(PYTHON) scripts/run_experiments.py

check:
	arch -arm64 $(PYTEST) -v
	arch -arm64 $(PYTHON) scripts/generate_reports.py
	arch -arm64 $(PYTHON) scripts/run_experiments.py
	cd sdk && npm run build
	cd web && npm run build

clean-local:
	rm -rf .cache/train_smoke .cache/experiments .pytest_cache
