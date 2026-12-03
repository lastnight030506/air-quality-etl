# Developer entry points. `make check` is what CI runs and what must pass
# before a commit: lint, types, then tests with the coverage floor enforced by
# pyproject.toml.
#
# The scheduled ETL is NOT here -- it is .github/workflows/etl.yml, because it
# spends API calls and commits data.

.DEFAULT_GOAL := check
.PHONY: install lint types test cov check clean

PY ?= python

install:
	uv sync --frozen

# E is handled by ruff's own rules, so no need for a separate flake8.
lint:
	uv run ruff check src tests

types:
	uv run mypy

test:
	uv run pytest -q

# Same suite with the coverage report and floor (fail_under in pyproject.toml).
cov:
	uv run pytest --cov=aqetl --cov-report=term-missing

check: lint types cov
	@echo "all checks passed"

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
