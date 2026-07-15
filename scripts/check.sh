#!/bin/bash
# Run the full quality gate locally: the same checks CI runs.
set -e

cd "$(dirname "$0")/.."

echo "==> Checking formatting (ruff format --check)..."
uv run ruff format --check .

echo "==> Linting (ruff check)..."
uv run ruff check .

echo "==> Running tests (pytest)..."
uv run pytest backend/tests/ -v

echo "All checks passed."
