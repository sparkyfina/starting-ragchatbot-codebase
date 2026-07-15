#!/bin/bash
# Lint the codebase with ruff. Pass --fix to auto-fix safe issues.
set -e

cd "$(dirname "$0")/.."

echo "Linting code with ruff..."
uv run ruff check "$@" .
