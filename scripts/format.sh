#!/bin/bash
# Auto-format the codebase with ruff.
set -e

cd "$(dirname "$0")/.."

echo "Formatting code with ruff..."
uv run ruff format .
