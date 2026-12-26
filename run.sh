#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install cython numpy setuptools
python -m pip install --no-build-isolation -e ".[dev]"
python -m pytest -q
