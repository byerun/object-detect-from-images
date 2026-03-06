#!/usr/bin/env bash
# Run all tests in this directory from the project root.

set -e
cd "$(dirname "$0")/.."
python -m pytest test/ -v "$@"
