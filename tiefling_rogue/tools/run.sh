#!/usr/bin/env sh
# Convenience wrapper: ./tools/run.sh build|render|all|open|check [options]
cd "$(dirname "$0")/.." || exit 1
PY=$(command -v python3 || command -v python)
exec "$PY" tools/blender_runner.py "$@"
