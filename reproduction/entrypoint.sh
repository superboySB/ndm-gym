#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/ndm-official/bin:$PATH"
export PYTHONPATH="/workspace/ndm-gym${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
