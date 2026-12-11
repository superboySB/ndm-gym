#!/usr/bin/env bash
# Cache the exact official CUDA 12.8 Torch wheel for an offline large-file stage.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$ROOT/.runtime/wheels"
WHEEL="$ROOT/.runtime/wheels/torch-2.11.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
curl --fail --location --continue-at - --output "$WHEEL.partial" \
    'https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl'
python3 -c 'import hashlib,sys; assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()=="d252cf975fb18c94a85336323ad425f473df56dab35a44b00399bd70c7a3b997"' "$WHEEL.partial"
mv "$WHEEL.partial" "$WHEEL"
