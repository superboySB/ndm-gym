#!/usr/bin/env bash
# Build a user-space CUDA wheel variant on the server. No host package changes.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
TARGET="$(prepare_remote "$REMOTE_ROOT/source")"
TAG="${BLACKWELL_IMAGE:-ndm-gym:causal-cu128}"
WHEEL="$ROOT/.runtime/wheels/torch-2.11.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
if [[ ! -s $WHEEL ]]; then
    bash "$ROOT/reproduction/server/wheel.sh"
fi
WHEELS="$(prepare_remote "$REMOTE_ROOT/images/wheels")"
rsync -a --protect-args -e "$SSH_COMMAND" --partial "$WHEEL" "$REMOTE:$WHEELS/"
REQUEST="$(python3 -c 'import base64,json,sys; print(base64.b64encode(json.dumps(dict(root=sys.argv[1],base=sys.argv[2],tag=sys.argv[3])).encode()).decode())' "$TARGET" "$IMAGE" "$TAG")"
exec "${SSH[@]}" "$REMOTE" "python3 - --request-base64 $REQUEST" < "$ROOT/reproduction/server/remote_build_blackwell.py"
