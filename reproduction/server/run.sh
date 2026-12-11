#!/usr/bin/env bash
# Example: run.sh --gpu 4 --name ndm-causal-smoke -- python -m reproduction.server.runtime_smoke
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
TARGET="$(prepare_remote "$REMOTE_ROOT/source")"
REQUEST="$(python3 -c 'import base64,json,sys; print(base64.b64encode(json.dumps(dict(root=sys.argv[1],image=sys.argv[2],args=sys.argv[3:])).encode()).decode())' "$TARGET" "$IMAGE" "$@")"
exec "${SSH[@]}" "$REMOTE" "python3 - --request-base64 $REQUEST" < "$ROOT/reproduction/server/remote_launch.py"
