#!/usr/bin/env bash
# Shared transport settings; no credentials or Git remote configuration are sent.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE="${REMOTE:-tencent-231}"
REMOTE_ROOT="${REMOTE_ROOT:-/diff/dzp_is_sb/projects/ndm-gym/causal-20261211}"
REQUIRED_MOUNT="${REQUIRED_MOUNT:-/diff}"
IMAGE="${IMAGE:-ndm-gym:reimplementation}"
[[ $REMOTE != -* && $REMOTE != *[[:space:]]* && $REMOTE_ROOT == /* && $REQUIRED_MOUNT == /* ]] || exit 2
mkdir -p "$ROOT/.runtime"
SSH=(ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=120 -o "ControlPath=$ROOT/.runtime/ssh-%C")
printf -v SSH_COMMAND '%q ' "${SSH[@]}"
prepare_remote() {
    local request result
    request="$(python3 -c 'import base64,json,sys; print(base64.b64encode(json.dumps(dict(mount=sys.argv[1],target=sys.argv[2])).encode()).decode())' "$REQUIRED_MOUNT" "$1")"
    result="$("${SSH[@]}" "$REMOTE" "python3 - --request-base64 $request" < "$ROOT/reproduction/server/prepare_directory.py")"
    python3 -c 'import json,sys; print(json.load(sys.stdin)["target"])' <<< "$result"
}
