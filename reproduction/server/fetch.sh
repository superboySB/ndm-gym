#!/usr/bin/env bash
# Fetch all output evidence; never delete either side's files.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
case "${1:-}" in
    '') SUBPATH=outputs ;;
    --runtime-only) SUBPATH=outputs/causal-20261211/runtime ;;
    *) echo 'Usage: fetch.sh [--runtime-only]' >&2; exit 2 ;;
esac
REQUEST="$(python3 -c 'import base64,json,sys; print(base64.b64encode(json.dumps(dict(root=sys.argv[1])).encode()).decode())' "$REMOTE_ROOT/source")"
"${SSH[@]}" "$REMOTE" "python3 - --request-base64 $REQUEST" < "$ROOT/reproduction/server/collect_runtime.py"
mkdir -p "$ROOT/$SUBPATH"
rsync -a --protect-args -e "$SSH_COMMAND" --partial --info=progress2 \
    --exclude=.cache "$REMOTE:$REMOTE_ROOT/source/$SUBPATH/" "$ROOT/$SUBPATH/"
