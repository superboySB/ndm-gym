#!/usr/bin/env bash
# Copy source and data without deleting remote files, runtime, or outputs.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
TARGET="$(prepare_remote "$REMOTE_ROOT/source")"
rsync -a --protect-args -e "$SSH_COMMAND" \
    --exclude=.git --exclude=.runtime --exclude=outputs --exclude=.cache \
    --exclude=__pycache__ --exclude=.pytest_cache --exclude=.ruff_cache \
    --exclude=/reproduction/evidence "$ROOT/" "$REMOTE:$TARGET/"
# Source verification reads upstream Git objects. Copy only object/ref metadata,
# never .git/config, credentials, hooks, logs, or another checkout's worktree.
GITDIR="$(git -C "$ROOT" rev-parse --absolute-git-dir)"
rsync -a --protect-args -e "$SSH_COMMAND" --include=/HEAD --include=/objects/ \
    --include=/objects/*** --include=/refs/ --include=/refs/*** \
    --include=/packed-refs --include=/shallow --exclude='*' \
    "$GITDIR/" "$REMOTE:$TARGET/.git/"
python3 "$ROOT/reproduction/server/source_manifest.py" > "$ROOT/.runtime/source-manifest.json"
rsync -a --protect-args -e "$SSH_COMMAND" "$ROOT/.runtime/source-manifest.json" "$REMOTE:$TARGET/source-manifest.json"
if [[ -d $ROOT/outputs/causal-20261211/behavior ]]; then
    BEHAVIOR="$(prepare_remote "$REMOTE_ROOT/source/outputs/causal-20261211/behavior")"
    rsync -a --protect-args -e "$SSH_COMMAND" "$ROOT/outputs/causal-20261211/behavior/" "$REMOTE:$BEHAVIOR/"
fi
printf '%s\n' "$REMOTE:$TARGET"
