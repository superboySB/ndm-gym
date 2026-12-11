#!/usr/bin/env bash
# Resume transfer, verify bytes, and load only the supplied environment archive.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
ARCHIVE="$ROOT/.runtime/docker/ndm-gym-reimplementation.tar.gz"
[[ -s $ARCHIVE && -s $ARCHIVE.sha256 ]]
TARGET="$(prepare_remote "$REMOTE_ROOT/images")"
QDIR="$(python3 -c 'import shlex,sys; print(shlex.quote(sys.argv[1]))' "$TARGET")"
rsync -a --protect-args -e "$SSH_COMMAND" --partial --info=progress2 "$ARCHIVE" "$ARCHIVE.sha256" "$REMOTE:$TARGET/"
"${SSH[@]}" "$REMOTE" "cd $QDIR && sha256sum -c ndm-gym-reimplementation.tar.gz.sha256 && docker load --input ndm-gym-reimplementation.tar.gz"
