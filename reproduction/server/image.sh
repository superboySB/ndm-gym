#!/usr/bin/env bash
# Archive the existing pinned environment; never rebuild or pull implicitly.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$ROOT/.runtime/docker"
ARCHIVE="$ROOT/.runtime/docker/ndm-gym-reimplementation.tar.gz"
docker image inspect "$IMAGE" > "$ROOT/.runtime/docker/image-inspect.json"
if command -v pigz >/dev/null; then
    docker save "$IMAGE" | pigz -1 -p "${COMPRESSION_THREADS:-8}" > "$ARCHIVE.partial"
else
    docker save "$IMAGE" | gzip -1 > "$ARCHIVE.partial"
fi
mv "$ARCHIVE.partial" "$ARCHIVE"
(cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
printf '%s\n' "$ARCHIVE"
