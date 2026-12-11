#!/usr/bin/env bash
# Host work: Docker invocation and creating writable data/output directories.
set -euo pipefail
NDM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NDM_REPO"
NDM_IMAGE="${NDM_IMAGE:-ndm-gym:reimplementation}"
if [[ "${1:-}" == build ]]; then
    exec docker build -f reproduction/Dockerfile -t "$NDM_IMAGE" .
fi
if [[ $# == 0 || "${1:-}" == help ]]; then
    cat <<'HELP'
Usage (all Python and dependencies run inside Docker):
  reproduction/run.sh build
  reproduction/run.sh verify
  reproduction/run.sh test
  reproduction/run.sh download [--set autonomous]
  reproduction/run.sh python reproduction/train.py --config quadrotor-supermimic-fast
  reproduction/run.sh python -m ndm_gym.evaluate_quadrotor --help
  reproduction/run.sh python -m ndm_gym.wmbench.speed_quadrotor --help
Use NDM_GPU=none for source checks and CPU-only tests, NDM_CPU_SET to choose CPUs,
and NDM_IMAGE to use another Docker tag. NDM_WRITE_ARTIFACTS=1 explicitly enables
writing new evidence archives. No training starts without a command.
HELP
    exit 0
fi
case "$1" in
    verify) shift; set -- python reproduction/verify_source.py "$@" ;;
    test) shift; set -- python -m pytest tests/test_quadrotor_tracking.py tests/test_configs.py -k quadrotor -q -p no:cacheprovider "$@" ;;
    download) shift; set -- python tools/download_drone_racing.py --out reproduction/data/drone_racing "$@" ;;
esac
mkdir -p outputs/cache reproduction/data/drone_racing reproduction/evidence reproduction/results
NDM_OPTIONS=(--rm --user "$(id -u):$(id -g)" --shm-size=2g --label ndm-gym.reproduction=true)
if [[ "${NDM_GPU:-all}" != none ]]; then NDM_OPTIONS+=(--gpus "${NDM_GPU:-all}"); fi
if [[ -n "${NDM_CPU_SET:-0-7}" ]]; then NDM_OPTIONS+=(--cpuset-cpus="${NDM_CPU_SET:-0-7}"); fi
if [[ -n "${NDM_CONTAINER_NAME:-}" ]]; then NDM_OPTIONS+=(--name "$NDM_CONTAINER_NAME"); fi
if [[ "${NDM_WRITE_ARTIFACTS:-0}" == 1 ]]; then
    mkdir -p reproduction/artifacts
    NDM_OPTIONS+=(-v "$NDM_REPO/reproduction/artifacts:/workspace/ndm-gym/reproduction/artifacts")
fi
exec docker run "${NDM_OPTIONS[@]}" \
    -e HOME=/tmp -e USER=ndm -e LOGNAME=ndm \
    -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
    -e PYTHONHASHSEED=0 -e NDM_IMAGE="$NDM_IMAGE" \
    -e TORCHINDUCTOR_CACHE_DIR=/workspace/ndm-gym/outputs/cache/inductor \
    -e TRITON_CACHE_DIR=/workspace/ndm-gym/outputs/cache/triton \
    -e XDG_CACHE_HOME=/workspace/ndm-gym/outputs/cache/xdg \
    -e CUDA_CACHE_PATH=/workspace/ndm-gym/outputs/cache/cuda \
    -v "$NDM_REPO:/workspace/ndm-gym:ro" \
    -v "$NDM_REPO/outputs:/workspace/ndm-gym/outputs" \
    -v "$NDM_REPO/reproduction/data:/workspace/ndm-gym/reproduction/data" \
    -v "$NDM_REPO/reproduction/evidence:/workspace/ndm-gym/reproduction/evidence" \
    -v "$NDM_REPO/reproduction/results:/workspace/ndm-gym/reproduction/results" \
    "$NDM_IMAGE" "$@"
