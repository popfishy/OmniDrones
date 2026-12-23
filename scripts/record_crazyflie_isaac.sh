#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if [ ! -f scripts/record_crazyflie_isaac.py ]; then
    archive=${OMNIDRONES_LEGACY_ARCHIVE:-"$PWD/../OmniDrones-backups/20261221-231933-before-cube"}
    if [ "$#" -lt 3 ] || [ ! -f "$archive/verified-at.txt" ]; then
        printf 'Usage: %s RUN_DIRECTORY SLOT OUTPUT.mp4 [OPTIONS]\n' "$0" >&2
        exit 2
    fi
    source_path=$1
    slot=$2
    output_path=$(realpath -m -- "$3")
    shift 3
    if [[ "$source_path" = "$PWD/"* ]]; then
        source_path=${source_path#"$PWD/"}
    fi
    if [[ "$source_path" != /* && ! -f "$archive/$source_path/episodes.jsonl" ]]; then
        source_path=$(realpath -- "$source_path")
    fi
    exec bash "$archive/scripts/record_crazyflie_isaac.sh" "$source_path" "$slot" "$output_path" "$@"
fi
export ISAACSIM_PATH="${ISAACSIM_PATH:-$HOME/.local/share/ov/pkg/isaac-sim-4.1.0}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sim
export DISPLAY= OMNI_KIT_ALLOW_TELEMETRY=0 DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
exec {recording_lock}>"${XDG_RUNTIME_DIR:-/tmp}/omnidrones-isaac-recording-$(id -u).lock"
flock "$recording_lock"
python -u scripts/record_crazyflie_isaac.py "$@"
test -s "${3%.mp4}.isaac.json"
