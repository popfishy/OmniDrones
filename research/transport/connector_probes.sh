#!/usr/bin/env bash
set -eo pipefail
root=$1
mode=$2
mass=${3:-0.2}
export ISAACSIM_PATH=${ISAACSIM_PATH:-$HOME/.local/share/ov/pkg/isaac-sim-4.1.0}
source "$ISAACSIM_PATH/setup_conda_env.sh"
export DISPLAY= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PYTHONPATH"
mkdir -p "$root"/{planner,diagnostics,logs,episodes}
common=(--mode "$mode" --net msd --preload --attachment-profile D --payload-mass "$mass" --output "$root/episodes")
if [[ $mode == loaded ]]; then common+=(--shared-nodes); fi
run() {
    local log="$root/logs/$mode-$1.log"
    shift
    [[ ! -e $log ]] || return 1
    python -m research.transport.run "$@" "${common[@]}" >"$log" 2>&1
    if grep -Fq '[Error]' "$log"; then return 1; fi
    grep '^COMPLETE' "$log" | cut -c1-55
}
run calibration probe --design transport --base 7100000 --validation-base 7200000 --count 10 --batches 12
run maneuver probe --design maneuver --base 7230000 --validation-base 7240000 --count 10 --batches 2
run decay probe --design transport --base 7210008 --count 4 --decay
if [[ $mass == 0.2 ]]; then
    run paired hover --base 7100000 --count 10 --ms 1 --reset-check
fi
python -m research.transport.identify --physics-model --net msd --mode "$mode" --batch "$root" >"$root/logs/$mode-model.log" 2>&1
python -m research.transport.stress "$root" "$mode" "$root/diagnostics/stress-$mode.csv" >"$root/logs/$mode-stress.log" 2>&1
python - "$root" "$mode" <<'PY'
from pathlib import Path
import sys
from research.transport.prediction import maneuver_check, check_decay
from research.transport.flight import check_model
from research.common.runtime import read
from research.transport.gates import rows
root,mode = Path(sys.argv[1]),sys.argv[2]
for ms in (2,1):
    folder, = [path for path in (root/'episodes').glob(f'{mode}-hover-*') if read(path/'config.json')['ms']==ms]
    config = read(folder/'config.json')
    records = rows(folder/'episodes.csv')
    count = 10 if config['payload_mass'] in (0.,.2) else (5 if ms==2 else 2)
    if config['attachment_profile']!='D' or not config['reset_check'] or len(records)!=count or any(row['passed']!='1' for row in records):
        raise ValueError(f'Failed {ms}ms hover')
check_decay(root,mode)
for base in (7230000,7240000):
    maneuver_check(root,mode,base)
check_model(root,root,mode,4,mode=='loaded')
PY
