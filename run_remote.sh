#!/usr/bin/env bash
# ------------------------------------------------------------------
# Full SubMamba pipeline for a remote GPU machine:
#   environment -> download -> preprocess -> tensors -> train (3 seeds) -> report
#
#   bash run_remote.sh            start in the background (survives closing SSH)
#   FOREGROUND=1 bash run_remote.sh
#
# GTFS schedules need a free Transitland key (export TRANSITLAND_API_KEY=...), unless
# src/gtfs_archive has been copied along with the repository.
#
# Settings, override with e.g.  METHODS="route_chain ilp_route" bash run_remote.sh
START=${START:-2024-01-01}            # data range; 3 months fit in 16 GB of RAM
END=${END:-2024-12-31}
SEEDS=${SEEDS:-"42 43 44"}
METHODS=${METHODS:-"route_chain ilp_route dfs bfs shortest_path identity random"}
EPOCHS=${EPOCHS:-8}
TOTAL_HOURS=${TOTAL_HOURS:-12}        # wall clock for everything, including the downloads
BIN_MIN=${BIN_MIN:-2}                 # minutes per time bin
DELTA_T=${DELTA_T:-16}                 # input time bins
DELTA_T_F=${DELTA_T_F:-16}             # forecast time bins
BATCH=${BATCH:-16}
WORKERS=${WORKERS:-8}                 # parallel downloads
PYTHON=${PYTHON:-}                    # existing Python with torch + mamba_ssm (default: own venv)
EXTRA_ARGS=${EXTRA_ARGS:-}            # passed on to experiment.py / config.py
# ------------------------------------------------------------------
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=$ROOT/remote_run
T0=${T0:-$(date +%s)}
STAMP=${STAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
LOGS=$RUN/logs/$STAMP
DATA=$RUN/data/${START}_${END}_bin${BIN_MIN}
DOWNLOADS=$RUN/data/downloads
mkdir -p "$LOGS" "$DATA" "$DOWNLOADS"

if [ -z "${FOREGROUND:-}" ]; then
    export START END SEEDS METHODS EPOCHS TOTAL_HOURS BIN_MIN DELTA_T DELTA_T_F BATCH WORKERS PYTHON EXTRA_ARGS T0 STAMP
    FOREGROUND=1 nohup setsid bash "$ROOT/run_remote.sh" >> "$LOGS/run.log" 2>&1 < /dev/null &
    echo "Started. Follow it with:"
    echo "  tail -f $LOGS/run.log"
    echo "Stop it with:"
    echo "  kill -- -\$(cat $LOGS/pid)"
    exit 0
fi

echo $$ > "$LOGS/pid"
echo running > "$LOGS/status"
MONITOR=
finish() {
    code=$?
    [ -n "$MONITOR" ] && kill "$MONITOR" 2>/dev/null
    [ $code -eq 0 ] && echo finished > "$LOGS/status" || echo "failed (exit $code)" > "$LOGS/status"
    echo "=== $(date '+%F %T') $(cat "$LOGS/status"), logs in $LOGS"
}
trap finish EXIT

stage() {   # stage <name> <command...> : own log file and duration per stage
    local name=$1 s=$SECONDS; shift
    echo; echo "=== $(date '+%F %T') $name"
    PYTHONUNBUFFERED=1 "$@" 2>&1 | tee "$LOGS/$name.log"
    echo "$name,$((SECONDS - s))" >> "$LOGS/stage_seconds.csv"
}

# ---- checks that should fail now rather than after an hour
command -v nvidia-smi > /dev/null || { echo "No NVIDIA driver found"; exit 1; }
GTFS=$DATA/gtfs
if grep -qs "\"$START\"" "$ROOT/src/gtfs_archive/version_for_day.json" &&
   grep -qs "\"$END\"" "$ROOT/src/gtfs_archive/version_for_day.json"; then
    GTFS=$ROOT/src/gtfs_archive
elif [ ! -s "$GTFS/version_for_day.json" ] && [ -z "${TRANSITLAND_API_KEY:-}" ]; then
    echo "Set TRANSITLAND_API_KEY (free key from transit.land) or copy src/gtfs_archive to this machine."
    exit 1
fi
FREE_GB=$(df -BG --output=avail "$RUN" | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -ge 25 ] || echo "WARNING: only $FREE_GB GB of disk free, about 25 GB is recommended"

# ---- environment
retry() {   # finished packages stay cached, so every attempt gets further
    local i
    for i in 1 2 3 4 5 6; do
        "$@" && return 0
        echo "Attempt $i failed, trying again in 10 s"; sleep 10
    done
    return 1
}
install_env() {
    export UV_CACHE_DIR=$RUN/uv_cache UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4
    if ! command -v uv > /dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$RUN/bin" sh
        export PATH=$RUN/bin:$PATH
    fi
    uv venv --clear --python 3.10 "$RUN/venv"
    export VIRTUAL_ENV=$RUN/venv
    retry uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    retry uv pip install numpy==2.2.6 pandas==2.2.3 scipy==1.14.1 pyarrow==25.0.1 matplotlib==3.9.2 \
        tensorboard==2.18.0 timm==1.0.11 einops==0.8.2 transformers==4.57.6 triton==3.1.0 \
        requests==2.32.3 tqdm==4.70.1 click==8.5.1 ninja==1.13.2 packaging setuptools==78.1.0
    # Prebuilt for exactly this Python, torch and CUDA, so no compiler or CUDA toolkit is needed
    retry uv pip install --no-deps \
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
}
CHECK='import torch, mamba_ssm, causal_conv1d, timm, pyarrow; assert torch.cuda.is_available(), "torch sees no GPU"'
if [ -z "$PYTHON" ]; then
    PYTHON=$RUN/venv/bin/python
    "$PYTHON" -c "$CHECK" 2> /dev/null || stage install install_env
fi
"$PYTHON" -W ignore -c "$CHECK"

# ---- record the machine and the exact code
{
    date; uname -a; nvidia-smi; free -h; nproc; df -h "$RUN"
    "$PYTHON" -c 'import sys, torch; print(sys.version, torch.__version__)'
    "$PYTHON" -c 'from importlib.metadata import distributions as d; print("\n".join(sorted(x.name + "==" + x.version for x in d())))'
} > "$LOGS/system.txt" 2>&1
{ git -C "$ROOT" log -1; git -C "$ROOT" status --short; git -C "$ROOT" diff; } > "$LOGS/code_version.txt" 2>&1 || true
(set -o posix; set) | grep -E '^(START|END|SEEDS|METHODS|EPOCHS|TOTAL_HOURS|BIN_MIN|DELTA_T|DELTA_T_F|BATCH|PYTHON|EXTRA_ARGS)=' > "$LOGS/settings.txt"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm \
    --format=csv -l 30 > "$LOGS/gpu_usage.csv" 2>&1 &
MONITOR=$!

# ---- data (every stage skips what is already there, so a rerun continues)
cd "$ROOT/src"
stage download "$PYTHON" dataset/download_subway_data.py \
    --start-date "$START" --end-date "$END" --output-dir "$DOWNLOADS" --workers "$WORKERS"
if [ ! -s "$GTFS/version_for_day.json" ]; then
    stage gtfs "$PYTHON" dataset/download_gtfs_archive.py --start "$START" --end "$END" --out "$GTFS"
fi
stage preprocess "$PYTHON" dataset/preprocess.py \
    --rt-dir "$DOWNLOADS" --gtfs-dir "$GTFS" --out "$DATA/processed" --start "$START" --end "$END"
cp "$DATA/processed/summary.csv" "$LOGS/preprocess_summary.csv"

DAYS=$(( ($(date -ud "$END" +%s) - $(date -ud "$START" +%s)) / 86400 + 1 ))
READY=$(find "$DATA/processed" -name 'delays_*.parquet' | wc -l)
echo "$READY of $DAYS days preprocessed"
[ $((READY * 10)) -ge $((DAYS * 9)) ] || { echo "More than 10% of the days are missing, see download.log"; exit 1; }

if [ ! -s "$DATA/tensors/splits.json" ]; then   # written last, so it marks a complete build
    stage tensors "$PYTHON" build_tensors.py \
        --proc-dir "$DATA/processed" --gtfs-dir "$GTFS" --out "$DATA/tensors" --bin-min "$BIN_MIN"
fi
cp "$DATA/tensors/splits.json" "$DATA/tensors/"baseline_*.csv "$LOGS/" || true

# ---- training: the time that is left decides how much data each epoch uses
HOURS=$(awk -v t="$TOTAL_HOURS" -v s=$(($(date +%s) - T0)) 'BEGIN { printf "%.3f", t - s / 3600 - 0.1 }')
echo "$HOURS h left for training"
# shellcheck disable=SC2086
stage train "$PYTHON" -W ignore experiment.py serializations --months 120 \
    --methods $METHODS --seeds $SEEDS --max_hours "$HOURS" --n_epochs "$EPOCHS" \
    --delta_t "$DELTA_T" --delta_t_f "$DELTA_T_F" --batch_size_train "$BATCH" --batch_size_val "$BATCH" \
    --tensors_dir "$DATA/tensors" --dir_log "$LOGS" $EXTRA_ARGS
