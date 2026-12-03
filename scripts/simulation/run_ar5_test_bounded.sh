#!/usr/bin/env bash
# One resource-gated AR5 development test and all its child processes.
# Usage from repo root: bash scripts/simulation/run_ar5_test_bounded.sh SECONDS PYTHON -B SCRIPT [ARGS]
set -euo pipefail
if (( $# < 2 )); then
    echo 'usage: run_ar5_test_bounded.sh TIMEOUT_SECONDS COMMAND [ARG...]' >&2
    exit 2
fi
limit_s="$1"
shift
if ! [[ "$limit_s" =~ ^[0-9]+$ ]] || (( limit_s < 1 || limit_s > 600 )); then
    echo 'timeout must be 1..600 seconds' >&2
    exit 2
fi
exec 9>/tmp/ar5_test_serial.lock
if ! flock -n 9; then
    echo 'another AR5 test owns the serial lock' >&2
    exit 2
fi
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
free -h
ps -C python -C python3 -o pid,ppid,rss,etime,comm || true
if (( available_kib < 8388608 )); then
    echo "deferred: MemAvailable ${available_kib} KiB < 8 GiB" >&2
    exit 2
fi
if [[ -n "$(ps -C python -C python3 -o pid=)" ]]; then
    echo 'deferred: another host Python process is running' >&2
    exit 2
fi
if (( available_kib >= 10485760 )); then
    memory_high=5G
    memory_max=6G
else
    memory_high=3G
    memory_max=4G
fi
echo "AR5_TEST_BUDGET available_kib=${available_kib} high=${memory_high} max=${memory_max} swap=0 timeout_s=${limit_s}"
set +e
systemd-run --user --scope -p MemoryHigh="$memory_high" \
    -p MemoryMax="$memory_max" -p MemorySwapMax=0 -- \
    timeout --signal=TERM --kill-after=5s "${limit_s}s" \
    env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$@"
result=$?
set -e
ps -C python -C python3 -o pid,ppid,rss,etime,comm || true
echo "AR5_TEST_EXIT=${result}"
exit "$result"
