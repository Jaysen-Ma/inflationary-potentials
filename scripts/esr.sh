#!/usr/bin/env bash
set -eu
mkdir -p .work/esr/logs
# Reuse completed stages only with the same numerical implementation and rank count.
repo=$(cd "$(dirname "$0")/.." && pwd)
signature=$(python - "$repo" "${ESR_RANKS:-8}" <<'CHECK'
import hashlib
from pathlib import Path
import sys
root = Path(sys.argv[1])
fingerprint = hashlib.sha256(sys.argv[2].encode())
for path in ["inflation/symbolic.py", "inflation/esr_summary.py", "uv.lock"]:
    fingerprint.update((root / path).read_bytes())
print(fingerprint.hexdigest())
CHECK
)
marker=.work/esr/settings.sha256
if [[ -e "$marker" && $(cat "$marker") != "$signature" ]]; then
    echo "ESR settings changed. Choose a fresh study run directory." >&2
    exit 2
fi
echo "$signature" > "$marker"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in generate fit fisher match rank; do
    donefile=".work/esr/${stage}.done"
    if [[ -f "$donefile" ]]; then
        if [[ "$stage" != rank || ( -s results/esr-ranking.csv && -s results/esr-summary.json ) ]]; then continue; fi
    fi
    log=".work/esr/logs/${stage}-$(date +%s).log"
    echo "Starting $stage ($log)"
    mpiexec -n "${ESR_RANKS:-8}" python -u -m inflation.symbolic "$stage" >"$log" 2>&1
    touch "$donefile"
done
