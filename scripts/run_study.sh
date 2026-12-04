#!/usr/bin/env bash
# Run in an isolated output directory, preserving the published results.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
workspace=$(realpath -m "${1:-$repo/.work/study-run}")
if [[ "$workspace" == "$repo" ]]; then
    echo "Choose a separate output directory for the rerun." >&2
    exit 2
fi
if [[ -e "$workspace" && ! -f "$workspace/.inflation-study-run" ]]; then
    echo "Use a new directory or an existing study run: $workspace" >&2
    exit 2
fi
mkdir -p "$workspace/manuscript/figures"
touch "$workspace/.inflation-study-run"
cd "$workspace"
cp "$repo/manuscript/study.tex" manuscript/
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$workspace/.work/matplotlib"
python -m inflation.search
bash "$repo/scripts/esr.sh"
python -m inflation.report
tectonic manuscript/study.tex
echo "Rebuilt manuscript: $workspace/manuscript/study.pdf"
