#!/usr/bin/env bash
# Run the five LegoScene stages for a complete capture.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runtime_python="${LEGOSCENE_CPU_PYTHON:-python3}"
if [[ "${1:-}" == "--batch" ]]; then
  exec "$runtime_python" -m legoscene.navigation.spatial.collection "$@"
fi
if (( $# < 1 || $# > 3 )); then
  echo 'Usage: bash scripts/collect_navigation3d.sh NEW_OUTPUT_DIR [MAP_CONFIG [SAMPLING_CONFIG]]' >&2
  echo '       bash scripts/collect_navigation3d.sh --batch CONFIG --output RUN [--plan-only] [--gpus 0,1] [--resume]' >&2
  exit 2
fi

output="$1"
build_args=()
sample_args=()
if (( $# >= 2 )); then build_args+=(--config "$2"); fi
if (( $# == 3 )); then sample_args+=(--config "$3"); fi
mkdir -- "$output"
"$runtime_python" scripts/build_navigation3d.py --output "$output/navigation" "${build_args[@]}"
"$runtime_python" scripts/sample_navigation3d.py --navigation "$output/navigation" --output "$output/tasks" "${sample_args[@]}"
"$runtime_python" scripts/render_navigation3d.py --tasks "$output/tasks" --output "$output/observations" --gpu "${LEGOSCENE_GPU:-0}" --skip-failed
"$runtime_python" scripts/generate_navigation3d_instructions.py --tasks "$output/tasks" --observations "$output/observations" --output "$output/instructions"
"$runtime_python" scripts/export_navigation3d_dataset.py --source "$output/tasks" "$output/observations" "$output/instructions" --output "$output/dataset"
"$runtime_python" scripts/export_navigation3d_dataset.py --verify "$output/dataset"
