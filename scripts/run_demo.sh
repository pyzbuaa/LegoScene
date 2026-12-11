#!/usr/bin/env bash
# Generate a scene and one floor's complete VLN dataset with the prepared environments.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    cat <<'HELP'
用法：ISAAC_SIM=/path/to/isaac-sim bash scripts/run_demo.sh

执行：场景生成 → 导航地图 → 轨迹采样 → 第一视角观测 → 指令生成 → 数据集导出与校验
请先按 README 准备资产库、LLM 配置及两套 Python 环境的依赖。

可选环境变量（相对路径以项目根目录为准）：
  SCENE_CONFIG        默认 config/scene.objaverse.example.json
  LLM_CONFIG          默认 config/llm.json；指令生成要求 KIMI 多模态模型
  NAV_CONFIG          默认 config/navigation.example.json
  SAMPLING_CONFIG     默认 config/navigation.sampling.example.json（最多 5 条轨迹）
  OBSERVATION_CONFIG  默认 config/navigation.observation.example.json
  FLOOR               默认 1；仅为该层生成导航数据
  LANGUAGE            默认 zh；可设 en
  RUN_NAME            默认 demo_<时间戳>_<进程号>；只允许英文字母、数字、下划线

输出：<building.output_dir>/<RUN_NAME>/vln_dataset/
每次使用新运行目录；任一步失败立即停止，保留已有产物。
HELP
    exit 0
fi
if (( $# )); then
    printf '不支持命令行参数，请使用 --help 查看环境变量用法。\n' >&2
    exit 2
fi

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

SCENE_CONFIG="${SCENE_CONFIG:-config/scene.objaverse.example.json}"
LLM_CONFIG="${LLM_CONFIG:-config/llm.json}"
NAV_CONFIG="${NAV_CONFIG:-config/navigation.example.json}"
SAMPLING_CONFIG="${SAMPLING_CONFIG:-config/navigation.sampling.example.json}"
OBSERVATION_CONFIG="${OBSERVATION_CONFIG:-config/navigation.observation.example.json}"
FLOOR="${FLOOR:-1}"
LANGUAGE="${LANGUAGE:-zh}"
RUN_NAME="${RUN_NAME:-demo_$(date +%Y%m%d_%H%M%S)_$$}"

if [[ ! -x "${ISAAC_SIM:-}/python.sh" ]]; then
    printf '请将 ISAAC_SIM 设为 Isaac Sim 安装目录，目录内须有可执行的 python.sh。\n' >&2
    exit 2
fi
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_]+$ || ! "$FLOOR" =~ ^[1-9][0-9]*$ || ! "$LANGUAGE" =~ ^(zh|en)$ ]]; then
    printf 'RUN_NAME 只能含英文字母、数字和下划线；FLOOR 须为正整数；LANGUAGE 须为 zh 或 en。\n' >&2
    exit 2
fi

uv_python=(uv run --extra assets --extra retrieval python)
# Resolve output and asset paths through the same loader used by scene generation.
run_info="$("${uv_python[@]}" - "$SCENE_CONFIG" "$LLM_CONFIG" "$NAV_CONFIG" \
    "$SAMPLING_CONFIG" "$OBSERVATION_CONFIG" "$FLOOR" "$RUN_NAME" <<'PY'
from pathlib import Path
import sys

from legoscene.assets.config import load_scene_config
from legoscene.llm import OpenAIWrapper
from legoscene.navigation.config import load_navigation_config, ObservationConfig
from legoscene.navigation.sampling import SamplingConfig

scene_path, llm_path, nav_path, sampling_path, observation_path, floor, name = sys.argv[1:]
scene = load_scene_config(scene_path)
if not 1 <= int(floor) <= (scene.building.floors if scene.building else 2):
    raise ValueError("FLOOR exceeds the configured building floors")
if not OpenAIWrapper(llm_path).model_name.lower().startswith("kimi"):
    raise ValueError("Navigation instruction generation requires a KIMI multimodal model")
navigation = load_navigation_config(nav_path)
observation = ObservationConfig.model_validate_json(Path(observation_path).read_text())
if observation.agent_id != navigation.agent.id:
    raise ValueError("Navigation and observation agent IDs must match")
SamplingConfig.model_validate_json(Path(sampling_path).read_text())
run_dir = (Path(scene.building.output_dir if scene.building else "llm_planning_output") / name).resolve()
if run_dir.exists():
    raise FileExistsError(f"Run directory already exists: {run_dir}; choose a new RUN_NAME")
metadata = ""
if scene.assets:
    metadata = str(run_dir / "assets/manifest.json") if scene.assets.source == "Objaverse-THOR" else scene.assets.metadata
print(run_dir)
print(metadata)
PY
)"
mapfile -t run_paths <<< "$run_info"
run_dir="${run_paths[0]}"
asset_metadata="${run_paths[1]:-}"
nav_dir="$run_dir/navigation/floor_$FLOOR"
tasks_dir="$run_dir/tasks/floor_$FLOOR"
obs_dir="$run_dir/observations/floor_$FLOOR"
inst_dir="$run_dir/instructions/floor_$FLOOR"
dataset_dir="$run_dir/vln_dataset"

mkdir -p -- "$(dirname -- "$run_dir")"
mkdir -- "$run_dir"
stage="场景生成"
trap 'status=$?; printf "[Demo] %s失败（退出码 %s），已有产物：%s\n" "$stage" "$status" "$run_dir" >&2; exit "$status"' ERR

printf '[Demo 1/7] 场景生成；输出：%s\n' "$run_dir"
PORTABLE_RUN_NAME="$RUN_NAME" PORTABLE_NO_TIMESTAMP=1 "${uv_python[@]}" scripts/run.py \
    --scene-config "$SCENE_CONFIG" --llm-config "$LLM_CONFIG" --until usd

stage="导航地图"
printf '[Demo 2/7] 第 %s 层导航地图\n' "$FLOOR"
"$ISAAC_SIM/python.sh" scripts/build_navigation.py \
    --scene "$run_dir/floor_$FLOOR/scene.json" --usd "$run_dir/scene.usda" \
    --config "$NAV_CONFIG" --output "$nav_dir"

stage="轨迹采样"
printf '[Demo 3/7] 轨迹采样与终点可见性检查\n'
asset_args=()
if [[ -n "$asset_metadata" ]]; then
    asset_args=(--asset-metadata "$asset_metadata")
fi
"$ISAAC_SIM/python.sh" scripts/sample_navigation.py \
    --navigation "$nav_dir" --config "$SAMPLING_CONFIG" "${asset_args[@]}" \
    --observation-config "$OBSERVATION_CONFIG" --output "$tasks_dir"
if [[ ! -s "$tasks_dir/episodes.jsonl" ]]; then
    printf '[Demo] 没有成功轨迹，停止后续步骤；请检查 %s/sampling_report.json。\n' "$tasks_dir" >&2
    exit 1
fi

stage="第一视角观测"
printf '[Demo 4/7] 第一视角 RGB、深度与目标掩码\n'
"$ISAAC_SIM/python.sh" scripts/render_navigation.py \
    --tasks "$tasks_dir" --config "$OBSERVATION_CONFIG" --output "$obs_dir"

stage="导航指令"
printf '[Demo 5/7] 路线与目标指令\n'
"${uv_python[@]}" scripts/generate_navigation_instructions.py \
    --tasks "$tasks_dir" --observations "$obs_dir" --llm-config "$LLM_CONFIG" \
    --language "$LANGUAGE" --max-frames 30 --output "$inst_dir"

stage="数据集导出"
printf '[Demo 6/7] 导出 VLN 数据集\n'
"${uv_python[@]}" scripts/export_navigation_dataset.py \
    --source "$tasks_dir" "$obs_dir" "$inst_dir" --output "$dataset_dir"

stage="数据集校验"
printf '[Demo 7/7] 校验数据集\n'
"${uv_python[@]}" scripts/export_navigation_dataset.py --verify "$dataset_dir"
printf '[Demo] 全部完成。场景：%s/scene.usda；数据集：%s\n' "$run_dir" "$dataset_dir"
