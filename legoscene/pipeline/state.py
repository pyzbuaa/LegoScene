"""Configuration, runtime dependencies and state for the implemented stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, TypedDict


@dataclass
class PipelineConfig:
    query: str = "a living room"
    portable_requirement: Optional[str] = None
    portable_floors: int = 2
    portable_area: Optional[float] = None
    experimental_average_room_size: int = 3
    portable_output_dir: str = "llm_planning_output"
    portable_outline_seed: Optional[int] = None
    portable_outline_json_path: Optional[str] = None
    portable_default_floor_design: str = "warm oak hardwood, matte"
    portable_default_wall_design: str = "soft beige drywall, smooth"
    portable_layout_json_path: Optional[str] = None
    portable_layout_png_path: Optional[str] = None
    portable_nodes_json_path: Optional[str] = None
    portable_program_json_path: Optional[str] = None
    portable_core_snap_to_boundary: bool = True
    portable_topology_json_path: Optional[str] = None
    portable_topology_workers: Optional[int] = None
    portable_stage2_grid_size: float = 1.0
    procthor_seed_radius: int = 2
    seed_growth_trials: int = 2000
    seed_growth_min_width_cells: int = 1
    seed_growth_max_aspect_ratio: Optional[float] = None
    seed_growth_max_retries: int = 3
    llm_config_path: str = "config/llm.json"
    scene_config_path: Optional[str] = None
    empty_building: bool = False
    log_level: str = "INFO"
    recursion_limit: int = 1000
    portable_floor_height: Optional[float] = None
    random_seed: Optional[int] = 42
    random_selection: bool = False
    use_constraint: bool = True
    used_assets: list = field(default_factory=list)


@dataclass
class Resources:
    llm: Any = None
    assets: Any = None
    scene_config: Any = None
    mansion: Any = None


@dataclass
class PipelineState:
    config: PipelineConfig
    portable: Dict[str, Any] = field(default_factory=dict)
    resources: Resources = field(default_factory=Resources)
    scene: Dict[str, Any] = field(default_factory=dict)
    artifacts_dir: Optional[str] = None


class GraphState(TypedDict):
    pipeline: PipelineState


def make_config(
    requirement: str,
    floors: int = 2,
    area: float = 200.0,
    output_dir: str = "llm_planning_output",
    **kwargs,
) -> PipelineConfig:
    return PipelineConfig(
        query=requirement,
        portable_requirement=requirement,
        portable_floors=floors,
        portable_area=area,
        portable_output_dir=output_dir,
        **kwargs,
    )
