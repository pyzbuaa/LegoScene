"""Load asset locations from a scene JSON configuration file."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .catalog import AssetCatalog
from .models import MetadataModel, Positive
from ..procedural.models import ProceduralConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ConfigPath = Annotated[str, Field(min_length=1, pattern=r"\S")]


class AssetConfig(MetadataModel):
    source: Literal["ArtVIP", "Objaverse-THOR"] = "ArtVIP"
    metadata: ConfigPath
    root: ConfigPath | None = None
    features: ConfigPath | None = None
    retrieval_threshold: float = Field(default=28, ge=0, le=100)
    retrieval_device: Literal["auto", "cpu", "cuda"] = "auto"

    @model_validator(mode="after")
    def validate_objaverse(self):
        if self.source == "Objaverse-THOR" and self.root is None:
            raise ValueError("Objaverse-THOR requires a raw asset root")
        return self


class GeometryConfig(MetadataModel):
    wall_thickness_m: Positive = .12
    floor_thickness_m: Positive = .15
    ceiling_thickness_m: Positive = .10
    door_single_width_m: Positive = 1.0
    door_double_width_m: Positive = 2.0
    door_height_m: Positive = 2.1
    door_frame_thickness_m: Positive = .04
    stair_width_m: Positive = 1.0
    stair_gap_m: Positive = .1
    stair_landing_m: Positive = 1.0
    stair_tread_m: Positive = .28
    stair_max_rise_m: Positive = .18
    stair_min_headroom_m: Positive = 2.0
    stair_guard_height_m: Positive = .9
    stair_guard_thickness_m: Positive = .04
    core_dimensions_m: tuple[Positive, Positive] | None = None

    @model_validator(mode="after")
    def validate_door_dimensions(self):
        if 2 * self.door_frame_thickness_m >= min(self.door_single_width_m, self.door_double_width_m):
            raise ValueError("Door frame leaves no clear opening width")
        if self.door_frame_thickness_m >= self.door_height_m:
            raise ValueError("Door frame leaves no clear opening height")
        if self.stair_landing_m < self.stair_width_m:
            raise ValueError("Stair landing depth must be at least the flight width")
        if 2 * self.stair_guard_thickness_m >= self.stair_gap_m:
            raise ValueError("Stair gap must fit both inner guards")
        return self


class PlacementConfig(MetadataModel):
    grid_m: Positive | None = None
    robot_radius_m: Positive = .225
    wall_clearance_m: Positive = .03
    object_gap_m: Positive = .10
    max_duration_s: Positive = 300
    branch_factor: int = Field(default=50, ge=1)
    repair_attempts: int = Field(default=3, ge=1, le=5)

    def grid_size_m(self, width_m, depth_m):
        if self.grid_m is not None:
            return self.grid_m
        return min(40, max(20, int(width_m * 100) // 20, int(depth_m * 100) // 20)) / 100


class LightingConfig(MetadataModel):
    spacing_m: Positive = 3.5
    intensity: Positive = 1500
    sky_intensity: float = Field(default=300, ge=0)


class BuildingConfig(MetadataModel):
    requirement: ConfigPath
    floors: int = Field(default=2,ge=1)
    area_m2: Positive = 200
    output_dir: ConfigPath = "llm_planning_output"
    outline_seed: int | None = None


class SceneConfig(MetadataModel):
    assets: AssetConfig | None = None
    procedural: ProceduralConfig | None = None
    building: BuildingConfig | None = None
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    placement: PlacementConfig = Field(default_factory=PlacementConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)

    @model_validator(mode="after")
    def validate_object_source(self):
        if self.assets is not None and self.procedural is not None:
            raise ValueError("assets and procedural object sources cannot be combined")
        return self


def load_scene_config(config_path: str | Path) -> SceneConfig:
    path = Path(config_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    config = SceneConfig.model_validate_json(path.read_text(encoding="utf-8"))
    if config.assets is not None:
        config.assets.metadata = str(path.parent / Path(config.assets.metadata).expanduser())
        if config.assets.root is not None:
            config.assets.root = str(path.parent / Path(config.assets.root).expanduser())
        if config.assets.features is not None:
            config.assets.features = str(path.parent / Path(config.assets.features).expanduser())
    return config


def load_asset_catalog(config_path: str | Path) -> AssetCatalog | None:
    config = load_scene_config(config_path)
    if config.assets is None:
        return None
    if config.assets.source == "Objaverse-THOR":
        from .objaverse import ObjaverseThorCatalog
        from .objaverse_retrieval import ObjaverseThorRetriever
        catalog = ObjaverseThorCatalog(config.assets.metadata, config.assets.root)
        features = config.assets.features or Path(config.assets.metadata).parent / "features"
        catalog.retriever = ObjaverseThorRetriever(catalog, features,
                                                  threshold=config.assets.retrieval_threshold,
                                                  device=config.assets.retrieval_device)
        return catalog
    catalog = AssetCatalog.from_json(config.assets.metadata, root=config.assets.root)
    if config.assets.features is not None:
        from .retrieval import MansionRetriever
        catalog.retriever = MansionRetriever(catalog, config.assets.features, metadata=config.assets.metadata,
                                             threshold=config.assets.retrieval_threshold,
                                             device=config.assets.retrieval_device)
    return catalog
