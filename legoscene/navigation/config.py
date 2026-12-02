"""Navigation body, map and independent observation configuration."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..assets.models import MetadataModel, Point3, Positive


class CollisionProxy(MetadataModel):
    type: Literal["cylinder"] = "cylinder"
    radius_m: Positive
    height_m: Positive


class AgentConfig(MetadataModel):
    id: str = Field(min_length=1)
    posture: Literal["standing"] = "standing"
    collision_proxy: CollisionProxy
    horizontal_margin_m: float = Field(default=.03, ge=0)
    vertical_margin_m: float = Field(default=.03, ge=0)


class MapConfig(MetadataModel):
    resolution_m: Positive = .05


class NavigationConfig(MetadataModel):
    agent: AgentConfig
    navigation: MapConfig = Field(default_factory=MapConfig)

    def identity(self):
        value = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(value.encode()).hexdigest()


def load_navigation_config(path):
    return NavigationConfig.model_validate_json(Path(path).read_text())


class CameraConfig(MetadataModel):
    offset_m: Point3
    rotation_rpy_deg: Point3 = (0., 0., 0.)
    resolution: tuple[Annotated[int, Field(gt=0, strict=True)], Annotated[int, Field(gt=0, strict=True)]] = (224, 224)
    horizontal_fov_deg: float = Field(default=90., gt=0, lt=180)
    clipping_range_m: tuple[Positive, Positive] = (.01, 20.)

    @model_validator(mode="after")
    def validate_clipping(self):
        if self.clipping_range_m[0] >= self.clipping_range_m[1]:
            raise ValueError("Camera near clipping distance must be smaller than far distance")
        return self


class ObservationConfig(MetadataModel):
    agent_id: str = Field(min_length=1)
    camera: CameraConfig
    goal_min_visible_pixels: int = Field(default=64, ge=1, strict=True)

    @model_validator(mode="after")
    def validate_visibility_threshold(self):
        if self.goal_min_visible_pixels > self.camera.resolution[0] * self.camera.resolution[1]:
            raise ValueError("Goal visibility threshold exceeds the image pixel count")
        return self

    def identity(self):
        value = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(value.encode()).hexdigest()
