"""Template requests, resolved dimensions and local-coordinate geometry."""

from typing import Literal

from pydantic import Field, model_validator

from ..assets.models import Dimensions, MetadataModel, Point3, Positive


class ParameterRange(MetadataModel):
    range: tuple[Positive, Positive]

    @model_validator(mode="after")
    def validate_order(self):
        if self.range[0] > self.range[1]:
            raise ValueError("parameter range must be ordered")
        return self


class ParameterChoices(MetadataModel):
    choices: list[Positive] = Field(min_length=1)


class TableParams(MetadataModel):
    clear_height_m: Positive = .45
    opening_width_m: Positive = .8
    depth_m: Positive = 1.2
    top_thickness_m: Positive = .06
    leg_thickness_m: Positive = .06

    @model_validator(mode="after")
    def validate_legs(self):
        if self.depth_m <= 2 * self.leg_thickness_m:
            raise ValueError("table depth must exceed twice the leg thickness")
        return self


class BoxParams(MetadataModel):
    width_m: Positive = .8
    depth_m: Positive = .6
    height_m: Positive = .25


class ThresholdParams(MetadataModel):
    width_m: Positive = .8
    depth_m: Positive = .15
    height_m: Positive = .08


PARAMETER_MODELS = {"table": TableParams, "box": BoxParams, "threshold": ThresholdParams}


class PlacementSpec(MetadataModel):
    floor: int = Field(default=1, ge=1)
    room_id: str = Field(min_length=1)
    position_xy_m: tuple[float, float] | None = None
    door_id: str | None = Field(default=None, min_length=1)
    yaw_deg: float = 0

    @model_validator(mode="after")
    def validate_mode(self):
        if (self.position_xy_m is None) == (self.door_id is None):
            raise ValueError("specify either position_xy_m or door_id")
        if self.door_id is not None and self.yaw_deg != 0:
            raise ValueError("door-anchored orientation is determined by the wall")
        return self


class ObjectSpec(MetadataModel):
    id: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    type: Literal["table", "box", "threshold"]
    parameters: dict[str, Positive | ParameterRange | ParameterChoices] = Field(default_factory=dict)
    placement: PlacementSpec | list[PlacementSpec]

    @model_validator(mode="after")
    def validate_template(self):
        unknown = self.parameters.keys() - PARAMETER_MODELS[self.type].model_fields.keys()
        if unknown:
            raise ValueError(f"unknown {self.type} parameters: {sorted(unknown)}")
        placements = self.placement if isinstance(self.placement, list) else [self.placement]
        if not placements:
            raise ValueError("placement list cannot be empty")
        if any((self.type == "threshold") != (p.door_id is not None) for p in placements):
            raise ValueError("threshold requires a door anchor; table and box require coordinates")
        return self


class ProceduralConfig(MetadataModel):
    seed: int = 0
    objects: list[ObjectSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ids(self):
        ids = [name for spec in self.objects for name in (
            [f"{spec.id}_{index}" for index in range(len(spec.placement))]
            if isinstance(spec.placement, list) else [spec.id]
        )]
        if len(ids) != len(set(ids)):
            raise ValueError("procedural instance IDs must be unique")
        return self


class Part(MetadataModel):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    center_m: Point3
    dimensions_m: Dimensions
    material: Literal["wood", "metal", "rubber"]


class Passage(MetadataModel):
    center_m: Point3
    dimensions_m: Dimensions
    axis: Literal["+Y"] = "+Y"


class SupportSurface(MetadataModel):
    z_m: float
    polygon_m: list[tuple[float, float]] = Field(min_length=3)


class ProceduralObject(MetadataModel):
    id: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    type: Literal["table", "box", "threshold"]
    parameters: dict[str, float]
    placement: PlacementSpec
    dimensions_m: Dimensions
    parts: list[Part] = Field(min_length=1)
    passages: list[Passage] = Field(default_factory=list)
    support_surfaces: list[SupportSurface] = Field(default_factory=list)
    position_m: Point3 | None = None
    yaw_deg: float = 0
