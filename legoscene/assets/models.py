"""Asset metadata inspired by RoboHome's AssetRecord, without backend admission."""

from __future__ import annotations

import math
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Point3 = tuple[float, float, float]
Dimensions = tuple[Positive, Positive, Positive]
Mount = Literal["FLOOR", "WALL", "CEILING", "SURFACE", "FREE"]


def normalize_label(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").replace("-", " ").split())


class MetadataModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class GeometryMetadata(MetadataModel):
    source_prim_path: str
    meters_per_unit: Positive
    up_axis: Literal["Y", "Z"]
    bbox_min_m: Point3
    bbox_max_m: Point3
    # Row-major storage, column-vector multiplication; includes the bottom-center anchor.
    source_to_canonical: tuple[float, ...] = Field(min_length=16, max_length=16)
    support_surfaces: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_geometry(self):
        if any(low >= high for low, high in zip(self.bbox_min_m, self.bbox_max_m)):
            raise ValueError("geometry bbox must have positive extent")
        matrix = self.source_to_canonical
        if matrix[12:] != (0.0, 0.0, 0.0, 1.0):
            raise ValueError("source_to_canonical must be an affine 4x4 matrix")
        return self


class PlacementMetadata(MetadataModel):
    mount: Mount | None = None
    mount_source: str = "unknown"
    functional_front_axis: Literal["+X", "-X", "+Y", "-Y"] | None = None
    front_source: str = "unknown"
    front_review_status: Literal["UNREVIEWED", "AUTO_REVIEWED", "CONFIRMED"] = "UNREVIEWED"

    @model_validator(mode="after")
    def validate_front(self):
        if self.front_review_status in {"CONFIRMED", "AUTO_REVIEWED"} and (
            self.functional_front_axis is None or self.front_source == "unknown"
        ):
            raise ValueError("confirmed front requires an axis and source")
        return self


class AssetRecord(MetadataModel):
    asset_id: str = Field(min_length=1)
    source: str = "ArtVIP"
    source_license: str = "Apache-2.0"
    usd_path: str
    content_hash: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    display_name: str = Field(min_length=1)
    description: str = ""
    annotation_evidence: str | None = None
    category: str = "unknown"
    category_source: Literal["path_hint", "multiview", "manual", "upstream", "unknown"] = "unknown"
    tags: list[str] = Field(default_factory=list)
    style_tags: list[str] = Field(default_factory=list)
    dimensions_m: Dimensions | None = None
    dimension_source: Literal["MEASURED", "UPSTREAM", "CATEGORY_MEDIAN", "DEFAULT"] | None = None
    geometry_metadata: GeometryMetadata | None = None
    placement_metadata: PlacementMetadata = Field(default_factory=PlacementMetadata)
    dependencies: list[str] = Field(default_factory=list)
    checks: dict[str, Literal["NOT_CHECKED", "PASSED", "FAILED"]] = Field(default_factory=dict)
    admission_status: Literal["COLD", "ACTIVE", "REJECTED"] = "COLD"
    issues: list[str] = Field(default_factory=list)

    @field_validator("usd_path")
    @classmethod
    def validate_relative_path(cls, value):
        path = PurePosixPath(value)
        if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
            raise ValueError("usd_path must be relative to the asset root")
        if path.suffix.casefold() not in {".usd", ".usda", ".usdc", ".usdz"}:
            raise ValueError("usd_path must name a USD file")
        return value

    @field_validator("category")
    @classmethod
    def normalize_category(cls, value):
        return normalize_label(value) or "unknown"

    @model_validator(mode="after")
    def validate_dimensions(self):
        if (self.dimensions_m is None) != (self.dimension_source is None):
            raise ValueError("dimensions_m and dimension_source must be provided together")
        if self.geometry_metadata is not None:
            if self.dimensions_m is None:
                raise ValueError("geometry_metadata requires dimensions_m")
            geometry = self.geometry_metadata
            if any(not math.isclose(high - low, size, rel_tol=1e-6, abs_tol=1e-8)
                   for low, high, size in zip(geometry.bbox_min_m, geometry.bbox_max_m, self.dimensions_m)):
                raise ValueError("dimensions_m must match the canonical bbox")
        return self


class AssetManifest(MetadataModel):
    schema_version: Literal["legoscene.assets.v1"] = "legoscene.assets.v1"
    source: Literal["ArtVIP", "Objaverse-THOR"] = "ArtVIP"
    source_root: str = Field(min_length=1)
    assets: list[AssetRecord]

    @model_validator(mode="after")
    def validate_unique_ids(self):
        ids = [record.asset_id for record in self.assets]
        if len(ids) != len(set(ids)):
            raise ValueError("asset IDs must be unique")
        return self


class AssetQuery(MetadataModel):
    asset_id: str | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    style_tags: list[str] = Field(default_factory=list)
    mount: Mount | None = None
    max_dimensions_m: Dimensions | None = None
    target_dimensions_m: Dimensions | None = None
    allow_rotation: bool = True
    include_cold: bool = True
    limit: int = Field(default=5, ge=1, le=256)


class RetrievalResult(MetadataModel):
    record: AssetRecord
    score: float
    dimensional_status: Literal["unknown", "not_checked", "metadata_match"]
    # Discovery does not certify source loading, placement, collision or physics.
    admitted: Literal[False] = False
