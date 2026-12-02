"""Optional offline USD measurement; source layers are never rewritten."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

from .models import AssetRecord, GeometryMetadata


def require_usd():
    try:
        from pxr import Tf, Usd, UsdGeom, UsdUtils
    except ImportError as exc:
        raise RuntimeError("USD measurement requires: uv sync --extra assets") from exc
    return Tf, Usd, UsdGeom, UsdUtils


def measure_record(record: AssetRecord, root: Path) -> AssetRecord:
    Tf, Usd, UsdGeom, UsdUtils = require_usd()
    path = root / record.usd_path
    checks = dict(record.checks)
    issues = list(record.issues)
    updates = {}
    try:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
        dependencies = {str(layer.realPath) for layer in layers if layer.realPath}
        dependencies.update(str(asset) for asset in assets)
        relative_dependencies = []
        for dependency in sorted(dependencies):
            dependency_path = Path(dependency).resolve()
            relative_dependencies.append(
                dependency_path.relative_to(root).as_posix()
                if dependency_path.is_relative_to(root) else str(dependency_path)
            )
        updates["dependencies"] = relative_dependencies
        checks["dependencies"] = "FAILED" if unresolved else "PASSED"
        issues.extend("unresolved_dependency:" + str(value) for value in unresolved)
        if unresolved:
            raise ValueError("unresolved_usd_dependencies")
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError("usd_stage_open_failed")
        prim = stage.GetDefaultPrim()
        if not prim:
            raise ValueError("missing_default_prim")
        scale = float(UsdGeom.GetStageMetersPerUnit(stage))
        up_axis = str(UsdGeom.GetStageUpAxis(stage)).upper()
        if not math.isfinite(scale) or scale <= 0 or up_axis not in {"Y", "Z"}:
            raise ValueError("invalid_usd_units_or_up_axis")
        bbox = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
            useExtentsHint=False,
        ).ComputeWorldBound(prim).ComputeAlignedBox()
        minimum, maximum = tuple(bbox.GetMin()), tuple(bbox.GetMax())
        if any(not math.isfinite(low) or not math.isfinite(high) or high <= low
               for low, high in zip(minimum, maximum)):
            raise ValueError("empty_or_invalid_usd_bbox")
        rotation = ((1, 0, 0), (0, 1, 0), (0, 0, 1)) if up_axis == "Z" else (
            (1, 0, 0), (0, 0, -1), (0, 1, 0)
        )
        linear = [[value * scale for value in row] for row in rotation]
        corners = [tuple(sum(row[axis] * point[axis] for axis in range(3)) for row in linear)
                   for point in itertools.product(*zip(minimum, maximum))]
        low = tuple(min(point[axis] for point in corners) for axis in range(3))
        high = tuple(max(point[axis] for point in corners) for axis in range(3))
        anchor = ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2])
        matrix = tuple(value for axis, row in enumerate(linear) for value in (*row, -anchor[axis]))
        geometry = GeometryMetadata(
            source_prim_path=str(prim.GetPath()), meters_per_unit=scale, up_axis=up_axis,
            bbox_min_m=tuple(value - offset for value, offset in zip(low, anchor)),
            bbox_max_m=tuple(value - offset for value, offset in zip(high, anchor)),
            source_to_canonical=matrix + (0.0, 0.0, 0.0, 1.0),
        )
        updates.update(
            dimensions_m=tuple(b - a for a, b in zip(low, high)),
            dimension_source="MEASURED", geometry_metadata=geometry.model_dump(),
        )
        checks["geometry"] = "PASSED"
        if not stage.HasAuthoredMetadata("metersPerUnit"):
            issues.append("meters_per_unit_uses_usd_default")
        if not stage.HasAuthoredMetadata("upAxis"):
            issues.append("up_axis_uses_usd_default")
    except (Tf.ErrorException, ValueError, OSError) as exc:
        if checks.get("dependencies") == "NOT_CHECKED":
            checks["dependencies"] = "FAILED"
        checks["geometry"] = "FAILED"
        issues.append("usd_measurement_failed:" + str(exc))
    updates.update(checks=checks, issues=issues)
    return AssetRecord.model_validate({**record.model_dump(), **updates})
