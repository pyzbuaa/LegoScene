"""Placement placeholders and shared object-overlap checks."""

from __future__ import annotations

from shapely.geometry import Polygon


def overlaps(a, b):
    a_top = a["base_z_m"] + a["dimensions_m"][2]
    b_top = b["base_z_m"] + b["dimensions_m"][2]
    return (
        min(a_top, b_top) > max(a["base_z_m"], b["base_z_m"]) + 1e-5
        and Polygon(a["footprint_m"]).intersection(Polygon(b["footprint_m"])).area > 1e-7
    )


def place_wall_objects(scene, room, objects, floor_objects, llm, directory, settings, *, report=None):
    """Reserved wall-placement interface; placement is currently disabled."""
    return []


def place_surface_objects(scene, parents, catalog, settings):
    """Reserved surface-placement interface; placement is currently disabled."""
    return []
