"""Resolve parameters and construct local geometry without a USD dependency."""

from random import Random

from .models import PARAMETER_MODELS, ParameterChoices, ParameterRange, Part, Passage, ProceduralObject, SupportSurface


def generate_objects(config):
    rng = Random(config.seed)
    objects = []
    for spec in config.objects:
        placements = spec.placement if isinstance(spec.placement, list) else [spec.placement]
        for index, placement in enumerate(placements):
            values = {}
            for name, value in sorted(spec.parameters.items()):
                if isinstance(value, ParameterRange):
                    value = rng.uniform(*value.range)
                elif isinstance(value, ParameterChoices):
                    value = rng.choice(value.choices)
                values[name] = value
            parameters = PARAMETER_MODELS[spec.type].model_validate(values)
            passages = []
            if spec.type == "table":
                p = parameters
                width, depth = p.opening_width_m + 2 * p.leg_thickness_m, p.depth_m
                height = p.clear_height_m + p.top_thickness_m
                parts = [Part(name="top", center_m=(0, 0, p.clear_height_m + p.top_thickness_m / 2),
                              dimensions_m=(width, depth, p.top_thickness_m), material="wood")]
                for xsign, ysign in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    parts.append(Part(name=f"leg_{len(parts)}", center_m=(
                        xsign * (width - p.leg_thickness_m) / 2,
                        ysign * (depth - p.leg_thickness_m) / 2, p.clear_height_m / 2),
                        dimensions_m=(p.leg_thickness_m, p.leg_thickness_m, p.clear_height_m), material="metal"))
                passages = [Passage(center_m=(0, 0, p.clear_height_m / 2),
                                    dimensions_m=(p.opening_width_m, depth, p.clear_height_m))]
            else:
                width, depth, height = parameters.width_m, parameters.depth_m, parameters.height_m
                parts = [Part(name="body", center_m=(0, 0, height / 2), dimensions_m=(width, depth, height),
                              material="rubber" if spec.type == "threshold" else "wood")]
            objects.append(ProceduralObject(
                id=f"{spec.id}_{index}" if isinstance(spec.placement, list) else spec.id,
                type=spec.type, parameters=parameters.model_dump(), placement=placement,
                dimensions_m=(width, depth, height), parts=parts, passages=passages,
                support_surfaces=[SupportSurface(z_m=height, polygon_m=[
                    (-width / 2, -depth / 2), (width / 2, -depth / 2),
                    (width / 2, depth / 2), (-width / 2, depth / 2),
                ])],
            ))
    return objects
