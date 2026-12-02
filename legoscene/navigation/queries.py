"""USD floor geometry and PhysX queries; import runtime APIs only when used."""

import math
from contextlib import contextmanager

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union


PROBE_PATH = "/LegoSceneNavigationProbe"
FLOOR_TOLERANCE_M = .001
BODY_BOTTOM_OFFSET_M = .0001
PROBE_SIDES = 32


@contextmanager
def physics_queries(stage, scene, config):
    """Initialize static PhysX queries, retaining all edits in the session layer."""
    from omni.physx import get_physx_interface, get_physx_simulation_interface
    from pxr import UsdUtils

    original_target = stage.GetEditTarget()
    stage.SetEditTarget(stage.GetSessionLayer())
    cache = UsdUtils.StageCache.Get()
    owns_cache_entry = not cache.GetId(stage).IsValid()
    stage_id = cache.Insert(stage)
    simulation = get_physx_simulation_interface()
    errors = []
    subscription = get_physx_interface().get_error_event_stream().create_subscription_to_push(
        lambda event: errors.append(str(event.payload)))
    attached = False
    probe_created = False
    try:
        queries = PhysxQueries(stage, scene, config)
        probe_created = True
        attached = simulation.attach_stage(stage_id.ToLongInt())
        if not attached:
            raise ValueError("PhysX could not attach the USD stage")
        simulation.simulate(1 / 60, 0)
        simulation.fetch_results()
        if errors:
            raise ValueError("PhysX initialization errors: " + "; ".join(errors))
        queries.verify_ready()
        yield queries
        if errors:
            raise ValueError("PhysX query errors: " + "; ".join(errors))
    finally:
        if probe_created:
            if not stage.RemovePrim(queries.prim_path):
                raise ValueError("Could not remove the temporary navigation probe")
        stage.SetEditTarget(original_target)
        if attached:
            simulation.detach_stage()
        subscription.unsubscribe()
        if owns_cache_entry:
            cache.Erase(stage_id)


def inspect_floor(stage, scene):
    """Require static colliders and extract actual horizontal floor top faces."""
    from pxr import Usd, UsdGeom, UsdPhysics

    if UsdGeom.GetStageUpAxis(stage) != "Z" or not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
        raise ValueError("Navigation requires a meter-scale, Z-up scene")
    elevation = float(scene["elevation_m"])
    root = stage.GetPrimAtPath(f"/World/Floor_{scene['floor_index']}")
    if not root:
        raise ValueError("Selected floor is missing from USD")
    colliders = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
            raise ValueError(f"Fixed-scene maps require static bodies: {prim.GetPath()}")
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            colliders.append(str(prim.GetPath()))
    for group in ("Objects", "Procedural"):
        container = stage.GetPrimAtPath(str(root.GetPath()) + "/" + group)
        if container:
            for item in container.GetChildren():
                prefix = str(item.GetPath()) + "/"
                if not any(path == str(item.GetPath()) or path.startswith(prefix) for path in colliders):
                    raise ValueError(f"Object has no enabled collision shapes: {item.GetPath()}")
    floors, patches = [], []
    transforms = UsdGeom.XformCache()
    for index, room in enumerate(scene["rooms"]):
        if room.get("type", "").lower() in {"stair", "elevator"}:
            continue
        path = f"{root.GetPath()}/Structure/Room_{index}/Floor"
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Mesh) or path not in colliders:
            raise ValueError(f"Missing enabled floor mesh: {path}")
        mesh = UsdGeom.Mesh(prim)
        matrix = transforms.GetLocalToWorldTransform(prim)
        points = [matrix.Transform(point) for point in mesh.GetPointsAttr().Get()]
        if not points or any(point[2] > elevation + FLOOR_TOLERANCE_M for point in points):
            raise ValueError(f"Support floor contains geometry above the navigation plane: {path}")
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        offset = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = [points[i] for i in indices[offset:offset + count]]
            offset += count
            if all(abs(point[2] - elevation) <= FLOOR_TOLERANCE_M for point in face):
                polygon = Polygon([(point[0], point[1]) for point in face])
                if polygon.area > 1e-10:
                    if not polygon.is_valid:
                        raise ValueError(f"Invalid floor face: {path}")
                    patches.append(polygon)
        floors.append(path)
    support = unary_union(patches)
    if support.is_empty or not support.is_valid:
        raise ValueError("No valid horizontal support at the selected floor elevation")
    return support, floors, colliders


class PhysxQueries:
    """Query a static scene with a conservative polygonal cylinder proxy.

    The probe has no CollisionAPI and cannot collide with itself. Its shape is
    read by overlap_shape/sweep_shape; no source USD layer is edited.
    """

    def __init__(self, stage, scene, config, *, interface=None):
        from pxr import Gf, PhysicsSchemaTools, UsdGeom

        self.support, self.floor_paths, colliders = inspect_floor(stage, scene)
        self.elevation = float(scene["elevation_m"])
        if interface is None:
            from omni.physx import get_physx_scene_query_interface

            interface = get_physx_scene_query_interface()
        self.interface = interface
        if stage.GetPrimAtPath(PROBE_PATH):
            raise ValueError(f"Reserved navigation probe path already exists: {PROBE_PATH}")
        agent = config.agent
        radius = agent.collision_proxy.radius_m + agent.horizontal_margin_m
        height = agent.collision_proxy.height_m + agent.vertical_margin_m
        # Circumscribe the requested circle, rather than underestimate it.
        vertex_radius = radius / math.cos(math.pi / PROBE_SIDES)
        xy = [(vertex_radius * math.cos(2 * math.pi * i / PROBE_SIDES),
               vertex_radius * math.sin(2 * math.pi * i / PROBE_SIDES)) for i in range(PROBE_SIDES)]
        self.footprint = Polygon(xy)
        bottom = BODY_BOTTOM_OFFSET_M
        if height <= bottom:
            raise ValueError("Agent height must exceed the numerical floor-contact tolerance")
        probe = UsdGeom.Mesh.Define(stage, PROBE_PATH)
        probe.CreatePointsAttr([(x, y, z) for z in (bottom, height) for x, y in xy])
        probe.CreateFaceVertexCountsAttr([PROBE_SIDES, PROBE_SIDES] + [4] * PROBE_SIDES)
        faces = list(reversed(range(PROBE_SIDES))) + list(range(PROBE_SIDES, 2 * PROBE_SIDES))
        for i in range(PROBE_SIDES):
            j = (i + 1) % PROBE_SIDES
            faces.extend((i, j, j + PROBE_SIDES, i + PROBE_SIDES))
        probe.CreateFaceVertexIndicesAttr(faces)
        probe.CreateSubdivisionSchemeAttr("none")
        probe.CreateVisibilityAttr("invisible")
        self.transform = probe.AddTranslateOp()
        self.prim_path = probe.GetPath()
        self.path = PhysicsSchemaTools.encodeSdfPath(probe.GetPath())
        self.vector = Gf.Vec3f
        self.metadata = {
            "query_backend": "PhysX scene queries",
            "collision_queries_verified": False,
            "enabled_collider_count": len(colliders),
            "support_floor_paths": self.floor_paths,
            "proxy_approximation": f"circumscribed {PROBE_SIDES}-sided convex prism",
            "body_bottom_offset_m": bottom,
            "floor_tolerance_m": FLOOR_TOLERANCE_M,
            "sweep_ignores_verified_support_floors": True,
            "scene_state": "static authored poses; enabled rigid bodies rejected",
        }

    def _place(self, position):
        self.transform.Set((float(position[0]), float(position[1]), self.elevation))

    def check_support(self, position):
        footprint = translate(self.footprint, *position)
        if not self.support.covers(footprint):
            return False
        return self._has_floor(position)

    def _has_floor(self, position):
        supported = False

        def report(hit):
            nonlocal supported
            if (hit.collision in self.floor_paths
                    and abs(hit.position[2] - self.elevation) <= FLOOR_TOLERANCE_M
                    and hit.normal[2] > .99):
                supported = True
                return False
            return True

        # Furniture may touch the floor and tie for the closest hit. Only the
        # designated floor meshes provide support; body overlap checks furniture.
        self.interface.raycast_all(
            self.vector(*position, self.elevation + .01), self.vector(0, 0, -1), .02, report, True)
        return supported

    def is_pose_free(self, position):
        if not self.check_support(position):
            return False
        self._place(position)
        return not self.interface.overlap_shape_any(*self.path)

    def is_motion_free(self, start, end):
        # The footprint swept along this straight edge must stay on the floor.
        area = unary_union([translate(self.footprint, *p) for p in (start, end)]).convex_hull
        if not self.support.covers(area):
            return False
        delta = np.asarray(end) - start
        distance = float(np.linalg.norm(delta))
        if not distance:
            return self.is_pose_free(start)
        self._place(start)
        direction = self.vector(float(delta[0] / distance), float(delta[1] / distance), 0)
        # Check both directions before storing an undirected graph edge.
        if self._sweep_blocked(direction, distance):
            return False
        self._place(end)
        return not self._sweep_blocked(-direction, distance)

    def _sweep_blocked(self, direction, distance):
        blocked = False

        def report(hit):
            nonlocal blocked
            # Convex sweeps can report distance-zero floor contact even when
            # overlap is clear. Support coverage was checked separately; these
            # meshes were verified to contain no geometry above this plane.
            if hit.collision not in self.floor_paths:
                blocked = True
                return False
            return True

        self.interface.sweep_shape_all(*self.path, direction, distance, report, True)
        return blocked

    def verify_ready(self):
        """Fail if USD floors did not become queryable PhysX colliders."""
        for polygon in getattr(self.support, "geoms", [self.support]):
            point = polygon.representative_point()
            if not self._has_floor((point.x, point.y)):
                raise ValueError("PhysX ground query failed; collision initialization is incomplete")
        self.metadata["collision_queries_verified"] = True
