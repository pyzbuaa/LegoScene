"""CPU-only Go2 envelope measurements from the asset and recorded physics poses.

Requires NumPy, SciPy and OpenUSD (pxr). No simulation or device is started.
The six distances describe the instantaneous union of rendered meshes and
colliders, expressed relative to the body root in a horizontal path frame.
"""

from pathlib import Path

import numpy as np

_LEGS = ("FL", "FR", "RL", "RR")
_FOOT_TOLERANCE_M = 1e-4


def _kinematics(stage, names, positions, root):
    from pxr import UsdPhysics
    from scipy.spatial.transform import Rotation

    def matrix(quaternion):
        return Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()

    # Joint coordinates in the rest asset are in each rigid body's local frame.
    joints = {}
    used = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parent, child = (rel.GetTargets() for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()))
        if len(parent) != 1 or len(child) != 1 or child[0].name in joints or child[0].name == "base":
            raise ValueError(f"Invalid Go2 joint tree at {prim.GetPath()}")
        rotation = matrix(joint.GetLocalRot0Attr().Get())
        if prim.IsA(UsdPhysics.RevoluteJoint):
            name = prim.GetName()
            if name not in names or name in used:
                raise ValueError(f"Missing or duplicate revolute joint {name}")
            used.add(name)
            axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
            rotation = rotation @ Rotation.from_euler(axis, positions[:, names.index(name)]).as_matrix()
        elif not prim.IsA(UsdPhysics.FixedJoint):
            raise ValueError(f"Unsupported Go2 joint {prim.GetPath()}")
        rotation = rotation @ matrix(joint.GetLocalRot1Attr().Get()).T
        t0 = np.asarray(joint.GetLocalPos0Attr().Get())
        t1 = np.asarray(joint.GetLocalPos1Attr().Get())
        joints[child[0].name] = (parent[0].name, rotation, t0 - rotation @ t1)
    if used != set(names):
        raise ValueError("Recorded joint names do not match the USD articulation")

    # Recordings use wxyz. The root translation is excluded from the envelope.
    links = {"base": (Rotation.from_quat(root[:, [4, 5, 6, 3]]).as_matrix(), np.zeros((len(root), 3)))}
    while joints:
        available = [name for name, (parent, _, _) in joints.items() if parent in links]
        if not available:
            raise ValueError("Disconnected or cyclic Go2 joint tree")
        for name in available:
            parent, rotation, offset = joints.pop(name)
            r, t = links[parent]
            links[name] = (r @ rotation, t + np.einsum("nij,nj->ni", r, np.broadcast_to(offset, t.shape)))
    return links


def _verify_feet(records, root, links):
    index = [i for i, row in enumerate(records) if "foot_xyz_m" in row]
    if not index:
        return
    actual = np.asarray([records[i]["foot_xyz_m"] for i in index], float)
    if actual.shape != (len(index), 4, 3) or not np.isfinite(actual).all():
        raise ValueError("Invalid measured foot positions")
    predicted = np.stack([links[f"{leg}_foot"][1][index] for leg in _LEGS], axis=1)
    predicted += root[index, None, :3]
    # Isaac's link order can differ from that of the recorded joint coordinates.
    distances = np.linalg.norm(actual[:, None] - predicted[:, :, None], axis=-1)
    labels = distances.argmin(axis=2)
    worst = distances.min(axis=2).max()
    if worst > _FOOT_TOLERANCE_M:
        raise ValueError(f"Go2 foot reconstruction error {worst * 1000:.4g} mm exceeds 0.1 mm")
    if not (np.sort(labels, axis=1) == np.arange(4)).all():
        raise ValueError("Go2 foot mapping is ambiguous")


def _projection(prim, axes):
    from pxr import UsdGeom
    from scipy.spatial import ConvexHull

    def dimension(key):
        value = float(prim.GetAttribute(key).Get())
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key} at {prim.GetPath()}")
        return value

    kind = prim.GetTypeName()
    if kind == "Mesh":
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError(f"Invalid Go2 mesh at {prim.GetPath()}")
        # Extrema of a linear projection are attained on the convex hull.
        hull = vertices[ConvexHull(vertices).vertices].T
        lo = np.empty(axes.shape[:2])
        hi = np.empty_like(lo)
        for i in range(0, len(axes), 64):
            dots = axes[i : i + 64] @ hull
            lo[i : i + 64] = dots.min(axis=2)
            hi[i : i + 64] = dots.max(axis=2)
        return lo, hi
    if kind == "Cube":
        half = np.abs(axes).sum(axis=2) * dimension("size") / 2
    elif kind == "Sphere":
        half = np.linalg.norm(axes, axis=2) * dimension("radius")
    elif kind == "Cylinder":
        axis = ("X", "Y", "Z").index(prim.GetAttribute("axis").Get())
        radial = np.linalg.norm(np.delete(axes, axis, axis=2), axis=2)
        half = radial * dimension("radius") + np.abs(axes[:, :, axis]) * dimension("height") / 2
    else:
        raise ValueError(f"Unsupported Go2 geometry {kind} at {prim.GetPath()}")
    return -half, half


def measure_envelopes(usd_path, joint_names, records, tangents_xy):
    """Return one six-sided metric envelope per frame for an articulated Go2.

    Tangents must be nonzero world XY path directions. Positive left is
    (-ty, tx), positive front is (tx, ty) and positive above is world Z.
    For a stationary or vertically moving interval the caller must supply a
    heading, e.g. the preceding path direction. No safety margin is added.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    names = list(joint_names)
    n = len(records)
    if not n or len(names) != 12 or len(set(names)) != 12:
        raise ValueError("Expected a nonempty recording and 12 unique Go2 joint names")
    root = np.asarray([row["root_state"][:7] for row in records], float)
    joints = np.asarray([row["joint_pos"] for row in records], float)
    tangent = np.asarray(tangents_xy, float)
    if (
        root.shape != (n, 7)
        or joints.shape != (n, 12)
        or tangent.shape != (n, 2)
        or not all(np.isfinite(x).all() for x in (root, joints, tangent))
        or np.any(np.abs(np.linalg.norm(root[:, 3:7], axis=1) - 1.0) > 1e-3)
    ):
        raise ValueError("Invalid recorded root, joint positions or path directions")
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths < 1e-8) or not np.isfinite(lengths).all():
        raise ValueError("Missing horizontal orientation for Go2 envelope")
    tx, ty = (tangent / lengths[:, None]).T
    frame = np.zeros((n, 3, 3))
    frame[:, 0, 0], frame[:, 0, 1] = tx, ty
    frame[:, 1, 0], frame[:, 1, 1] = -ty, tx
    frame[:, 2, 2] = 1.0

    stage = Usd.Stage.Open(str(Path(usd_path).resolve(strict=True)))
    if (
        not stage
        or not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
        or UsdGeom.GetStageUpAxis(stage) != "Z"
    ):
        raise ValueError("Expected a Z-up Go2 asset with units in metres")
    links = _kinematics(stage, names, joints, root)
    required = {"base"} | {f"{leg}_{link}" for leg in _LEGS for link in ("hip", "thigh", "calf", "foot")}
    heads = {"Head_upper", "Head_lower"}
    if not (required | heads) <= links.keys():
        raise ValueError("Incomplete Go2 body tree")
    _verify_feet(records, root, links)

    lo = np.full((n, 3), np.inf)
    hi = -lo
    cache = UsdGeom.XformCache()
    visuals = set()
    collisions = {name: 0 for name in links}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        collider = prim.HasAPI(UsdPhysics.CollisionAPI)
        if not collider and not prim.IsA(UsdGeom.Gprim):
            continue
        body = prim.GetParent()
        # The visual subtree itself can contain a second Xform called 'base'.
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body.GetName() not in links:
            raise ValueError(f"No articulated body for {prim.GetPath()}")
        name = body.GetName()
        if collider:
            collisions[name] += 1
        else:
            visuals.add(name)
        relative, reset = cache.ComputeRelativeTransform(prim, body)
        transform = np.asarray(relative, dtype=float).T
        if reset or not np.isfinite(transform).all() or abs(np.linalg.det(transform[:3, :3])) < 1e-15:
            raise ValueError(f"Invalid relative geometry transform at {prim.GetPath()}")
        r, t = links[name]
        axes = frame @ (r @ transform[:3, :3])
        center = np.einsum("nij,nj->ni", frame, t + r @ transform[:3, 3])
        lower, upper = _projection(prim, axes)
        lo = np.minimum(lo, center + lower)
        hi = np.maximum(hi, center + upper)
    if not required <= visuals or any(
        collisions[key] < (3 if key.endswith("_calf") else 1) for key in required | heads
    ):
        raise ValueError("Incomplete Go2 mesh or collider references")
    values = np.column_stack((hi[:, 1], -lo[:, 1], hi[:, 0], -lo[:, 0], hi[:, 2], -lo[:, 2]))
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Go2 geometry does not bound the recorded root")
    fields = ("left_m", "right_m", "front_m", "rear_m", "above_m", "below_m")
    return [dict(zip(fields, row)) for row in values.tolist()]
