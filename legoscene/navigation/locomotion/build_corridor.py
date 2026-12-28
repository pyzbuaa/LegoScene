"""Construct convex cells and certify body clearance against USD collision geometry."""
import itertools

import numpy as np
from scipy.spatial import ConvexHull

EDGES = [(i, j) for i in range(8) for j in range(i) if (i ^ j) in (1, 2, 4)]
COLORS = ['#21a675', '#21a5dc', '#e1a82c', '#9464ca', '#e07751', '#517ec2', '#c95c97']


def prism(name, label, xy_bounds, gradient, intercept, band=(.24, .58)):
    """Axis-aligned XY rectangle with parallel sloped Z faces: six halfspaces."""
    x0, x1, y0, y1 = xy_bounds
    gx, gy = gradient
    a = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [-gx, -gy, 1], [gx, gy, -1]]
    b = [x1, -x0, y1, -y0, intercept + band[1], -intercept - band[0]]
    vertices = [[x, y, gx*x + gy*y + intercept + h]
                for x in (x0, x1) for y in (y0, y1) for h in band]
    return dict(id=name, label=label, A=a, b=b, vertices=vertices,
                terrain_gradient_xy=list(gradient), terrain_intercept_m=intercept,
                root_height_band_m=list(band))


def collision_geometry(scene):
    """Use composed collision prims, including instance proxies and convex cooking."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(scene))
    transform_cache = UsdGeom.XformCache()
    objects, supports = [], []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        transform = transform_cache.GetLocalToWorldTransform(prim)
        from pxr import Gf
        if prim.GetTypeName() == 'Cube':
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            local = list(itertools.product((-half, half), repeat=3))
            points = np.array([transform.Transform(Gf.Vec3d(*p)) for p in local], float)
            hull = ConvexHull(points)
            triangles = points[hull.simplices]
            closed = True
        elif prim.GetTypeName() == 'Mesh':
            mesh = UsdGeom.Mesh(prim)
            points = np.array([transform.Transform(Gf.Vec3d(*map(float, p))) for p in mesh.GetPointsAttr().Get()], float)
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approximation == 'convexHull':
                hull = ConvexHull(points)
                triangles = points[hull.simplices]
                closed = True
            elif approximation in (None, 'none'):
                indices, counts = list(mesh.GetFaceVertexIndicesAttr().Get()), list(mesh.GetFaceVertexCountsAttr().Get())
                faces, start = [], 0
                for count in counts:
                    face = indices[start:start+count]; start += count
                    faces.extend([[face[0], face[i], face[i+1]] for i in range(1, count-1)])
                triangles = points[np.asarray(faces)]
                from collections import Counter
                edges = Counter(tuple(sorted((f[i], f[(i+1)%3]))) for f in faces for i in range(3))
                closed = bool(edges) and all(v == 2 for v in edges.values())
            else:
                raise ValueError(f'Unsupported collision cooking: {prim.GetPath()} / {approximation}')
        else:
            raise ValueError(f'Unsupported collider {prim.GetTypeName()}')
        item = dict(path=str(prim.GetPath()), triangles=triangles, closed=closed,
                    low=points.min(0), high=points.max(0))
        objects.append(item)
        if '/Stairs/' in item['path']:
            supports.append(dict(name=prim.GetName(), low=item['low'].tolist(), high=item['high'].tolist()))
    return objects, supports


def clips_triangle(triangle, equations):
    polygon = list(triangle)
    for plane in equations:
        if not polygon:
            return False
        output = []
        for p, q in zip(polygon, polygon[1:] + polygon[:1]):
            fp, fq = p @ plane[:3] + plane[3], q @ plane[:3] + plane[3]
            if fp <= 1e-8:
                output.append(p)
            if (fp < -1e-8 and fq > 1e-8) or (fp > 1e-8 and fq < -1e-8):
                output.append(p + (q-p) * fp/(fp-fq))
        polygon = output
    return bool(polygon)


def inside_closed_mesh(point, triangles):
    """Parity ray test, grouping coincident shared-edge hits."""
    direction = np.array([1., .371391, .253117])
    edge1, edge2 = triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]
    cross = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
    determinant = np.einsum('ij,ij->i', edge1, cross)
    good = abs(determinant) > 1e-10
    inv = np.divide(1., determinant, out=np.zeros_like(determinant), where=good)
    offset = point-triangles[:,0]
    u = np.einsum('ij,ij->i', offset, cross)*inv
    q = np.cross(offset, edge1)
    v = q @ direction * inv
    distance = np.einsum('ij,ij->i', edge2, q)*inv
    hits = np.sort(distance[good & (u>=-1e-9) & (v>=-1e-9) & (u+v<=1+1e-9) & (distance>1e-9)])
    return bool(len(hits) and (1 + np.count_nonzero(np.diff(hits)>1e-6)) % 2)


def certify(cells, objects, extent):
    failures, counts = [], {}
    offsets = np.array(list(itertools.product(*[(-v, v) for v in extent])))
    for cell in cells:
        vertices = np.asarray(cell['vertices'])
        # Minkowski sum with the protected body envelope, exact for this box proxy.
        inflated = (vertices[:,None,:] + offsets[None,:,:]).reshape(-1,3)
        hull = ConvexHull(inflated)
        low, high = inflated.min(0), inflated.max(0)
        count = 0
        for obj in objects:
            if np.any(obj['high'] < low) or np.any(obj['low'] > high):
                continue
            triangles = obj['triangles']
            mask = np.all(triangles.max(1) >= low, axis=1) & np.all(triangles.min(1) <= high, axis=1)
            candidates = triangles[mask]
            count += len(candidates)
            # Long diagonal segments have a large axis-aligned bounding box.
            # A triangle wholly outside any one supporting plane cannot hit
            # the hull. Keep the exact clipping test for every other triangle.
            if len(candidates) >= 8:
                planes = hull.equations
                distances = candidates @ planes[:, :3].T + planes[:, 3]
                candidates = candidates[(distances.min(axis=1) <= 1.e-6).all(axis=1)]
            intersects = any(clips_triangle(t, hull.equations) for t in candidates)
            center = vertices.mean(0)
            if not intersects and obj['closed'] and np.all(center >= obj['low']) and np.all(center <= obj['high']):
                intersects = inside_closed_mesh(center, triangles)
            if intersects:
                failures.append({'cell_id':cell['id'], 'collider':obj['path']})
        counts[cell['id']] = count
    return dict(passed=not failures, collision_count=len(failures), collisions=failures,
                candidate_triangle_counts=counts, collider_count=len(objects),
                method='Convex-cell Minkowski box expansion; exact triangle clipping; closed-solid interior ray test',
                protected_geometry='root-centred yaw-independent body envelope; NOT articulated legs or contacts',
                physical_rollout_validated=False)
