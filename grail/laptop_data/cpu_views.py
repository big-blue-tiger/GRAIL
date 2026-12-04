"""Render offline geometric previews of the USD link poses."""
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull

try:
    from numba import njit
except ImportError:
    njit = None


def _draw_triangles_numpy(projected, colors, image, depth_buffer):
    height, width = image.shape[:2]
    for triangle, color in zip(projected, colors):
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = triangle
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-9:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(height - 1, int(np.ceil(max(ay, by, cy))))
        if x0 > x1 or y0 > y1:
            continue
        px = np.arange(x0, x1 + 1)[None, :] + .5 - cx
        py = np.arange(y0, y1 + 1)[:, None] + .5 - cy
        u = ((by - cy) * px + (cx - bx) * py) / denominator
        v = ((cy - ay) * px + (ax - cx) * py) / denominator
        z = u * az + v * bz + (1. - u - v) * cz
        window = np.s_[y0:y1 + 1, x0:x1 + 1]
        depths = depth_buffer[window]
        visible = (u >= 0.) & (v >= 0.) & (u + v <= 1.) & (.015 < z) & (z < depths)
        depths[visible] = z[visible]
        image[window][visible] = color


def _draw_triangles_native(projected, colors, image, depth_buffer):
    height, width = depth_buffer.shape
    for i in range(len(projected)):
        triangle = projected[i]
        ax, ay, az = triangle[0]
        bx, by, bz = triangle[1]
        cx, cy, cz = triangle[2]
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-9:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(height - 1, int(np.ceil(max(ay, by, cy))))
        for y in range(y0, y1 + 1):
            py = y + .5 - cy
            for x in range(x0, x1 + 1):
                px = x + .5 - cx
                u = ((by - cy) * px + (cx - bx) * py) / denominator
                v = ((cy - ay) * px + (ax - cx) * py) / denominator
                if u >= 0. and v >= 0. and u + v <= 1.:
                    z = u * az + v * bz + (1. - u - v) * cz
                    if .015 < z < depth_buffer[y, x]:
                        depth_buffer[y, x] = z
                        for channel in range(image.shape[2]):
                            image[y, x, channel] = colors[i, channel]


draw_triangles = _draw_triangles_numpy if njit is None else njit(cache=True)(_draw_triangles_native)


def link_hull(prim, cache):
    inverse = np.asarray(cache.GetLocalToWorldTransform(prim).GetInverse())
    points = []
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(child)
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() in ("guide", "proxy"):
            continue
        vertices = UsdGeom.Mesh(child).GetPointsAttr().Get()
        if vertices is None or not len(vertices):
            continue
        relative = np.asarray(cache.GetLocalToWorldTransform(child)) @ inverse
        points.append(np.asarray(vertices) @ relative[:3, :3] + relative[3, :3])
    if not points:
        return None
    unique = np.unique(np.concatenate(points), axis=0)
    if len(unique) < 4 or np.linalg.matrix_rank(unique - unique[0], tol=1e-7) < 3:
        return None
    hull = ConvexHull(unique)
    return unique[hull.simplices], hull.equations[:, :3]


def box_hull(matrix):
    corners = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    points = corners @ matrix[:3, :3] + matrix[3, :3]
    hull = ConvexHull(points)
    return points[hull.simplices], hull.equations[:, :3]


class CpuViews:
    """Lightweight link hulls preserve the measured motion and occlusion."""

    def __init__(self, prims, stage, width=480, height=384):
        self.width, self.height = width, height
        cache = UsdGeom.XformCache()
        self.meshes = []
        for name, prim in prims.items():
            shape = link_hull(prim, cache)
            if shape is None:
                continue
            color = (161, 173, 191)
            if name.startswith("left_"):
                color = (120, 157, 177)
            elif name.startswith("right_hand_"):
                color = (222, 147, 83)
            elif name == "laptop_base":
                color = (61, 77, 95)
            elif name == "laptop_lid":
                color = (102, 132, 151)
            self.meshes.append((name, *shape, color))
        for name, color in (("desk", (169, 142, 111)), ("floor", (220, 224, 228))):
            prim = stage.GetPrimAtPath("/World/" + name)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            self.meshes.append((None, *box_hull(matrix), color))

    def render(self, poses, cameras, distances, focal_lengths):
        triangles, normal_vectors, colors = [], [], []
        light = np.array([-.43, -.35, .83])
        for name, mesh, normals, color in self.meshes:
            if name is not None:
                matrix = np.asarray(poses[name])
                mesh = mesh @ matrix[:3, :3] + matrix[3, :3]
                normals = normals @ matrix[:3, :3]
            shade = .59 + .39 * np.maximum(0., normals @ light)
            triangles.append(mesh)
            normal_vectors.append(normals)
            colors.append((shade[:, None] * np.asarray(color)).astype(np.uint8))
        vertices, colors = np.concatenate(triangles), np.concatenate(colors)
        normals = np.concatenate(normal_vectors)
        frames = []
        for camera, distance, focal in zip(cameras, distances, focal_lengths):
            matrix = np.asarray(camera.Get())
            facing = normals @ matrix[2, :3] > 0.
            coordinates = (vertices[facing] - matrix[3, :3]) @ matrix[:3, :3].T
            scale = self.width * focal / (20.955 * distance)
            coordinates[..., 0] = self.width * .5 + scale * coordinates[..., 0]
            coordinates[..., 1] = self.height * .5 - scale * coordinates[..., 1]
            coordinates[..., 2] *= -1
            image = np.full((self.height, self.width, 3), 237, dtype=np.uint8)
            depth = np.full((self.height, self.width), np.inf)
            draw_triangles(coordinates, colors[facing], image, depth)
            frames.append(image)
        return frames
