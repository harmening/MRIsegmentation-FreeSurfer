"""Surfaces of the FreeSurfer path: scalp isosurface, reduced cortex, OBJ files.

The scalp is the isosurface of the head mask's signed distance, extracted by
marching cubes: a closed 2-manifold for any mask.

The cortex is reduced to a vertex subset per hemisphere chosen on ``?h.sphere``
and triangulated as the convex hull of the subset on the sphere, which is a
closed surface of genus 0. White, pial, mid and inflated surface share the
subset and the faces.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import ConvexHull, cKDTree
from skimage import measure


def isosurface(field: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed isosurface ``field == level`` by marching cubes.

    Voxels with ``field > level`` are inside. The field is padded with outside
    voxels, so the surface is closed. The Lorensen case table is used: its
    surface is a 2-manifold also where the inside touches itself along a cube
    edge. Faces are oriented outwards.

    Args:
        field: 3-D scalar field on a voxel grid.
        level: Iso-level.

    Returns:
        Vertices in voxel coordinates of ``field`` (float64, (V, 3)) and faces
        (int64, (F, 3)).
    """
    field = np.asarray(field, dtype=np.float32)
    outside_value = min(float(field.min()), level) - 1.0
    padded = np.pad(field, 1, constant_values=outside_value)
    vertices, faces, _, _ = measure.marching_cubes(
        padded, level, method="lorensen", gradient_direction="ascent"
    )
    return vertices.astype(np.float64) - 1.0, faces.astype(np.int64)


def euler_number(faces: np.ndarray, vertex_count: int | None = None) -> int:
    """V - E + F of a triangle mesh (V: vertices used by a face unless given)."""
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edge_count = len(np.unique(edges, axis=0))
    if vertex_count is None:
        vertex_count = len(np.unique(faces))
    return int(vertex_count - edge_count + len(faces))


def is_closed_manifold(faces: np.ndarray) -> bool:
    """Every edge in exactly two faces, once in each direction."""
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    unique_directed = np.unique(directed, axis=0)
    if len(unique_directed) != len(directed):
        return False
    undirected, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Distance to the mask boundary in voxels, positive inside, negative outside.

    The boundary lies half-way between inside and outside voxel centres, where
    the field is 0.
    """
    inside = ndimage.distance_transform_edt(mask) - 0.5
    outside = ndimage.distance_transform_edt(~mask) - 0.5
    return np.where(mask, inside, -outside).astype(np.float32)


def scalp_surface(
    head_mask: np.ndarray, target_vertices: int, iterations: int = 3
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scalp surface of a head mask with about ``target_vertices``.

    The isosurface at 0 of the mask's signed distance, sampled on a coarser grid
    whose spacing is set so that the surface has about the target vertex count
    (the count scales with the inverse square of the spacing). The signed distance
    is linear across the boundary, so the coarse sampling keeps its position. Of
    the isosurface the largest connected piece is kept: a thin protrusion can leave
    isolated inside samples on the coarse grid.
    The surface is smoothed (:func:`taubin_smooth`) and its vertices are kept
    inside the field of view of the grid.

    Args:
        head_mask: Boolean volume.
        target_vertices: Wanted vertex count.
        iterations: Spacing updates towards the target.

    Returns:
        Vertices in voxel coordinates of the mask grid (0-based), faces, and the
        spacing used in voxels.
    """
    field = signed_distance(head_mask)
    spacing = 2.0
    for _ in range(iterations + 1):
        vertices, faces = _isosurface_at_spacing(field, spacing)
        ratio = len(vertices) / target_vertices
        if abs(ratio - 1) < 0.02:
            break
        spacing *= np.sqrt(ratio)
    else:
        vertices, faces = _isosurface_at_spacing(field, spacing)
    vertices = taubin_smooth(vertices, faces)
    # where the head touches the edge of the grid, the cap stays on the edge
    vertices = np.clip(vertices, -0.5, np.array(head_mask.shape) - 0.5)
    return vertices, faces, float(spacing)


def _isosurface_at_spacing(field: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Isosurface at 0 of ``field`` sampled every ``spacing`` voxels (centred)."""
    shape = np.array(field.shape)
    counts = np.floor((shape - 1) / spacing).astype(int) + 1
    offset = (shape - 1 - (counts - 1) * spacing) / 2
    axes = [offset[a] + spacing * np.arange(counts[a]) for a in range(3)]
    coarse = ndimage.map_coordinates(
        field, np.meshgrid(*axes, indexing="ij"), order=1, mode="nearest"
    )
    vertices, faces = largest_piece(*isosurface(coarse, 0.0))
    return offset + spacing * vertices, faces


def largest_piece(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The connected piece of a mesh with the most vertices, vertices renumbered."""
    edges = faces[:, [0, 1, 1, 2]].reshape(-1, 2)
    graph = sparse.coo_array(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices),) * 2
    )
    _, piece = csgraph.connected_components(graph, directed=False)
    kept = piece == np.argmax(np.bincount(piece))
    renumber = np.cumsum(kept) - 1
    return vertices[kept], renumber[faces[kept[faces[:, 0]]]]


def taubin_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 10,
    lamb: float = 0.5,
    mu: float = -0.53,
) -> np.ndarray:
    """Taubin smoothing with uniform weights; topology and vertex count unchanged."""
    n = len(vertices)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges = np.unique(edges, axis=0)
    adjacency = sparse.coo_array(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()[:, None]
    smoothed = vertices.copy()
    for _ in range(iterations):
        for factor in (lamb, mu):
            smoothed = smoothed + factor * (adjacency @ smoothed / degree - smoothed)
    return smoothed


def write_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """OBJ file with ``v`` and 1-based ``f`` lines; vertices written as given."""
    with open(path, "w") as stream:
        np.savetxt(stream, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def read_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and 0-based faces of an OBJ file with ``v`` and ``f`` lines."""
    vertices, faces = [], []
    with open(path) as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([token.split("/")[0] for token in line.split()[1:4]])
    return np.asarray(vertices, float), np.asarray(faces, np.int64) - 1


def surface_to_scanner(orig: nib.spatialimages.SpatialImage) -> np.ndarray:
    """Affine from FreeSurfer's surface RAS (tkr) to scanner RAS, from ``orig.mgz``."""
    return orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr())


def read_surface(path: str | Path, tkr_to_scanner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A FreeSurfer surface in scanner RAS mm (vertices float64, faces int64)."""
    vertices, faces = nib.freesurfer.read_geometry(path)
    return vertices @ tkr_to_scanner[:3, :3].T + tkr_to_scanner[:3, 3], faces.astype(np.int64)


def farthest_point_subset(points: np.ndarray, count: int) -> np.ndarray:
    """Indices of ``count`` points chosen by farthest-point sampling, starting at index 0.

    Each new point is the one farthest (Euclidean) from all chosen so far, so the
    subset is spread evenly over the point cloud; ties go to the lowest index. A
    new point can only lower the distances within the current largest distance,
    so only that ball is updated.
    """
    if count > len(points):
        raise ValueError(f"cannot choose {count} of {len(points)} points.")
    points = np.asarray(points, dtype=np.float64)
    tree = cKDTree(points)
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = 0
    distance = np.linalg.norm(points - points[0], axis=1)
    for k in range(1, count):
        new = int(np.argmax(distance))
        chosen[k] = new
        ball = np.asarray(tree.query_ball_point(points[new], distance[new]), dtype=np.int64)
        np.minimum.at(distance, ball, np.linalg.norm(points[ball] - points[new], axis=1))
    return np.sort(chosen)


def sphere_hull_faces(sphere_points: np.ndarray) -> np.ndarray:
    """Faces of the convex hull of points on a sphere, oriented outwards.

    The points are projected onto the unit sphere around their centroid first,
    so every point is a hull vertex and the triangulation is closed with genus 0.

    Raises:
        ValueError: If a point is not a vertex of the hull.
    """
    centred = sphere_points - sphere_points.mean(axis=0)
    unit = centred / np.linalg.norm(centred, axis=1, keepdims=True)
    hull = ConvexHull(unit)
    if len(hull.vertices) != len(unit):
        raise ValueError(f"{len(unit) - len(hull.vertices)} points are not on the hull.")
    faces = hull.simplices.astype(np.int64)
    normals = np.cross(unit[faces[:, 1]] - unit[faces[:, 0]], unit[faces[:, 2]] - unit[faces[:, 0]])
    inward = np.einsum("ij,ij->i", normals, unit[faces].mean(axis=1)) < 0
    faces[inward] = faces[inward][:, ::-1]
    return faces


def inflated_layout(vertices: np.ndarray, hemisphere: str) -> np.ndarray:
    """Hemisphere centred in y and z, its medial extreme moved to x = 0."""
    centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    placed = vertices - [0.0, centre[1], centre[2]]
    medial = placed[:, 0].max() if hemisphere == "lh" else placed[:, 0].min()
    placed[:, 0] -= medial
    return placed


def reduced_cortex(
    subject_dir: str | Path, vertices_per_hemisphere: int
) -> dict[str, dict[str, np.ndarray]]:
    """Reduced white, pial, mid and inflated surface of both hemispheres.

    The subset is chosen on ``?h.sphere`` and triangulated as its convex hull
    there. White and pial are in scanner RAS mm, mid is their vertex mean, and the
    inflated surface is laid out as in :func:`inflated_layout`.

    Returns:
        Per hemisphere: ``index`` (subset of the full-resolution vertices),
        ``faces`` and the vertices ``white``, ``pial``, ``mid``, ``inflated``.
    """
    subject_dir = Path(subject_dir)
    tkr_to_scanner = surface_to_scanner(nib.load(subject_dir / "mri" / "orig.mgz"))
    cortex = {}
    for hemisphere in ("lh", "rh"):
        surf = subject_dir / "surf"
        sphere, _ = nib.freesurfer.read_geometry(surf / f"{hemisphere}.sphere")
        index = farthest_point_subset(sphere, vertices_per_hemisphere)
        faces = sphere_hull_faces(sphere[index])
        white, _ = read_surface(surf / f"{hemisphere}.white", tkr_to_scanner)
        pial, _ = read_surface(surf / f"{hemisphere}.pial", tkr_to_scanner)
        inflated, _ = nib.freesurfer.read_geometry(surf / f"{hemisphere}.inflated")
        cortex[hemisphere] = {
            "index": index,
            "faces": faces,
            "white": white[index],
            "pial": pial[index],
            "mid": (white[index] + pial[index]) / 2,
            "inflated": inflated_layout(inflated[index], hemisphere),
        }
    return cortex


def join_hemispheres(cortex: dict, surface: str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of both hemispheres, left first."""
    left, right = cortex["lh"], cortex["rh"]
    vertices = np.vstack([left[surface], right[surface]])
    faces = np.vstack([left["faces"], right["faces"] + len(left[surface])])
    return vertices, faces


def world_to_obj_ijk(world: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """1-based voxel indices (the OBJ convention of the head model files) of world positions."""
    inverse = np.linalg.inv(affine)
    return world @ inverse[:3, :3].T + inverse[:3, 3] + 1.0
