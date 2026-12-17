"""Isosurface, scalp surface, reduced cortex and OBJ files."""

import numpy as np

from mrisegmentation.freesurfer import surfaces


def volume(vertices, faces):
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def grid_distance(n):
    return np.linalg.norm(np.indices((n, n, n)).transpose(1, 2, 3, 0) - (n - 1) / 2, axis=-1)


def test_isosurface_sphere_is_closed_outward_and_accurate():
    """Analytic oracle: for a linear field r0 - |x| the vertices lie on the sphere to
    the linear interpolation error, and the enclosed volume is the ball's."""
    radius = 12.0
    vertices, faces = surfaces.isosurface(radius - grid_distance(32), 0.0)
    assert surfaces.euler_number(faces) == 2
    assert surfaces.is_closed_manifold(faces)
    distance = np.linalg.norm(vertices - 15.5, axis=1)
    assert np.abs(distance - radius).max() < 0.05
    assert (
        abs(volume(vertices, faces) - 4 / 3 * np.pi * radius**3) / (4 / 3 * np.pi * radius**3)
        < 0.01
    )


def test_isosurface_torus_and_mask_touching_the_border():
    n = 30
    world = np.indices((n, n, n)).transpose(1, 2, 3, 0) - 14.5
    torus = (np.hypot(world[..., 0], world[..., 1]) - 8) ** 2 + world[..., 2] ** 2 < 9
    _, faces = surfaces.isosurface(torus.astype(np.float32), 0.5)
    assert surfaces.euler_number(faces) == 0
    assert surfaces.is_closed_manifold(faces)
    vertices, faces = surfaces.isosurface(np.ones((4, 5, 6), np.float32), 0.5)
    assert surfaces.euler_number(faces) == 2
    assert surfaces.is_closed_manifold(faces)
    assert volume(vertices, faces) > 0


def test_isosurface_closed_manifold_where_voxels_touch_along_an_edge():
    """Two voxels sharing only an edge, and random masks full of such configurations."""
    touching = np.zeros((4, 4, 4), np.float32)
    touching[1, 1, 1] = touching[2, 2, 1] = 1
    vertices, faces = surfaces.isosurface(touching, 0.5)
    assert surfaces.is_closed_manifold(faces)
    assert surfaces.euler_number(faces, len(vertices)) in (2, 4)
    rng = np.random.default_rng(3)
    for _ in range(20):
        mask = rng.random((12, 12, 12)) < 0.5
        vertices, faces = surfaces.isosurface(mask.astype(np.float32), 0.5)
        assert surfaces.is_closed_manifold(faces)
        assert volume(vertices, faces) > 0


def test_scalp_surface_vertex_count_and_position():
    """Analytic oracle: the surface of a voxel ball of radius r lies within one voxel
    of the sphere; the vertex count is near the target."""
    mask = grid_distance(80) < 35
    vertices, faces, spacing = surfaces.scalp_surface(mask, 3000)
    assert abs(len(vertices) / 3000 - 1) < 0.1
    assert surfaces.is_closed_manifold(faces)
    assert surfaces.euler_number(faces) == 2
    distance = np.linalg.norm(vertices - 39.5, axis=1)
    assert np.abs(distance - 35).max() < 1.0
    assert spacing > 1


def test_scalp_surface_keeps_the_largest_piece():
    """A detached blob next to a ball is dropped: one closed piece of genus 0."""
    mask = grid_distance(60) < 20
    mask[2:5, 2:5, 2:5] = True
    vertices, faces, _ = surfaces.scalp_surface(mask, 1500)
    assert surfaces.is_closed_manifold(faces)
    assert surfaces.euler_number(faces, len(vertices)) == 2
    assert np.linalg.norm(vertices - 29.5, axis=1).max() < 21


def test_scalp_surface_stays_in_the_field_of_view():
    mask = np.zeros((40, 40, 40), bool)
    mask[5:35, 5:35, 0:30] = True
    vertices, faces, _ = surfaces.scalp_surface(mask, 2000)
    assert vertices.min() >= -0.5
    assert vertices.max() <= 39.5
    assert surfaces.is_closed_manifold(faces)


def test_farthest_point_subset_equals_brute_force():
    """Independent computation: farthest-point sampling over all points."""
    rng = np.random.default_rng(1)
    points = rng.normal(size=(2000, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    chosen, distance = [0], np.linalg.norm(points - points[0], axis=1)
    for _ in range(299):
        new = int(np.argmax(distance))
        chosen.append(new)
        distance = np.minimum(distance, np.linalg.norm(points - points[new], axis=1))
    np.testing.assert_array_equal(surfaces.farthest_point_subset(points, 300), np.sort(chosen))


def test_sphere_hull_faces_closed_genus_zero_outward():
    rng = np.random.default_rng(2)
    points = rng.normal(size=(500, 3))
    points = 100 * points / np.linalg.norm(points, axis=1, keepdims=True)
    points *= 1 + 0.01 * rng.random((500, 1))
    faces = surfaces.sphere_hull_faces(points)
    assert len(faces) == 2 * 500 - 4
    assert surfaces.euler_number(faces, 500) == 2
    assert surfaces.is_closed_manifold(faces)
    assert volume(points, faces) > 0


def test_inflated_layout_medial_extreme_at_zero():
    vertices = np.array([[-50.0, 3, 4], [-10, -7, 8], [-30, 9, -6]])
    left = surfaces.inflated_layout(vertices, "lh")
    assert left[:, 0].max() == 0
    np.testing.assert_allclose((left.min(axis=0) + left.max(axis=0))[1:], 0)
    assert surfaces.inflated_layout(vertices, "rh")[:, 0].min() == 0


def test_obj_written_and_read_back(tmp_path):
    vertices = np.array([[0.5, 1.25, 2.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    surfaces.write_obj(tmp_path / "s.obj", vertices, faces)
    assert (tmp_path / "s.obj").read_text().splitlines()[4] == "f 1 2 3"
    read_vertices, read_faces = surfaces.read_obj(tmp_path / "s.obj")
    np.testing.assert_allclose(read_vertices, vertices)
    np.testing.assert_array_equal(read_faces, faces)


def test_world_to_obj_ijk_is_one_based():
    affine = np.array([[-1.0, 0, 0, 10], [0, 0, 1, -5], [0, -1, 0, 7], [0, 0, 0, 1]])
    ijk = np.array([[0.0, 0, 0], [3, 4, 5]])
    world = ijk @ affine[:3, :3].T + affine[:3, 3]
    np.testing.assert_allclose(surfaces.world_to_obj_ijk(world, affine), ijk + 1)
