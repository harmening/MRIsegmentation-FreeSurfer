"""Output grid, label transfer and tissue masks."""

import nibabel as nib
import numpy as np
import pytest

from mrisegmentation.freesurfer import volumes
from mrisegmentation.freesurfer.volumes import Grid


def oblique_grid():
    rotation = nib.eulerangles.euler2mat(0.05, -0.03, 0.02)
    linear = rotation @ np.diag([0.48, 0.48, 1.0])
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = [-120.0, -110.0, -40.0]
    return Grid((512, 512, 160), affine)


def test_output_grid_of_1mm_grid_is_the_grid():
    native = Grid(
        (181, 217, 181), np.array([[1.0, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])
    )
    assert volumes.output_grid(native) is native


def test_output_grid_of_oblique_grid():
    """Analytic: unit spacing, native cosines, native centre, field of view covered."""
    native = oblique_grid()
    grid = volumes.output_grid(native)
    spacing = np.linalg.norm(grid.affine[:3, :3], axis=0)
    np.testing.assert_allclose(spacing, 1.0, atol=1e-12)
    cosines = native.affine[:3, :3] / np.linalg.norm(native.affine[:3, :3], axis=0)
    np.testing.assert_allclose(grid.affine[:3, :3], cosines, atol=1e-12)
    assert grid.shape == (246, 246, 160)
    np.testing.assert_allclose(
        grid.world((np.array(grid.shape) - 1) / 2), native.world((np.array(native.shape) - 1) / 2)
    )
    corners = np.array(
        [[i, j, k] for i in (-0.5, 511.5) for j in (-0.5, 511.5) for k in (-0.5, 159.5)]
    )
    inside = np.linalg.solve(grid.affine, np.c_[native.world(corners), np.ones(8)].T).T[:, :3]
    assert np.all(inside >= -0.5 - 1e-9)
    assert np.all(inside <= np.array(grid.shape) - 0.5 + 1e-9)


def nested_spheres(grid, centre, radii):
    world = grid.world(np.indices(grid.shape).reshape(3, -1).T.astype(float))
    distance = np.linalg.norm(world - centre, axis=1)
    labels = np.zeros(grid.size, np.int16)
    for label, radius in enumerate(radii, start=1):
        labels[distance < radius] = label
    return labels.reshape(grid.shape)


def test_transfer_half_voxel_offset():
    """Analytic oracle: each label's volume within one voxel layer of the sphere shell,
    centroid within half a voxel of the sphere centre."""
    conformed = Grid(
        (64, 64, 64),
        np.array([[-1.0, 0, 0, 32.5], [0, 0, 1, -31.5], [0, -1, 0, 32.5], [0, 0, 0, 1]]),
    )
    target = Grid(
        (70, 70, 70), np.array([[1.0, 0, 0, -35], [0, 1, 0, -35], [0, 0, 1, -35], [0, 0, 0, 1]])
    )
    centre = np.array([1.3, -2.1, 0.7])
    radii = (20.0, 12.0, 6.0)
    labels = nested_spheres(conformed, centre, radii)
    moved, stats = volumes.transfer_labels(labels, conformed, target)
    assert stats["ties"] > 0
    bounds = (*radii, 0.0)
    for label in (1, 2, 3):
        outer, inner = bounds[label - 1], bounds[label]
        analytic = 4 / 3 * np.pi * (outer**3 - inner**3)
        layer = 4 * np.pi * (outer**2 + inner**2)
        volume = np.sum(moved == label)
        assert abs(volume - analytic) <= layer
        centroid = target.world(np.argwhere(moved == label).astype(float)).mean(axis=0)
        assert np.linalg.norm(centroid - centre) <= 0.5


def test_transfer_integer_offset_is_a_copy():
    """Independent computation: an integer voxel offset is plain indexing."""
    source = Grid((20, 20, 20), np.eye(4))
    target_affine = np.eye(4)
    target_affine[:3, 3] = [3, -2, 1]
    target = Grid((10, 12, 14), target_affine)
    labels = np.random.default_rng(0).integers(0, 5, size=source.shape).astype(np.int16)
    moved, stats = volumes.transfer_labels(labels, source, target)
    expected = np.zeros(target.shape, np.int16)
    i, j, k = np.indices(target.shape)
    si, sj, sk = i + 3, j - 2, k + 1
    valid = (sj >= 0) & (si < 20) & (sk < 20)
    expected[valid] = labels[si[valid], sj[valid], sk[valid]]
    np.testing.assert_array_equal(moved, expected)
    assert stats == {"ties": 0, "unresolved": 0}


def split_block(low, high):
    """A 4 x 4 x 4 block, ``low`` for i < 2 and ``high`` for i >= 2, and a target
    voxel at the block's centre: an exact tie of the trilinear and cubic votes."""
    labels = np.full((4, 4, 4), high, np.int16)
    labels[:2] = low
    target_affine = np.eye(4)
    target_affine[:3, 3] = 1.5
    return labels, Grid(labels.shape, np.eye(4)), Grid((1, 1, 1), target_affine)


@pytest.mark.parametrize(("low", "high"), [(5, 7), (7, 5)])
def test_transfer_exact_tie_goes_to_first_neighbour(low, high):
    """Analytic: both labels weigh 1/2 (trilinear) and the same (cubic, by symmetry);
    the first neighbour in C order, offset (0, 0, 0), lies at i = 1 and carries ``low``."""
    labels, source, target = split_block(low, high)
    moved, stats = volumes.transfer_labels(labels, source, target)
    assert moved.item() == low
    assert stats == {"ties": 1, "unresolved": 1}


def layered_phantom():
    """Labels constant in slabs along the first axis, on a grid half a voxel off the
    target in every axis: many exact ties, some unresolved."""
    slabs = np.random.default_rng(1).integers(1, 4, size=24).astype(np.int16)
    labels = np.broadcast_to(slabs[:, None, None], (24, 20, 16)).copy()
    source_affine = np.eye(4)
    source_affine[:3, 3] = 0.5
    return labels, Grid(labels.shape, source_affine), Grid((25, 21, 17), np.eye(4))


def test_transfer_independent_of_memory_order():
    labels, source, target = layered_phantom()
    moved_c, stats_c = volumes.transfer_labels(np.ascontiguousarray(labels), source, target)
    moved_f, stats_f = volumes.transfer_labels(np.asfortranarray(labels), source, target)
    assert stats_c["unresolved"] > 0
    np.testing.assert_array_equal(moved_c, moved_f)
    assert stats_c == stats_f


def reversed_label_scores(values, weights):
    """The scores of ``volumes._label_scores``, summed from the last neighbour to the first."""
    scores = np.zeros(values.shape)
    for column in reversed(range(values.shape[1])):
        scores += (values == values[:, column : column + 1]) * weights[:, column : column + 1]
    return scores


def test_transfer_independent_of_summation_order(monkeypatch):
    labels, source, target = layered_phantom()
    moved, stats = volumes.transfer_labels(labels, source, target)
    monkeypatch.setattr(volumes, "_label_scores", reversed_label_scores)
    moved_reversed, stats_reversed = volumes.transfer_labels(labels, source, target)
    assert stats["unresolved"] > 0
    np.testing.assert_array_equal(moved, moved_reversed)
    assert stats == stats_reversed


def test_erase_boxes_counts_voxel_centres():
    grid = Grid((10, 10, 10), np.eye(4))
    data = np.ones(grid.shape, np.float32)
    changed = volumes.erase_boxes(data, grid, [{"x": [2, 4], "y": [0, 0], "z": [8.5, 9]}])
    assert changed == [3 * 1 * 1]
    assert data.sum() == 1000 - 3
    with pytest.raises(ValueError, match="no voxel centre"):
        volumes.erase_boxes(data, grid, [{"x": [20, 30], "y": [0, 1], "z": [0, 1]}])


def test_brain_labels_cortex_from_ribbon():
    aseg = np.array([3, 3, 3, 2, 17, 0, 24, 24])
    ribbon = np.array([3, 2, 0, 3, 3, 42, 0, 42])
    labels, stats = volumes.brain_labels(aseg, ribbon)
    np.testing.assert_array_equal(labels, [3, 2, 0, 3, 3, 42, 0, 42])
    assert stats == {
        "extracerebral_csf_to_outside": 1,
        "ribbon_cortex_not_aseg_cortex": 4,
        "aseg_cortex_to_white": 1,
        "aseg_cortex_to_outside": 1,
    }


def test_tissue_volume_precedence_air_and_head():
    """Hand-built phantom: a ball of SAMSEG skin around a skull shell, a brain inside,
    an enclosed cavity (air), a tunnel open in one axis (filled by the slice fill), and a
    detached blob (dropped)."""
    shape = (40, 40, 40)
    world = np.indices(shape).transpose(1, 2, 3, 0) - 19.5
    radius = np.linalg.norm(world, axis=-1)
    samseg = np.zeros(shape, np.int32)
    samseg[radius < 18] = 258
    samseg[radius < 14] = 165
    samseg[radius < 11] = 24
    samseg[radius < 9] = 2
    cavity = np.linalg.norm(world - [0, 0, 15.5], axis=-1) < 1.5
    samseg[cavity] = 0
    samseg[1:3, 1:3, 1:3] = 258
    tunnel = (np.abs(world[..., 0]) < 1) & (np.abs(world[..., 1] - 15.5) < 1)
    samseg[tunnel & (radius < 18)] = 0
    brain = np.zeros(shape, np.int32)
    brain[radius < 10] = 41
    brain[radius < 6] = 2
    codes, stats = volumes.tissue_volume(brain, samseg, samseg_table=volumes.SAMSEG_TISSUE)
    code = volumes.TISSUE_CODE
    assert np.all(codes[radius < 6] == code["white"])
    assert np.all(codes[(radius >= 6) & (radius < 10)] == code["white"])
    assert np.all(codes[cavity] == code["air"])
    assert np.all(codes[tunnel & (radius < 17)] == code["air"])
    assert codes[1, 1, 1] == 0
    assert stats["non_background_outside_largest_component"] == 8
    assert stats["samseg_extracerebral_inside_brain_mask"]["csf"] == int(
        np.sum((radius < 10) & (radius >= 9))
    )
    with pytest.raises(ValueError, match="aseg: labels without a tissue: \\[24\\]"):
        volumes.tissue_volume(
            np.where(brain == 41, 24, brain), samseg, samseg_table=volumes.SAMSEG_TISSUE
        )
    with pytest.raises(ValueError, match="SAMSEG: labels without a tissue"):
        volumes.tissue_volume(
            brain, np.where(samseg == 258, 999, samseg), samseg_table=volumes.SAMSEG_TISSUE
        )


def test_slice_fill_off_leaves_open_tunnel():
    shape = (30, 30, 30)
    mask = np.zeros(shape, bool)
    mask[5:25, 5:25, 5:25] = True
    mask[14:16, 14:16, :] = False
    assert not volumes.fill_holes(mask, in_slices=False)[15, 15, 15]
    assert volumes.fill_holes(mask, in_slices=True)[15, 15, 15]


def charm_combined_atlas_labels():
    """Labels of the charm-combined atlas: the first column of its
    compressionLookupTable.txt (FreeSurfer 8.2.0,
    average/samseg/samseg+cc+pons+verm+charm+wmcrowns), copied here."""
    return {
        0, 911, 907, 915, 24, 914, 126, 902, 916, 262, 909, 16, 8, 47, 15, 46, 7, 908,
        259, 42, 3, 184, 66, 267, 34, 41, 2, 183, 930, 77, 63, 54, 53, 18, 31, 44, 17,
        5, 60, 85, 28, 11300, 14, 12300, 26, 12, 58, 51, 30, 62, 11, 13, 52, 50, 10,
        49, 43, 192, 4, 80,
    }  # fmt: skip


def test_charm_combined_table_covers_the_atlas():
    assert set(volumes.SAMSEG_CHARM_COMBINED_TISSUE) == charm_combined_atlas_labels()


def test_charm_combined_table_against_default_collapse():
    """The atlas's README collapses each new label to a default-atlas label
    (mri_binarize --replaceonly); every collapsed label keeps the default table's
    tissue, except the sinus (collapsed to 0, here air) and the artery (collapsed to
    soft tissue, here CSF like the vein)."""
    collapse = {
        34: 2, 66: 41, 126: 16, 183: 8, 184: 47, 192: 2, 262: 0, 267: 16, 902: 258,
        907: 258, 908: 258, 909: 258, 911: 258, 914: 24, 915: 165, 916: 165, 930: 258,
        11300: 3, 12300: 42,
    }  # fmt: skip
    charm = volumes.SAMSEG_CHARM_COMBINED_TISSUE
    default = volumes.SAMSEG_TISSUE
    for label, tissue in charm.items():
        old = collapse.get(label, label)
        if label == 262:
            assert tissue == "air"
        elif label == 902:
            assert tissue == "csf"
        else:
            assert tissue == default[old], label


def test_tissue_volume_with_charm_combined_table():
    """Phantom of the charm-combined labels: skin, cortical and cancellous bone, a
    sinus cavity inside the bone, a vein and an artery in the CSF, a brain inside; the
    charm-combined table is the default."""
    shape = (40, 40, 40)
    world = np.indices(shape).transpose(1, 2, 3, 0) - 19.5
    radius = np.linalg.norm(world, axis=-1)
    samseg = np.zeros(shape, np.int32)
    samseg[radius < 18] = 911
    samseg[radius < 16] = 907
    samseg[radius < 14] = 915
    samseg[radius < 13] = 916
    samseg[radius < 12] = 915
    samseg[radius < 11] = 24
    samseg[radius < 9] = 2
    sinus = np.linalg.norm(world - [0, 0, 12.5], axis=-1) < 1.2
    samseg[sinus] = 262
    vein = (radius >= 9.5) & (radius < 10.5) & (np.abs(world[..., 0]) < 1) & (world[..., 2] > 0)
    samseg[vein] = 914
    artery = (radius >= 9.5) & (radius < 10.5) & (np.abs(world[..., 0]) < 1) & (world[..., 2] < 0)
    samseg[artery] = 902
    brain = np.zeros(shape, np.int32)
    brain[radius < 9] = 41
    codes, stats = volumes.tissue_volume(brain, samseg)
    explicit, _ = volumes.tissue_volume(
        brain, samseg, samseg_table=volumes.SAMSEG_CHARM_COMBINED_TISSUE
    )
    assert np.array_equal(codes, explicit)
    code = volumes.TISSUE_CODE
    assert np.all(codes[sinus] == code["air"])
    assert np.all(codes[vein] == code["csf"])
    assert np.all(codes[artery] == code["csf"])
    assert np.all(codes[(radius >= 12) & (radius < 14) & ~sinus] == code["bone"])
    assert np.all(codes[(radius >= 14) & (radius < 17.5)] == code["skin"])
    assert np.all(codes[radius < 9] == code["white"])
    assert stats["head_voxels"] == int(np.sum(samseg != 0))
    missing = "SAMSEG: labels without a tissue: \\[262, 902, 907, 911, 914, 915, 916\\]"
    with pytest.raises(ValueError, match=missing):
        volumes.tissue_volume(brain, samseg, samseg_table=volumes.SAMSEG_TISSUE)


def test_atlas_names_of_the_command_line():
    from mrisegmentation.freesurfer.__main__ import SAMSEG_ATLAS_NAMES

    assert tuple(volumes.SAMSEG_ATLASES) == SAMSEG_ATLAS_NAMES


@pytest.mark.parametrize("edge", ["first", "last"])
@pytest.mark.parametrize("distance, edge_kept", [(5e-4, True), (2e-3, False)])
def test_resample_keeps_edge_slices_within_tolerance(edge, distance, edge_kept):
    """Slices of constant value 1..4 along k (analytic values). A target grid moved by
    ``distance`` voxels along k puts its first or last slice that far outside the
    source: within EDGE_TOLERANCE it samples the source's edge slice, beyond it the
    outside (zero)."""
    source = volumes.Grid((4, 4, 4), np.eye(4))
    data = np.broadcast_to(np.arange(1.0, 5.0), (4, 4, 4))
    affine = np.eye(4)
    affine[2, 3] = -distance if edge == "first" else distance
    out = volumes.resample_image(data, source, volumes.Grid((4, 4, 4), affine))
    k = 0 if edge == "first" else 3
    expected = data[0, 0, k] if edge_kept else 0.0
    assert np.allclose(out[..., k], expected, rtol=0, atol=1e-6)


def shifted_grid(shape, shift):
    affine = np.eye(4)
    affine[:3, 3] = shift
    return Grid(shape, affine)


def test_transfer_within_tissues_equals_transfer_where_all_labels_allowed():
    """Independent computation: with every label allowed and every voxel given a
    tissue, the constrained transfer equals transfer_labels."""
    rng = np.random.default_rng(3)
    labels = rng.integers(1, 5, size=(12, 11, 10)).astype(np.int32)
    source = shifted_grid(labels.shape, (0, 0, 0))
    target = shifted_grid((10, 9, 8), (0.5, 0.25, 0.5))
    expected, expected_stats = volumes.transfer_labels(labels, source, target)
    tissue = np.ones(target.shape, np.uint8)
    out, stats = volumes.transfer_labels_within_tissues(
        labels, source, target, tissue, dict.fromkeys(range(1, 5), 1)
    )
    np.testing.assert_array_equal(out, expected)
    assert stats["ties"] == expected_stats["ties"]
    assert stats["unresolved"] == expected_stats["unresolved"]
    assert stats["other_tissue_largest"] == 0
    assert stats["without_label"] == 0


def test_transfer_within_tissues_takes_the_largest_label_of_the_voxel_tissue():
    """Analytic oracle: a target voxel a quarter voxel from source voxel 0 along i has
    weights 3/4 (white label 2) and 1/4 (gray label 7); in the gray mask it takes 7,
    in the white mask 2, outside both 0. A gray voxel whose neighbours are all white
    has no label."""
    labels = np.zeros((4, 2, 2), np.int32)
    labels[0] = 2
    labels[1] = 7
    labels[2:] = 2
    source = shifted_grid(labels.shape, (0, 0, 0))
    target = shifted_grid((3, 1, 1), (0.25, 0, 0))
    gray, white = volumes.TISSUE_CODE["gray"], volumes.TISSUE_CODE["white"]
    tissue_of = {2: white, 7: gray}
    for voxel_tissue, expected in ((gray, 7), (white, 2), (0, 0)):
        tissue = np.zeros(target.shape, np.uint8)
        tissue[0] = voxel_tissue
        out, stats = volumes.transfer_labels_within_tissues(
            labels, source, target, tissue, tissue_of
        )
        assert out[0, 0, 0] == expected
        assert stats["other_tissue_largest"] == (1 if voxel_tissue == gray else 0)
    tissue = np.zeros(target.shape, np.uint8)
    tissue[2] = gray
    out, stats = volumes.transfer_labels_within_tissues(labels, source, target, tissue, tissue_of)
    assert out[2, 0, 0] == 0
    assert stats["without_label"] == 1


def test_label_tissue_codes():
    codes = volumes.label_tissue_codes([0, 2, 17, 24, 1005, 2003], cortex=[1005, 2003])
    gray, white = volumes.TISSUE_CODE["gray"], volumes.TISSUE_CODE["white"]
    assert codes == {2: white, 17: gray, 1005: gray, 2003: gray}
    with pytest.raises(ValueError, match="without a tissue"):
        volumes.label_tissue_codes([2, 99], cortex=[])


def brute_force_fill(labels, tissue, spacing):
    out = labels.copy()
    ijk = np.indices(labels.shape).reshape(3, -1).T
    flat_labels, flat_tissue = labels.ravel(), tissue.ravel()
    for voxel in np.flatnonzero((flat_tissue != 0) & (flat_labels == 0)):
        same = np.flatnonzero((flat_tissue == flat_tissue[voxel]) & (flat_labels != 0))
        squared = np.sum(((ijk[same] - ijk[voxel]) * spacing) ** 2, axis=1)
        out.ravel()[voxel] = flat_labels[same[np.argmin(squared)]]
    return out


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (0.7, 1.3, 2.9)])
def test_fill_from_nearest_of_tissue_equals_brute_force(spacing):
    """Independent computation: a brute-force nearest search over every labelled voxel
    of the same tissue (np.argmin takes the first in C order on ties)."""
    rng = np.random.default_rng(11)
    shape = (9, 8, 7)
    tissue = rng.integers(0, 3, size=shape).astype(np.uint8)
    labels = np.where(tissue == 1, rng.integers(10, 15, size=shape), 0)
    labels = np.where(tissue == 2, rng.integers(20, 25, size=shape), labels).astype(np.int32)
    labels[rng.random(shape) < 0.6] = 0
    expected = brute_force_fill(labels, tissue, np.asarray(spacing))
    out, filled = volumes.fill_from_nearest_of_tissue(labels, tissue, spacing)
    np.testing.assert_array_equal(out, expected)
    assert filled == int(np.sum((tissue != 0) & (labels == 0)))
    assert not np.any((tissue != 0) & (out == 0))
    assert np.all(out[tissue == 0] == 0)
    assert set(np.unique(out[tissue == 1])) <= set(range(10, 15))


def test_fill_from_nearest_of_tissue_tie_goes_to_first_in_c_order():
    """Analytic oracle: the empty voxel (1, 1, 1) is 1 mm from (0, 1, 1) and (1, 1, 2)
    and from (2, 1, 1); the first of them in C order, (0, 1, 1), gives its label.
    A labelled voxel of another tissue nearer by is never used."""
    labels = np.zeros((3, 3, 3), np.int32)
    tissue = np.zeros((3, 3, 3), np.uint8)
    for ijk, label in (((2, 1, 1), 5), ((1, 1, 2), 6), ((0, 1, 1), 7)):
        labels[ijk], tissue[ijk] = label, 1
    tissue[1, 1, 1] = 1
    labels[1, 2, 1], tissue[1, 2, 1] = 9, 2
    out, filled = volumes.fill_from_nearest_of_tissue(labels, tissue, (1.0, 1.0, 1.0))
    assert filled == 1
    assert out[1, 1, 1] == 7
    out, _ = volumes.fill_from_nearest_of_tissue(labels, tissue, (1.0, 1.0, 0.5))
    assert out[1, 1, 1] == 6


def test_fill_from_nearest_of_tissue_without_a_labelled_voxel():
    labels = np.zeros((2, 2, 2), np.int32)
    tissue = np.ones((2, 2, 2), np.uint8)
    with pytest.raises(ValueError, match="no labelled voxel"):
        volumes.fill_from_nearest_of_tissue(labels, tissue, (1.0, 1.0, 1.0))


def test_grid_spacing_of_oblique_affine():
    """Analytic oracle: a rotation keeps the column norms 0.5, 1 and 2."""
    angle = np.deg2rad(30)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([0.5, 1.0, 2.0])
    assert np.allclose(Grid((2, 2, 2), affine).spacing, (0.5, 1.0, 2.0))
