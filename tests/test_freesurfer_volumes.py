"""Label transfer and tissue masks."""

import numpy as np
import pytest

from mrisegmentation.freesurfer import volumes
from mrisegmentation.freesurfer.volumes import Grid


def test_brain_tissue_of_parcels_aseg_and_outside():
    """Analytic oracle: parcels and cortex gray, 41 white, 4 CSF, 0 and 24 outside."""
    labels = np.array([[[0, 24, 3, 41, 4, 1005, 2003, 17]]])
    brain = volumes.brain_tissue(labels, cortex=[1005, 2003])
    code = volumes.TISSUE_CODE
    expected = [0, 0, code["gray"], code["white"], code["csf"], code["gray"], code["gray"]]
    np.testing.assert_array_equal(brain.ravel(), [*expected, code["gray"]])
    assert brain.dtype == np.uint8
    with pytest.raises(ValueError, match="without a tissue: \\[1999\\]"):
        volumes.brain_tissue(np.array([2, 1999]), cortex=[1005])


def test_grid_same_as():
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    grid = Grid((4, 5, 6), affine)
    assert grid.same_as(Grid((4, 5, 6), affine + 1e-6))
    assert not grid.same_as(Grid((4, 5, 7), affine))
    shifted = affine.copy()
    shifted[0, 3] = 0.5
    assert not grid.same_as(Grid((4, 5, 6), shifted))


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


@pytest.mark.parametrize("edge", ["first", "last"])
@pytest.mark.parametrize("distance, edge_kept", [(5e-4, True), (0.4, True), (0.6, False)])
def test_transfer_edge_slices(edge, distance, edge_kept):
    """Slices of labels 1..4 along k. A target grid moved by ``distance`` voxels along k
    puts its first or last slice that far outside the source: up to half a voxel it
    takes the source's edge slice, beyond it the background."""
    source = Grid((4, 4, 4), np.eye(4))
    labels = np.broadcast_to(np.arange(1, 5, dtype=np.int16), (4, 4, 4)).copy()
    affine = np.eye(4)
    affine[2, 3] = -distance if edge == "first" else distance
    moved, stats = volumes.transfer_labels(labels, source, Grid((4, 4, 4), affine))
    k = 0 if edge == "first" else 3
    expected = labels[0, 0, k] if edge_kept else 0
    assert np.all(moved[..., k] == expected)
    assert stats["ties"] == 0


def test_cortex_from_ribbon_only_over_extracerebral_csf():
    """Hand-built: ribbon cortex (3, 42) replaces aseg 24 only; aseg's other labels,
    and 24 where the ribbon says white matter or nothing, stay."""
    aseg = np.array([[[24, 24, 24, 24, 2, 17, 3, 0]]], np.int32)
    ribbon = np.array([[[3, 42, 2, 0, 3, 42, 0, 3]]], np.uint8)
    labels, changed = volumes.cortex_from_ribbon(aseg, ribbon)
    np.testing.assert_array_equal(labels.ravel(), [3, 42, 24, 24, 2, 17, 3, 0])
    assert labels.dtype == np.int32
    assert changed == 2
    with pytest.raises(ValueError, match="differ in shape"):
        volumes.cortex_from_ribbon(aseg, ribbon[..., :4])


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
    labels = np.zeros(shape, np.int32)
    labels[radius < 10] = 41
    labels[radius < 6] = 2
    brain = volumes.brain_tissue(labels, cortex=[])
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
    brain = np.zeros(shape, np.uint8)
    brain[radius < 9] = volumes.TISSUE_CODE["white"]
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


def test_label_tissue_codes():
    codes = volumes.label_tissue_codes([0, 2, 17, 24, 1005, 2003], cortex=[1005, 2003])
    gray, white = volumes.TISSUE_CODE["gray"], volumes.TISSUE_CODE["white"]
    assert codes == {2: white, 17: gray, 1005: gray, 2003: gray}
    with pytest.raises(ValueError, match="without a tissue"):
        volumes.label_tissue_codes([2, 99], cortex=[])


def test_medial_wall_cortex_only_where_mri_surf2volseg_wrote_zero():
    cortex_input = np.array([3, 3, 42, 42, 24, 2, 0])
    labels = np.array([1005, 0, 0, 2003, 0, 2, 0])
    out, changed = volumes.medial_wall_cortex(cortex_input, labels)
    np.testing.assert_array_equal(out, [1005, 1000, 2000, 2003, 0, 2, 0])
    assert changed == {1000: 1, 2000: 1}
    with pytest.raises(ValueError, match="differ in shape"):
        volumes.medial_wall_cortex(cortex_input, labels[:3])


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


def test_tissue_first_white_label_against_several_parcels():
    """Analytic oracle: a target voxel 0.4 voxels from source voxel (0, 0, 0) on each
    axis. Slab i = 0 is cortex split into four parcels (weights 0.216, 0.144, 0.144,
    0.096; together 0.6), slab i = 1 white matter (0.4). The label vote gives white;
    the tissue vote gives gray, as against one cortex label, and the largest parcel."""
    labels = np.full((2, 2, 2), 2, np.int32)
    labels[0] = [[1001, 1002], [1003, 1004]]
    source = shifted_grid(labels.shape, (0, 0, 0))
    target = shifted_grid((1, 1, 1), (0.4, 0.4, 0.4))
    parcels = [1001, 1002, 1003, 1004]
    assert volumes.transfer_labels(labels, source, target)[0].item() == 2
    one_label = np.where(np.isin(labels, parcels), 3, labels)
    assert volumes.transfer_labels(one_label, source, target)[0].item() == 3
    label_tissue = volumes.transfer_tissue_codes([0, 2, *parcels], parcels)
    out, stats = volumes.transfer_tissue_then_label(labels, source, target, label_tissue)
    assert out.item() == 1001
    assert stats["other_tissue_largest"] == 1
    assert stats["ties"] == stats["tissue_ties"] == 0


def two_atlases_phantom():
    """aseg-like labels at random, the cortex split into parcels by two random atlases,
    and a target grid rotated and shifted against the source."""
    rng = np.random.default_rng(5)
    aseg = rng.choice([0, 24, 2, 41, 3, 42, 4, 17], size=(16, 15, 14)).astype(np.int32)
    atlases = []
    for seed, count in ((6, 5), (7, 3)):
        split = np.random.default_rng(seed).integers(0, count, size=aseg.shape)
        labels = np.where(aseg == 3, 1000 + split, np.where(aseg == 42, 2000 + split, aseg))
        cortex = [*range(1000, 1000 + count), *range(2000, 2000 + count)]
        atlases.append((labels.astype(np.int32), cortex))
    angle = np.deg2rad(7)
    affine = np.eye(4)
    affine[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    affine[:3, 3] = (1.5, 0.5, 0.5)
    return aseg, atlases, shifted_grid(aseg.shape, (0, 0, 0)), Grid((13, 12, 12), affine)


def test_tissue_first_masks_do_not_depend_on_the_atlas():
    """Two atlases that differ only in how the cortex is split give the same tissue of
    every voxel and the same masks, equal to those of the unsplit aseg; the label vote
    alone does not."""
    aseg, atlases, source, target = two_atlases_phantom()
    samseg = np.full(target.shape, 24, np.int32)
    masks, label_vote = [], []
    for labels, cortex in [(aseg, []), *atlases]:
        label_tissue = volumes.transfer_tissue_codes(np.unique(labels).tolist(), cortex)
        moved, stats = volumes.transfer_tissue_then_label(labels, source, target, label_tissue)
        brain = volumes.brain_tissue(moved, cortex)
        masks.append(volumes.tissue_volume(brain, samseg, samseg_table=volumes.SAMSEG_TISSUE)[0])
        label_vote.append(
            volumes.brain_tissue(volumes.transfer_labels(labels, source, target)[0], cortex)
        )
        assert stats["tissue_ties"] > 0
    np.testing.assert_array_equal(masks[1], masks[0])
    np.testing.assert_array_equal(masks[2], masks[0])
    assert np.any(label_vote[1] != label_vote[2])


def test_tissue_first_needs_a_tissue_for_every_label():
    labels = np.array([[[0, 2], [3, 99]]], np.int32)
    grid = shifted_grid(labels.shape, (0, 0, 0))
    with pytest.raises(ValueError, match="without a tissue code: \\[99\\]"):
        volumes.transfer_tissue_then_label(labels, grid, grid, {0: 7, 2: 6, 3: 5})
    with pytest.raises(ValueError, match="reserved"):
        volumes.transfer_tissue_then_label(labels, grid, grid, {0: 0, 2: 6, 3: 5, 99: 5})
