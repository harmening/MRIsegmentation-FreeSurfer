"""Deformation fields from talairach.xfm and from RAS displacement fields."""

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from mrisegmentation.freesurfer import mni
from mrisegmentation.freesurfer.volumes import Grid

XFM = """MNI Transform File
% tkregister2

Transform_Type = Linear;
Linear_Transform =
0.97 -0.01 0.02 1.5
0.01 1.02 0.06 -2.0
-0.02 0.00 0.99 3.25 ;
"""


def sample(image, positions):
    """SPM field sampled trilinearly at world positions (independent of the package)."""
    ijk = (positions - image.affine[:3, 3]) @ np.linalg.inv(image.affine[:3, :3]).T
    data = np.asarray(image.dataobj, dtype=np.float32)[:, :, :, 0, :]
    return np.stack([map_coordinates(data[..., c], ijk.T, order=1) for c in range(3)], axis=1)


def test_read_xfm(tmp_path):
    (tmp_path / "talairach.xfm").write_text(XFM)
    matrix = mni.read_xfm(tmp_path / "talairach.xfm")
    np.testing.assert_allclose(matrix[0], [0.97, -0.01, 0.02, 1.5])
    np.testing.assert_allclose(matrix[2], [-0.02, 0.0, 0.99, 3.25])
    np.testing.assert_allclose(matrix[3], [0, 0, 0, 1])


def test_fields_are_spm_format_and_inverse(tmp_path):
    """Analytic oracle: iy_ holds MNI305_TO_MNI152 @ xfm @ x, and y_ maps it back."""
    (tmp_path / "talairach.xfm").write_text(XFM)
    affine = np.array([[1.0, 0, 0, -30], [0, 1, 0, -40], [0, 0, 1, -20], [0, 0, 0, 1]])
    grid = Grid((60, 80, 50), affine)
    head = np.zeros(grid.shape, bool)
    head[10:50, 10:70, 5:45] = True
    y, iy = mni.deformation_fields(*mni.talairach_maps(tmp_path / "talairach.xfm"), head, grid)
    assert iy.shape == (60, 80, 50, 1, 3)
    assert y.ndim == 5 and y.shape[3:] == (1, 3)
    to_mni = mni.MNI305_TO_MNI152 @ mni.read_xfm(tmp_path / "talairach.xfm")
    points = grid.world(np.array([[10.0, 10, 5], [30.5, 40.25, 20], [49, 69, 44]]))
    expected = points @ to_mni[:3, :3].T + to_mni[:3, 3]
    np.testing.assert_allclose(sample(iy, points), expected, atol=1e-4)
    np.testing.assert_allclose(sample(y, expected), points, atol=1e-4)


def displacement_image(grid, displacement):
    """RAS displacement field (X, Y, Z, 1, 3) of a function of world positions."""
    ijk = np.indices(grid.shape).reshape(3, -1).T.astype(float)
    values = displacement(grid.world(ijk)).astype(np.float32)
    return nib.Nifti1Image(values.reshape(*grid.shape, 1, 3), grid.affine)


def test_displacement_is_exact_for_linear_fields_and_constant_outside():
    """Analytic oracle: trilinear interpolation reproduces a linear displacement
    inside the grid; outside, the edge voxel's displacement is used."""
    affine = np.array([[-1.0, 0, 0, 20], [0, 0, 1, -10], [0, -1, 0, 15], [0, 0, 0, 1]])
    grid = Grid((21, 18, 16), affine)
    matrix = np.array([[0.02, 0.01, 0.0], [0.0, -0.03, 0.01], [0.01, 0.0, 0.02]])
    shift = np.array([1.5, -2.0, 0.5])

    def displacement(world):
        return world @ matrix.T + shift

    mapping = mni.Displacement(displacement_image(grid, displacement))
    inside = grid.world(np.array([[0.0, 0, 0], [3.3, 7.25, 11.5], [20, 17, 15]]))
    np.testing.assert_allclose(mapping(inside), inside + displacement(inside), atol=1e-4)
    edge = grid.world(np.array([[20.0, 5, 4]]))
    outside = grid.world(np.array([[25.0, 5, 4]]))
    np.testing.assert_allclose(mapping(outside) - outside, displacement(edge), atol=1e-4)


def test_synthmorph_fields_are_spm_format_and_inverse(tmp_path):
    """Analytic oracle: a translation and its inverse as displacement fields give
    iy_ = x - t and y_ = m + t; y_'s grid holds the head's MNI152 positions."""
    shift = np.array([3.0, -4.0, 2.5])
    native = Grid(
        (40, 44, 36), np.array([[1.0, 0, 0, -20], [0, 1, 0, -22], [0, 0, 1, -18], [0, 0, 0, 1]])
    )
    template = Grid(
        (50, 50, 50), np.array([[1.0, 0, 0, -25], [0, 1, 0, -25], [0, 0, 1, -25], [0, 0, 0, 1]])
    )
    nib.save(
        displacement_image(template, lambda w: np.broadcast_to(shift, w.shape)),
        tmp_path / "f.nii.gz",
    )
    nib.save(
        displacement_image(native, lambda w: np.broadcast_to(-shift, w.shape)),
        tmp_path / "i.nii.gz",
    )
    head = np.zeros(native.shape, bool)
    head[5:35, 6:38, 4:30] = True
    maps = mni.synthmorph_maps(tmp_path / "f.nii.gz", tmp_path / "i.nii.gz")
    y, iy = mni.deformation_fields(*maps, head, native)
    assert iy.shape == (*native.shape, 1, 3)
    points = native.world(np.array([[5.0, 6, 4], [20.5, 17.25, 11], [34, 37, 29]]))
    np.testing.assert_allclose(sample(iy, points), points - shift, atol=1e-4)
    np.testing.assert_allclose(sample(y, points - shift), points, atol=1e-4)
    low = native.world(np.array([[5.0, 6, 4]]))[0] - shift
    np.testing.assert_allclose(y.affine[:3, 3], np.floor(low - mni.MNI_GRID_MARGIN_MM))
