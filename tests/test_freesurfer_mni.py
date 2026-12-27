"""Deformation fields from talairach.xfm."""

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
