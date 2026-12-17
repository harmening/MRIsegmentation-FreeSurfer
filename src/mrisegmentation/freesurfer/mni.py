"""MNI152 coordinates of a FreeSurfer subject as SPM-format deformation fields.

``talairach.xfm`` maps scanner RAS to MNI305; FreeSurfer's fixed affine maps
MNI305 to MNI152. The composition is written as two deformation fields in SPM's
format, 5-D (X, Y, Z, 1, 3), each voxel holding a world position in mm:

- ``iy_`` on the output grid of the subject, holding MNI152 positions;
- ``y_`` on an MNI152 grid around the head, holding scanner RAS positions.
"""

from pathlib import Path

import nibabel as nib
import numpy as np

from mrisegmentation.freesurfer.volumes import TRANSFER_BLOCK, Grid, grid_indices

# FreeSurfer's linear MNI305-to-MNI152 transform (FreeSurfer wiki, CoordinateSystems).
MNI305_TO_MNI152 = np.array(
    [
        [0.9975, -0.0073, 0.0176, -0.0429],
        [0.0146, 1.0009, -0.0024, 1.5496],
        [-0.0130, -0.0093, 0.9971, 1.1840],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# Margin around the head of the MNI152 grid of y_, mm.
MNI_GRID_MARGIN_MM = 10.0


def read_xfm(path: str | Path) -> np.ndarray:
    """The 4 x 4 linear transform of an MNI ``.xfm`` file."""
    lines = Path(path).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("Linear_Transform"))
    rows = []
    for line in lines[start + 1 :]:
        rows.append([float(v) for v in line.replace(";", "").split()])
        if len(rows) == 3:
            break
    matrix = np.eye(4)
    matrix[:3] = np.array(rows)
    return matrix


def scanner_to_mni152(talairach_xfm: str | Path) -> np.ndarray:
    """Affine from scanner RAS to MNI152 mm."""
    return MNI305_TO_MNI152 @ read_xfm(talairach_xfm)


def mni152_grid(head: np.ndarray, grid: Grid, to_mni152: np.ndarray, spacing: float = 1.0) -> Grid:
    """Axis-aligned MNI152 grid (RAS) holding the bounding box of the head, with a margin."""
    ijk = np.argwhere(head)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) * (
        ijk.max(axis=0) - ijk.min(axis=0)
    ) + ijk.min(axis=0)
    mni = grid.world(corners) @ to_mni152[:3, :3].T + to_mni152[:3, 3]
    low = np.floor(mni.min(axis=0) - MNI_GRID_MARGIN_MM)
    high = np.ceil(mni.max(axis=0) + MNI_GRID_MARGIN_MM)
    shape = np.floor((high - low) / spacing).astype(int) + 1
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = low
    return Grid(tuple(int(n) for n in shape), affine)


def deformation_field(grid: Grid, transform: np.ndarray) -> nib.Nifti1Image:
    """Field on ``grid`` whose voxels hold ``transform`` applied to their world position."""
    values = np.empty((grid.size, 3), dtype=np.float32)
    for start in range(0, grid.size, TRANSFER_BLOCK):
        stop = min(start + TRANSFER_BLOCK, grid.size)
        world = grid.world(grid_indices(grid, start, stop))
        values[start:stop] = world @ transform[:3, :3].T + transform[:3, 3]
    data = values.reshape(*grid.shape, 1, 3)
    image = nib.Nifti1Image(data, grid.affine)
    image.set_qform(grid.affine, code=1)
    image.set_sform(grid.affine, code=1)
    image.header.set_intent("vector", name="deformation")
    return image


def deformation_fields(
    talairach_xfm: str | Path, head: np.ndarray, grid: Grid
) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """``y_`` (MNI152 to native) and ``iy_`` (native to MNI152) of a subject.

    Args:
        talairach_xfm: ``mri/transforms/talairach.xfm`` of the subject.
        head: Head mask on ``grid``; sets the extent of the MNI152 grid of ``y_``.
        grid: Output grid of the subject.
    """
    to_mni152 = scanner_to_mni152(talairach_xfm)
    iy = deformation_field(grid, to_mni152)
    y = deformation_field(mni152_grid(head, grid, to_mni152), np.linalg.inv(to_mni152))
    return y, iy
