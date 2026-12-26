"""MNI152 coordinates of a FreeSurfer subject as SPM-format deformation fields.

Two registrations of recon-all can give them:

- ``synthmorph``: the nonlinear SynthMorph registration of recon-all 8 to the
  MNI152 2009c asymmetric template (``mri/transforms/synthmorph.1.0mm.1.0mm/``),
  converted by ``mri_warp_convert --outras`` into two RAS displacement fields: the
  forward warp on the template grid (scanner RAS minus MNI152 position) and the
  inverse warp on the conformed grid (MNI152 minus scanner RAS position);
- ``talairach``: the affine ``talairach.xfm`` (scanner RAS to MNI305) followed by
  FreeSurfer's fixed affine from MNI305 to MNI152.

Both are written as two fields in SPM's format, 5-D (X, Y, Z, 1, 3), each voxel
holding a world position in mm:

- ``iy_`` on the grid of the input T1, holding MNI152 positions;
- ``y_`` on an MNI152 grid around the head, holding scanner RAS positions.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from mrisegmentation.freesurfer.volumes import BLOCK, Grid, grid_indices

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
REGISTRATIONS = ("synthmorph", "talairach")
# Template space of each registration, as written to segmentation.json.
TEMPLATE_SPACES = {"synthmorph": "MNI152NLin2009cAsym", "talairach": "MNI152"}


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


class Affine:
    """An affine transform as a map of world positions (N, 3)."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = np.asarray(matrix, float)

    def __call__(self, world: np.ndarray) -> np.ndarray:
        return world @ self.matrix[:3, :3].T + self.matrix[:3, 3]


class Displacement:
    """A RAS displacement field (``mri_warp_convert --outras``) as a map of positions.

    A position x goes to x + d(x), with d interpolated trilinearly; outside the
    field's grid the displacement of the nearest edge voxel is used.
    """

    def __init__(self, image: nib.spatialimages.SpatialImage):
        if image.shape[3:] not in ((1, 3), (3,)):
            raise ValueError(f"not a displacement field of three components: {image.shape}")
        self.data = np.asarray(image.dataobj, dtype=np.float32).reshape(*image.shape[:3], 3)
        self.world_to_ijk = np.linalg.inv(np.asarray(image.affine, float))

    def __call__(self, world: np.ndarray) -> np.ndarray:
        ijk = world @ self.world_to_ijk[:3, :3].T + self.world_to_ijk[:3, 3]
        displacement = np.stack(
            [
                ndimage.map_coordinates(self.data[..., c], ijk.T, order=1, mode="nearest")
                for c in range(3)
            ],
            axis=1,
        )
        return world + displacement


def mni152_grid(mni_points: np.ndarray, spacing: float = 1.0) -> Grid:
    """Axis-aligned MNI152 grid (RAS) holding the points, with a margin."""
    low = np.floor(mni_points.min(axis=0) - MNI_GRID_MARGIN_MM)
    high = np.ceil(mni_points.max(axis=0) + MNI_GRID_MARGIN_MM)
    shape = np.floor((high - low) / spacing).astype(int) + 1
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = low
    return Grid(tuple(int(n) for n in shape), affine)


def bounding_box_corners(mask: np.ndarray) -> np.ndarray:
    """Voxel indices of the eight corners of the bounding box of a mask, (8, 3)."""
    ijk = np.argwhere(mask)
    low, high = ijk.min(axis=0), ijk.max(axis=0)
    unit = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
    return unit * (high - low) + low


def positions(grid: Grid, mapping) -> np.ndarray:
    """``mapping`` applied to the world position of every voxel of ``grid``, (N, 3) float32."""
    values = np.empty((grid.size, 3), dtype=np.float32)
    for start in range(0, grid.size, BLOCK):
        stop = min(start + BLOCK, grid.size)
        values[start:stop] = mapping(grid.world(grid_indices(grid, start, stop)))
    return values


def deformation_image(grid: Grid, values: np.ndarray) -> nib.Nifti1Image:
    """SPM-format deformation field on ``grid`` from per-voxel positions (C order)."""
    image = nib.Nifti1Image(values.reshape(*grid.shape, 1, 3), grid.affine)
    image.set_qform(grid.affine, code=1)
    image.set_sform(grid.affine, code=1)
    image.header.set_intent("vector", name="deformation")
    return image


def deformation_fields(
    to_mni152, to_native, head: np.ndarray, grid: Grid
) -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """``y_`` (MNI152 to native) and ``iy_`` (native to MNI152) of a subject.

    The MNI152 grid of ``y_`` holds the MNI152 positions of the head voxels and of
    the corners of the head's bounding box, with a margin.

    Args:
        to_mni152: Map of scanner RAS positions (N, 3) to MNI152 positions.
        to_native: Map of MNI152 positions to scanner RAS positions.
        head: Head mask on ``grid``.
        grid: Grid of the input T1.
    """
    mni = positions(grid, to_mni152)
    iy = deformation_image(grid, mni)
    corners = to_mni152(grid.world(bounding_box_corners(head)))
    y_grid = mni152_grid(np.vstack([mni[np.asarray(head).ravel()], corners]))
    y = deformation_image(y_grid, positions(y_grid, to_native))
    return y, iy


def talairach_maps(talairach_xfm: str | Path) -> tuple[Affine, Affine]:
    """Maps to and from MNI152 of ``talairach.xfm`` and the MNI305-to-MNI152 affine."""
    to_mni152 = scanner_to_mni152(talairach_xfm)
    return Affine(to_mni152), Affine(np.linalg.inv(to_mni152))


def synthmorph_maps(forward: str | Path, inverse: str | Path) -> tuple[Displacement, Displacement]:
    """Maps to and from MNI152 of the SynthMorph warps as RAS displacement fields.

    Args:
        forward: Field on the template grid, MNI152 to scanner RAS.
        inverse: Field on the conformed grid, scanner RAS to MNI152.
    """
    return Displacement(nib.load(inverse)), Displacement(nib.load(forward))
