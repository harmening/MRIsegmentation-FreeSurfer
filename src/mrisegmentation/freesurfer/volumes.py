"""Volumes of the FreeSurfer path: output grid, label transfer and tissue masks.

The output grid has the direction cosines and the field of view of the native T1
and 1 mm voxels. FreeSurfer's volumes on its conformed grid (``aseg.mgz``,
``ribbon.mgz``) are transferred onto it once; the extracerebral backend (SAMSEG)
runs on the T1 resampled to it, so its labels need no transfer.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage, spatial

TISSUES = ("air", "skin", "bone", "csf", "gray", "white")

# Spacing within this of 1 mm counts as 1 mm.
SPACING_TOLERANCE = 1e-6
# Output voxels per block of the label transfer.
TRANSFER_BLOCK = 1 << 20
# Source coordinates within this many voxels outside the source lie on its edge.
EDGE_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Grid:
    """A voxel grid: shape and voxel-to-world affine (mm)."""

    shape: tuple[int, int, int]
    affine: np.ndarray

    @classmethod
    def of(cls, image) -> "Grid":
        return cls(tuple(int(n) for n in image.shape[:3]), np.asarray(image.affine, float))

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(float(n) for n in np.linalg.norm(self.affine[:3, :3], axis=0))

    @property
    def voxel_volume(self) -> float:
        return float(abs(np.linalg.det(self.affine[:3, :3])))

    def world(self, ijk: np.ndarray) -> np.ndarray:
        return ijk @ self.affine[:3, :3].T + self.affine[:3, 3]


def output_grid(native: Grid, spacing: float = 1.0) -> Grid:
    """Grid with the direction cosines and field of view of ``native``.

    The voxels are ``spacing`` mm wide. Along an axis whose native spacing is
    already ``spacing``, the native voxel centres are kept; along the others the
    output covers the native field of view and shares its centre. A native grid
    with ``spacing`` mm voxels is returned unchanged.

    Args:
        native: The grid of the native T1.
        spacing: Voxel size of the output grid in mm.

    Returns:
        The output grid.
    """
    linear = native.affine[:3, :3]
    native_spacing = np.linalg.norm(linear, axis=0)
    if np.allclose(native_spacing, spacing, rtol=0, atol=SPACING_TOLERANCE):
        return native
    native_shape = np.array(native.shape, float)
    extent = native_shape * native_spacing
    shape = np.where(
        np.isclose(native_spacing, spacing, rtol=0, atol=SPACING_TOLERANCE),
        native_shape,
        np.ceil(extent / spacing - SPACING_TOLERANCE),
    ).astype(int)
    directions = linear / native_spacing
    centre = native.world((native_shape - 1) / 2)
    affine = np.eye(4)
    affine[:3, :3] = directions * spacing
    affine[:3, 3] = centre - affine[:3, :3] @ ((shape - 1) / 2)
    return Grid(tuple(int(n) for n in shape), affine)


def source_coordinates(target: Grid, source: Grid, ijk: np.ndarray) -> np.ndarray:
    """Voxel coordinates in ``source`` of the voxels ``ijk`` of ``target``, shape (N, 3).

    Coordinates up to ``EDGE_TOLERANCE`` voxels outside the index range of
    ``source`` are moved onto its first or last voxel, so that a target voxel on
    the edge of the source's field of view samples the edge slice rather than the
    outside.
    """
    mapping = np.linalg.solve(source.affine, target.affine)
    coords = ijk @ mapping[:3, :3].T + mapping[:3, 3]
    last = np.array(source.shape, dtype=float) - 1
    coords = np.where((coords < 0) & (coords >= -EDGE_TOLERANCE), 0.0, coords)
    return np.where((coords > last) & (coords <= last + EDGE_TOLERANCE), last, coords)


def grid_indices(grid: Grid, start: int, stop: int) -> np.ndarray:
    """Voxel indices of the C-order flat indices start..stop-1, shape (N, 3)."""
    return np.column_stack(np.unravel_index(np.arange(start, stop), grid.shape)).astype(np.float64)


def resample_image(data: np.ndarray, source: Grid, target: Grid, order: int = 1) -> np.ndarray:
    """Intensities of ``data`` on ``target``; spline of ``order``, zero outside.

    Args:
        data: Image on ``source``.
        source: Grid of ``data``.
        target: Grid to sample on.
        order: Spline order of :func:`scipy.ndimage.map_coordinates`.

    Returns:
        float32 array of the target shape.
    """
    if source.shape == target.shape and np.allclose(source.affine, target.affine):
        return np.asarray(data, dtype=np.float32)
    data = np.asarray(data, dtype=np.float32)
    out = np.empty(target.size, dtype=np.float32)
    for start in range(0, target.size, TRANSFER_BLOCK):
        stop = min(start + TRANSFER_BLOCK, target.size)
        coords = source_coordinates(target, source, grid_indices(target, start, stop))
        out[start:stop] = ndimage.map_coordinates(
            data, coords.T, order=order, mode="constant", cval=0.0
        )
    return out.reshape(target.shape)


def voxels_in_box(grid: Grid, box: Mapping[str, Iterable[float]]) -> np.ndarray:
    """Boolean volume of the voxels whose centre lies in a box in world mm.

    Args:
        grid: The grid.
        box: ``{"x": [low, high], "y": [...], "z": [...]}``, bounds included.
    """
    bounds = np.array([sorted(box[axis]) for axis in "xyz"], float)
    inside = np.zeros(grid.size, dtype=bool)
    for start in range(0, grid.size, TRANSFER_BLOCK):
        stop = min(start + TRANSFER_BLOCK, grid.size)
        world = grid.world(grid_indices(grid, start, stop))
        inside[start:stop] = np.all((world >= bounds[:, 0]) & (world <= bounds[:, 1]), axis=1)
    return inside.reshape(grid.shape)


def erase_boxes(
    data: np.ndarray, grid: Grid, boxes: Iterable[Mapping[str, Iterable[float]]]
) -> list[int]:
    """Set the voxels of boxes in world mm to zero, in place.

    Returns:
        The number of non-zero voxels each box changed.

    Raises:
        ValueError: If a box holds no voxel centre or changes no voxel.
    """
    changed = []
    for box in boxes:
        inside = voxels_in_box(grid, box)
        if not inside.any():
            raise ValueError(f"erase box {dict(box)} holds no voxel centre of the grid.")
        count = int(np.count_nonzero(data[inside]))
        if count == 0:
            raise ValueError(f"erase box {dict(box)} changes no voxel.")
        data[inside] = 0
        changed.append(count)
    return changed


def t1_on_output_grid(
    t1: nib.spatialimages.SpatialImage,
    boxes: Iterable[Mapping[str, Iterable[float]]] = (),
    spacing: float = 1.0,
) -> tuple[nib.Nifti1Image, list[int]]:
    """The native T1 resampled (trilinear) to the output grid, boxes erased.

    Returns:
        The float32 image on the output grid and the voxels each box changed.
    """
    native = Grid.of(t1)
    grid = output_grid(native, spacing)
    data = resample_image(np.asarray(t1.dataobj, dtype=np.float32), native, grid, order=1)
    changed = erase_boxes(data, grid, boxes)
    return nifti(data, grid), changed


def _linear_weights(fraction: np.ndarray) -> np.ndarray:
    """Weights of the 2 neighbours (offsets 0, 1) per axis, shape (N, 3, 2)."""
    return np.stack([1 - fraction, fraction], axis=-1)


def _cubic_bspline_weights(fraction: np.ndarray) -> np.ndarray:
    """Cubic B-spline weights of the 4 neighbours (offsets -1..2) per axis, shape (N, 3, 4)."""
    t = fraction
    return np.stack(
        [
            (1 - t) ** 3 / 6,
            (3 * t**3 - 6 * t**2 + 4) / 6,
            (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
            t**3 / 6,
        ],
        axis=-1,
    )


def _neighbour_labels(
    labels: np.ndarray, base: np.ndarray, offsets: np.ndarray, background: int
) -> np.ndarray:
    """Labels at ``base + offset`` for every offset, background outside, shape (N, K)."""
    corners = base[:, None, :] + offsets[None, :, :]
    inside = np.all((corners >= 0) & (corners < np.array(labels.shape)), axis=2)
    values = np.full(corners.shape[:2], background, dtype=labels.dtype)
    values[inside] = labels[tuple(corners[inside].T)]
    return values


def _neighbour_weights(axis_weights: np.ndarray, offsets: np.ndarray, first: int) -> np.ndarray:
    """Tensor-product weights of the neighbours ``offsets``, shape (N, K)."""
    index = offsets - first
    return (
        axis_weights[:, 0, index[:, 0]]
        * axis_weights[:, 1, index[:, 1]]
        * axis_weights[:, 2, index[:, 2]]
    )


def _label_scores(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per neighbour, the summed weight of all neighbours with its label, shape (N, K)."""
    same = values[:, :, None] == values[:, None, :]
    return np.einsum("nkl,nl->nk", same, weights)


LINEAR_OFFSETS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
CUBIC_OFFSETS = np.array(
    [[i, j, k] for i in range(-1, 3) for j in range(-1, 3) for k in range(-1, 3)]
)
# Scores within this of the largest count as tied.
SCORE_TOLERANCE = 1e-9


def _on_top(scores: np.ndarray) -> np.ndarray:
    """Per row, the entries within ``SCORE_TOLERANCE`` of the row's largest score."""
    return scores >= scores.max(axis=1, keepdims=True) - SCORE_TOLERANCE


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Per row, the column of the first true entry."""
    return np.argmax(mask, axis=1)


def transfer_labels(
    labels: np.ndarray, source: Grid, target: Grid, background: int = 0
) -> tuple[np.ndarray, dict[str, int]]:
    """A label volume moved onto another grid: each label's indicator interpolated, largest wins.

    With trilinear interpolation, a label's indicator at a target voxel is the
    summed weight of the eight surrounding source voxels that carry it. Labels
    whose indicators lie within ``SCORE_TOLERANCE`` of the largest are tied (as at
    a target centre half-way between source centres, from a grid shifted by half a
    voxel). Among tied labels, the indicators interpolated with cubic B-splines,
    which weigh the 4 x 4 x 4 surrounding voxels, decide, with the same tolerance.
    Labels still tied after that are unresolved: the label of the first of the
    eight surrounding voxels, in C order of their offsets (0, 0, 0), (0, 0, 1),
    ..., (1, 1, 1) along the source axes, that carries one of them wins. The
    winner is chosen by comparisons with the tolerance, so it does not depend on
    the order in which the weights are summed or on the memory layout of
    ``labels``.

    Args:
        labels: Integer label volume on ``source``.
        source: Grid of ``labels``.
        target: Grid to transfer to.
        background: Label of the space outside ``source``.

    Returns:
        The label volume on ``target`` (dtype of ``labels``) and counts of the
        tie-breaks: ``ties`` (passed to the cubic weights) and ``unresolved``.
    """
    labels = np.asarray(labels)
    out = np.empty(target.size, dtype=labels.dtype)
    stats = {"ties": 0, "unresolved": 0}
    for start in range(0, target.size, TRANSFER_BLOCK):
        stop = min(start + TRANSFER_BLOCK, target.size)
        coords = source_coordinates(target, source, grid_indices(target, start, stop))
        base = np.floor(coords).astype(np.int64)
        fraction = coords - base
        values = _neighbour_labels(labels, base, LINEAR_OFFSETS, background)
        weights = _neighbour_weights(_linear_weights(fraction), LINEAR_OFFSETS, 0)
        is_top = _on_top(_label_scores(values, weights))
        winner = values[np.arange(len(values)), _first_true(is_top)]
        tied = np.any(is_top & (values != winner[:, None]), axis=1)
        for chunk in np.array_split(np.flatnonzero(tied), max(1, tied.sum() // 16384)):
            if len(chunk) == 0:
                continue
            picked, unresolved = _cubic_winner(
                labels, base[chunk], fraction[chunk], values[chunk], is_top[chunk], background
            )
            winner[chunk] = picked
            stats["ties"] += len(chunk)
            stats["unresolved"] += int(unresolved.sum())
        out[start:stop] = winner
    return out.reshape(target.shape), stats


def transfer_labels_within_tissues(
    labels: np.ndarray,
    source: Grid,
    target: Grid,
    target_tissue: np.ndarray,
    label_tissue: Mapping[int, int],
    background: int = 0,
) -> tuple[np.ndarray, dict[str, int]]:
    """A label volume moved onto another grid, each target voxel choosing among the
    labels of its own tissue.

    ``target_tissue`` gives the tissue code of every target voxel (0 for none).
    A voxel with a tissue takes, among the labels of that tissue
    (``label_tissue``), the one with the largest trilinear indicator, with the tie
    rule of :func:`transfer_labels`. Voxels without a tissue, and voxels none of
    whose eight surrounding source voxels carries a label of their tissue, get
    ``background``. Only the voxels with a tissue are computed.

    Args:
        labels: Integer label volume on ``source``.
        source: Grid of ``labels``.
        target: Grid to transfer to.
        target_tissue: Tissue code per voxel of ``target`` (0: none).
        label_tissue: Tissue code of every label that can be chosen; labels not
            listed are never chosen.
        background: Label of the space outside ``source`` and of voxels left
            without a label.

    Returns:
        The label volume on ``target`` (dtype of ``labels``) and counts:
        ``voxels`` (with a tissue), ``other_tissue_largest`` (a label of another
        tissue had the largest indicator), ``without_label`` (no label of their
        tissue among the eight), ``ties`` and ``unresolved`` as in
        :func:`transfer_labels`.
    """
    labels = np.asarray(labels)
    target_tissue = np.asarray(target_tissue).ravel()
    lookup = np.zeros(
        max(int(labels.max()), max(label_tissue, default=0), background) + 1, np.int64
    )
    for label, tissue in label_tissue.items():
        lookup[label] = tissue
    out = np.full(target.size, background, dtype=labels.dtype)
    voxels = np.flatnonzero(target_tissue)
    stats = {"voxels": len(voxels), "other_tissue_largest": 0, "without_label": 0}
    stats |= {"ties": 0, "unresolved": 0}
    for start in range(0, len(voxels), TRANSFER_BLOCK):
        chunk = voxels[start : start + TRANSFER_BLOCK]
        tissue = target_tissue[chunk][:, None]
        ijk = np.column_stack(np.unravel_index(chunk, target.shape)).astype(np.float64)
        coords = source_coordinates(target, source, ijk)
        base = np.floor(coords).astype(np.int64)
        fraction = coords - base
        values = _neighbour_labels(labels, base, LINEAR_OFFSETS, background)
        weights = _neighbour_weights(_linear_weights(fraction), LINEAR_OFFSETS, 0)
        scores = _label_scores(values, weights)
        rows = np.arange(len(values))
        largest = values[rows, _first_true(_on_top(scores))]
        stats["other_tissue_largest"] += int(np.sum(lookup[largest] != tissue[:, 0]))
        own = lookup[values] == tissue
        has_own = own.any(axis=1)
        stats["without_label"] += int(np.sum(~has_own))
        is_top = own & _on_top(np.where(own, scores, -np.inf))
        winner = np.where(has_own, values[rows, _first_true(is_top)], background)
        tied = has_own & np.any(is_top & (values != winner[:, None]), axis=1)
        for part in np.array_split(np.flatnonzero(tied), max(1, tied.sum() // 16384)):
            if len(part) == 0:
                continue
            picked, unresolved = _cubic_winner(
                labels, base[part], fraction[part], values[part], is_top[part], background
            )
            winner[part] = picked
            stats["ties"] += len(part)
            stats["unresolved"] += int(unresolved.sum())
        out[chunk] = winner
    return out.reshape(target.shape), stats


def fill_from_nearest_of_tissue(
    labels: np.ndarray, tissue: np.ndarray, spacing: Iterable[float], background: int = 0
) -> tuple[np.ndarray, int]:
    """Voxels of a tissue left at ``background`` take the label of the nearest
    labelled voxel of the same tissue.

    Distances are Euclidean in mm through ``spacing``. Among equally near voxels
    the first in C order of the grid wins. Only labels present before the fill are
    copied, so the result does not depend on the order of the filled voxels.

    Args:
        labels: Label volume.
        tissue: Tissue code per voxel of ``labels`` (0: none).
        spacing: Voxel size along each axis in mm.
        background: Label of unlabelled voxels.

    Returns:
        The filled label volume and the number of voxels filled.

    Raises:
        ValueError: If a tissue has unlabelled voxels but no labelled one.
    """
    spacing = np.asarray(tuple(spacing), np.float64)
    out = np.array(labels, copy=True)
    flat_labels, flat_tissue = out.ravel(), np.asarray(tissue).ravel()
    unlabelled = (flat_tissue != 0) & (flat_labels == background)
    filled = 0
    for code in np.unique(flat_tissue[unlabelled]):
        empty = np.flatnonzero(unlabelled & (flat_tissue == code))
        known = np.flatnonzero((flat_tissue == code) & (flat_labels != background))
        if len(known) == 0:
            raise ValueError(f"tissue {code} has no labelled voxel to fill from")
        known_ijk = np.column_stack(np.unravel_index(known, labels.shape))
        empty_ijk = np.column_stack(np.unravel_index(empty, labels.shape))
        tree = spatial.cKDTree(known_ijk * spacing)
        nearest, _ = tree.query(empty_ijk * spacing)
        candidates = tree.query_ball_point(
            empty_ijk * spacing, nearest * (1 + 1e-9) + 1e-9, return_sorted=True
        )
        for voxel, ijk, rows in zip(empty, empty_ijk, candidates, strict=True):
            rows = np.asarray(rows)
            squared = np.sum(((known_ijk[rows] - ijk) * spacing) ** 2, axis=1)
            closest = rows[squared == squared.min()]
            flat_labels[voxel] = flat_labels[known[closest.min()]]
        filled += len(empty)
    return out, filled


def _cubic_winner(labels, base, fraction, linear_values, linear_top, background):
    """Label with the largest cubic B-spline indicator among those on top of the
    trilinear vote (``linear_top``); a tie goes to the first of the eight trilinear
    neighbours (``linear_values``, C order) that carries a tied label.

    Returns:
        The winning labels and a flag per row for a tie left unresolved.
    """
    wide = _neighbour_labels(labels, base, CUBIC_OFFSETS, background)
    wide_weights = _neighbour_weights(_cubic_bspline_weights(fraction), CUBIC_OFFSETS, -1)
    candidate = np.any(
        (wide[:, :, None] == linear_values[:, None, :]) & linear_top[:, None, :], axis=2
    )
    scores = np.where(candidate, _label_scores(wide, wide_weights), -np.inf)
    wide_top = candidate & _on_top(scores)
    linear_tied = np.any(
        (linear_values[:, :, None] == wide[:, None, :]) & wide_top[:, None, :], axis=2
    )
    winner = linear_values[np.arange(len(linear_values)), _first_true(linear_tied)]
    unresolved = np.any(wide_top & (wide != winner[:, None]), axis=1)
    return winner, unresolved


# Tissue of every aseg label inside the brain (FreeSurferColorLUT numbers). Cortex
# comes from ribbon.mgz (see brain_labels); CSF outside the brain (24) is left to the
# extracerebral backend.
ASEG_TISSUE = {
    **dict.fromkeys((2, 41), "white"),  # cerebral white matter
    **dict.fromkeys((3, 42), "gray"),  # cerebral cortex
    **dict.fromkeys((4, 43, 5, 44, 14, 15, 72), "csf"),  # ventricles
    **dict.fromkeys((7, 46), "white"),  # cerebellar white matter
    **dict.fromkeys((8, 47), "gray"),  # cerebellar cortex
    **dict.fromkeys((10, 49, 11, 50, 12, 51, 13, 52), "gray"),  # thalamus, basal ganglia
    16: "white",  # brainstem
    **dict.fromkeys((17, 53, 18, 54, 26, 58), "gray"),  # hippocampus, amygdala, accumbens
    **dict.fromkeys((28, 60), "gray"),  # ventral diencephalon, subcortical grey in aseg.stats
    **dict.fromkeys((30, 62), "gray"),  # vessel, inside the basal ganglia
    **dict.fromkeys((31, 63), "csf"),  # choroid plexus, inside the ventricles
    **dict.fromkeys((77, 78, 79), "white"),  # white matter hypointensities
    80: "gray",  # non-white-matter hypointensities
    85: "white",  # optic chiasm
    **dict.fromkeys((251, 252, 253, 254, 255), "white"),  # corpus callosum
}
CORTEX_LABELS = {"lh": 3, "rh": 42}
RIBBON_CORTEX = {3: 3, 42: 42}
RIBBON_WHITE = {2: 2, 41: 41}
EXTRACEREBRAL_CSF = 24

# Tissue of every label of SAMSEG's default atlas; "brain" is left to aseg and ribbon,
# "unknown" is air inside the head and background outside it.
SAMSEG_TISSUE = {
    0: "unknown",
    **dict.fromkeys(
        (2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28, 30, 31),
        "brain",
    ),
    **dict.fromkeys(
        (41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63, 72, 77, 80, 85),
        "brain",
    ),
    24: "csf",
    165: "bone",  # Skull
    258: "skin",  # Soft_Nonbrain_Tissue: skin, fat, muscle
    259: "skin",  # Fluid_Inside_Eyes: the eyes count as soft tissue
}

# Tissue of every label of SAMSEG's atlas samseg+cc+pons+verm+charm+wmcrowns
# (FreeSurfer 8.2), which splits the default atlas's skull and soft tissue into the
# structures of SimNIBS charm's atlas. Same conventions as SAMSEG_TISSUE. Arteries (902)
# and veins (914) are labels of their own and are mapped to CSF.
SAMSEG_CHARM_COMBINED_TISSUE = {
    0: "unknown",
    **dict.fromkeys(
        (2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28, 30, 31),
        "brain",
    ),
    **dict.fromkeys(
        (41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63, 77, 80, 85),
        "brain",
    ),
    **dict.fromkeys((34, 66), "brain"),  # white matter crowns
    **dict.fromkeys((183, 184), "brain"),  # vermis area
    192: "brain",  # corpus callosum
    267: "brain",  # pons belly area
    **dict.fromkeys((11300, 12300), "brain"),  # high-myelin cortex
    126: "brain",  # spinal cord: the brainstem's continuation, CSF below the brain mask
    24: "csf",
    902: "csf",  # artery
    914: "csf",  # vein: the dural venous sinuses, inside the CSF space
    **dict.fromkeys((915, 916), "bone"),  # cortical and cancellous bone
    262: "air",  # paranasal sinus
    911: "skin",
    907: "skin",  # other tissues: fat, muscle, connective tissue
    908: "skin",  # rectus muscles of the eye
    909: "skin",  # mucosa lining the sinuses and the nasal cavity
    930: "skin",  # optic nerve, in the orbit
    259: "skin",  # fluid inside the eyes: the eyes count as soft tissue
}

# Label table of each SAMSEG atlas and its folder under $FREESURFER_HOME/average/samseg
# (None: run_samseg's default).
SAMSEG_ATLASES = {
    "charm-combined": (SAMSEG_CHARM_COMBINED_TISSUE, "samseg+cc+pons+verm+charm+wmcrowns"),
    "default": (SAMSEG_TISSUE, None),
}

TISSUE_CODE = {name: code for code, name in enumerate(TISSUES, start=1)}


def _codes(labels: np.ndarray, table: Mapping[int, str], tissue_code: Mapping[str, int], name: str):
    """Look up ``table`` for every voxel; unknown labels raise naming ``name``."""
    present = np.unique(labels)
    missing = sorted(set(present.tolist()) - set(table))
    if missing:
        raise ValueError(f"{name}: labels without a tissue: {missing}")
    lookup = np.zeros(int(present.max()) + 1, dtype=np.uint8)
    for label in present:
        lookup[label] = tissue_code[table[int(label)]]
    return lookup[labels]


def label_tissue_codes(labels: Iterable[int], cortex: Iterable[int]) -> dict[int, int]:
    """Tissue code of every brain label among ``labels``: ``aseg`` labels by
    :data:`ASEG_TISSUE`, the ``cortex`` codes (parcels) as gray matter.

    Unlabelled voxels (0) and the CSF outside the brain (24) have no tissue.

    Raises:
        ValueError: If a label is none of these.
    """
    cortex = set(cortex)
    codes, unknown = {}, []
    for label in labels:
        if label in cortex:
            codes[label] = TISSUE_CODE["gray"]
        elif label in ASEG_TISSUE:
            codes[label] = TISSUE_CODE[ASEG_TISSUE[label]]
        elif label not in (0, EXTRACEREBRAL_CSF):
            unknown.append(label)
    if unknown:
        raise ValueError(f"labels without a tissue: {sorted(unknown)}")
    return codes


def brain_labels(aseg: np.ndarray, ribbon: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """aseg with the cerebral cortex taken from ribbon.mgz (same conformed grid).

    aseg's CSF outside the brain (24) becomes unlabelled. Ribbon cortex voxels
    become aseg's cortex label of their hemisphere. aseg cortex voxels outside the
    ribbon cortex become cerebral white matter where ribbon says white matter, and
    unlabelled (outside the brain) elsewhere.

    Returns:
        The label volume and the number of voxels each rule changed.
    """
    labels = np.asarray(aseg).astype(np.int32)
    ribbon = np.asarray(ribbon)
    stats = {}
    extracerebral_csf = labels == EXTRACEREBRAL_CSF
    stats["extracerebral_csf_to_outside"] = int(
        np.sum(extracerebral_csf & ~np.isin(ribbon, list(RIBBON_CORTEX)))
    )
    labels[extracerebral_csf] = 0
    aseg_cortex = np.isin(labels, list(CORTEX_LABELS.values()))
    ribbon_cortex = np.isin(ribbon, list(RIBBON_CORTEX))
    stats["ribbon_cortex_not_aseg_cortex"] = int(np.sum(ribbon_cortex & ~aseg_cortex))
    to_white = aseg_cortex & ~ribbon_cortex & np.isin(ribbon, list(RIBBON_WHITE))
    to_outside = aseg_cortex & ~ribbon_cortex & ~np.isin(ribbon, list(RIBBON_WHITE))
    stats["aseg_cortex_to_white"] = int(to_white.sum())
    stats["aseg_cortex_to_outside"] = int(to_outside.sum())
    for ribbon_label, cortex_label in RIBBON_CORTEX.items():
        labels[ribbon == ribbon_label] = cortex_label
    for ribbon_label, white_label in RIBBON_WHITE.items():
        labels[to_white & (ribbon == ribbon_label)] = white_label
    labels[to_outside] = 0
    return labels, stats


def largest_component(mask: np.ndarray) -> np.ndarray:
    """The largest face-connected component of a boolean volume."""
    components, count = ndimage.label(mask)
    if count <= 1:
        return mask.copy()
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    return components == np.argmax(sizes)


def fill_holes(mask: np.ndarray, in_slices: bool) -> np.ndarray:
    """Fill the cavities of a boolean volume; with ``in_slices`` also the holes of
    every slice along each axis (cavities open to the outside only through the
    third dimension, such as nostrils and ear canals)."""
    filled = mask.copy()
    if in_slices:
        for axis in range(3):
            structure = np.zeros((3, 3, 3), dtype=bool)
            index = [slice(None)] * 3
            index[axis] = 1
            structure[tuple(index)] = ndimage.generate_binary_structure(2, 1)
            filled |= ndimage.binary_fill_holes(mask, structure)
    return ndimage.binary_fill_holes(filled)


def tissue_volume(
    brain: np.ndarray,
    samseg: np.ndarray,
    fill_slices: bool = True,
    samseg_table: Mapping[int, str] = SAMSEG_CHARM_COMBINED_TISSUE,
) -> tuple[np.ndarray, dict]:
    """One tissue code per voxel (0 background, 1.. as TISSUES) on the output grid.

    Inside the brain mask (every labelled voxel of ``brain``) aseg and ribbon
    decide; outside it SAMSEG decides, its brain labels becoming CSF. The head
    mask is SAMSEG's non-background together with the brain mask, its largest
    component, holes filled; SAMSEG's unknown voxels inside it are air.

    Args:
        brain: :func:`brain_labels` transferred to the output grid.
        samseg: SAMSEG's ``seg.mgz`` on the output grid.
        fill_slices: Also fill the holes of every slice (see :func:`fill_holes`).
        samseg_table: Tissue of every label of the SAMSEG atlas that made
            ``samseg`` (a table of :data:`SAMSEG_ATLASES`).

    Returns:
        The tissue code volume (uint8) and counts of the rules.
    """
    brain_mask = brain != 0
    codes = np.zeros(brain.shape, dtype=np.uint8)
    codes[brain_mask] = _codes(brain[brain_mask], ASEG_TISSUE, TISSUE_CODE, "aseg")

    samseg_codes = {**TISSUE_CODE, "brain": 254, "unknown": 255}
    extracerebral = _codes(samseg, samseg_table, samseg_codes, "SAMSEG")
    stats = {
        "brain_mask_voxels": int(brain_mask.sum()),
        "samseg_brain_outside_brain_mask_to_csf": int(np.sum((extracerebral == 254) & ~brain_mask)),
        "samseg_extracerebral_inside_brain_mask": {
            name: int(np.sum((extracerebral == samseg_codes[name]) & brain_mask))
            for name in ("air", "skin", "bone", "csf", "unknown")
        },
    }
    extracerebral[extracerebral == 254] = TISSUE_CODE["csf"]

    connected = largest_component((samseg != 0) | brain_mask)
    head = fill_holes(connected, fill_slices)
    stats["head_voxels"] = int(head.sum())
    stats["non_background_outside_largest_component"] = int(
        np.sum(((samseg != 0) | brain_mask) & ~connected)
    )
    stats["filled_voxels"] = int(np.sum(head & ~connected))

    outside = head & ~brain_mask
    codes[outside] = extracerebral[outside]
    codes[outside & (codes == 255)] = TISSUE_CODE["air"]
    codes[~head] = 0
    return codes, stats


def nifti(data: np.ndarray, grid: Grid) -> nib.Nifti1Image:
    """NIfTI-1 image of ``data`` on ``grid`` with qform and sform set."""
    image = nib.Nifti1Image(data, grid.affine)
    image.set_qform(grid.affine, code=1)
    image.set_sform(grid.affine, code=1)
    return image
