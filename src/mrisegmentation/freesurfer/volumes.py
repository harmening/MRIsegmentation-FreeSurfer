"""Volumes of the FreeSurfer path: label transfer and tissue masks.

Every volume lies on the grid of the input T1. FreeSurfer's labelled volume (``aseg``
with the atlas parcels, from ``mri_surf2volseg``) is moved from the conformed grid
onto that grid by :func:`transfer_tissue_then_label`; SAMSEG runs on the input T1
itself.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage

TISSUES = ("air", "skin", "bone", "csf", "gray", "white")

# Voxels per block of the computations over a whole grid.
BLOCK = 1 << 20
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

    def world(self, ijk: np.ndarray) -> np.ndarray:
        return ijk @ self.affine[:3, :3].T + self.affine[:3, 3]

    def same_as(self, other: "Grid", atol: float = 1e-4) -> bool:
        return self.shape == other.shape and np.allclose(self.affine, other.affine, atol=atol)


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
    for start in range(0, target.size, BLOCK):
        stop = min(start + BLOCK, target.size)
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
    for start in range(0, len(voxels), BLOCK):
        chunk = voxels[start : start + BLOCK]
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


def transfer_tissue_then_label(
    labels: np.ndarray,
    source: Grid,
    target: Grid,
    label_tissue: Mapping[int, int],
    background: int = 0,
) -> tuple[np.ndarray, dict[str, int]]:
    """A label volume moved onto another grid, the tissue of each voxel decided first.

    The tissue of a target voxel is the vote of :func:`transfer_labels` over the
    source with every label replaced by its tissue (``label_tissue``, which must
    cover every label of ``labels`` and ``background``). The voxel then takes,
    among the labels of that tissue, the one with the largest weight
    (:func:`transfer_labels_within_tissues`). The tissue of a voxel therefore does
    not depend on how a tissue is split into labels.

    Returns:
        The label volume on ``target`` and counts: ``tissue_ties`` and
        ``tissue_unresolved`` of the tissue vote, ``ties``, ``unresolved`` and
        ``other_tissue_largest`` of the label vote.

    Raises:
        ValueError: If a label has no tissue code or a tissue code is 0.
        RuntimeError: If a voxel's tissue has no label among its eight neighbours.
    """
    labels = np.asarray(labels)
    present = np.unique(labels).tolist()
    missing = sorted((set(present) | {background}) - set(label_tissue))
    if missing:
        raise ValueError(f"labels without a tissue code: {missing}")
    if 0 in label_tissue.values():
        raise ValueError("tissue code 0 is reserved for voxels without a tissue")
    lookup = np.zeros(max(max(present), background) + 1, np.uint8)
    for label in {*present, background}:
        lookup[label] = label_tissue[label]
    tissue, tissue_stats = transfer_labels(
        lookup[labels], source, target, background=label_tissue[background]
    )
    moved, stats = transfer_labels_within_tissues(
        labels, source, target, tissue, label_tissue, background
    )
    if stats["without_label"]:
        raise RuntimeError(f"{stats['without_label']} voxels without a label of their tissue")
    return moved, {
        "tissue_ties": tissue_stats["ties"],
        "tissue_unresolved": tissue_stats["unresolved"],
        "ties": stats["ties"],
        "unresolved": stats["unresolved"],
        "other_tissue_largest": stats["other_tissue_largest"],
    }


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


# Tissue of every aseg label inside the brain (FreeSurferColorLUT numbers). The CSF
# outside the brain (24) is left to SAMSEG.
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
EXTRACEREBRAL_CSF = 24
# Cortex labels of ribbon.mgz, the same numbers as aseg's (left 3, right 42).
RIBBON_CORTEX = (3, 42)


def cortex_from_ribbon(aseg: np.ndarray, ribbon: np.ndarray) -> tuple[np.ndarray, int]:
    """aseg with ribbon.mgz's cortex where aseg says CSF outside the brain (24).

    Those voxels take the ribbon's cortex label of their hemisphere (3 or 42); every
    other voxel keeps its aseg label. Both volumes lie on the conformed grid.

    Returns:
        The label volume (dtype of ``aseg``) and the number of voxels changed.
    """
    aseg = np.asarray(aseg)
    ribbon = np.asarray(ribbon)
    if aseg.shape != ribbon.shape:
        raise ValueError(f"aseg {aseg.shape} and ribbon {ribbon.shape} differ in shape.")
    changed = (aseg == EXTRACEREBRAL_CSF) & np.isin(ribbon, RIBBON_CORTEX)
    return np.where(changed, ribbon, aseg).astype(aseg.dtype), int(changed.sum())


# Medial-wall code of each hemisphere's cortex label (annotation index 0 of the atlas).
MEDIAL_WALL_CODE = {3: 1000, 42: 2000}


def medial_wall_cortex(cortex_input: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict]:
    """Labels of ``mri_surf2volseg`` with the medial-wall code of the hemisphere
    (1000, 2000) where its input says cortex (3, 42) and its output 0.

    Args:
        cortex_input: The ``--i`` volume of ``mri_surf2volseg``.
        labels: Its output, on the same grid.

    Returns:
        The label volume (dtype of ``labels``) and the voxels changed per code.
    """
    cortex_input = np.asarray(cortex_input)
    labels = np.asarray(labels)
    if cortex_input.shape != labels.shape:
        raise ValueError(f"input {cortex_input.shape} and labels {labels.shape} differ in shape.")
    out = labels.copy()
    changed = {}
    for cortex, code in MEDIAL_WALL_CODE.items():
        voxels = (cortex_input == cortex) & (labels == 0)
        out[voxels] = code
        changed[code] = int(voxels.sum())
    return out, changed


# Tissue of every label of SAMSEG's default atlas; "brain" is left to the labelled
# volume, "unknown" is air inside the head and background outside it.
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
# (default: the folder run_samseg takes without --atlas).
SAMSEG_ATLASES = {
    "charm-combined": (SAMSEG_CHARM_COMBINED_TISSUE, "samseg+cc+pons+verm+charm+wmcrowns"),
    "default": (SAMSEG_TISSUE, "20Subjects_smoothing2_down2_smoothingForAffine2"),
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


# Tissue code of the labels without a tissue (0, 24) in the move onto the input grid.
OUTSIDE_BRAIN = len(TISSUES) + 1


def transfer_tissue_codes(labels: Iterable[int], cortex: Iterable[int]) -> dict[int, int]:
    """:func:`label_tissue_codes` with 0 and 24 as one class ``OUTSIDE_BRAIN``."""
    codes = label_tissue_codes(labels, cortex)
    return codes | dict.fromkeys((0, EXTRACEREBRAL_CSF), OUTSIDE_BRAIN)


def brain_tissue(labels: np.ndarray, cortex: Iterable[int]) -> np.ndarray:
    """Tissue code (uint8, 0 outside the brain) of every voxel of a labelled volume.

    Args:
        labels: ``aseg`` labels with the atlas parcels (``mri_surf2volseg``).
        cortex: The parcel codes, all gray matter.
    """
    labels = np.asarray(labels).astype(np.int64)
    present = np.unique(labels)
    lookup = np.zeros(int(present.max()) + 1, dtype=np.uint8)
    for label, code in label_tissue_codes(present.tolist(), cortex).items():
        lookup[label] = code
    return lookup[labels]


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
    """One tissue code per voxel (0 background, 1.. as TISSUES) on the input grid.

    Inside the brain mask (every voxel with a tissue in ``brain``) the labelled
    volume decides; outside it SAMSEG decides, its brain labels becoming CSF. The
    head mask is SAMSEG's non-background together with the brain mask, its largest
    component, holes filled; SAMSEG's unknown voxels inside it are air.

    Args:
        brain: Tissue codes of the labelled volume (:func:`brain_tissue`).
        samseg: SAMSEG's ``seg.mgz`` on the same grid.
        fill_slices: Also fill the holes of every slice (see :func:`fill_holes`).
        samseg_table: Tissue of every label of the SAMSEG atlas that made
            ``samseg`` (a table of :data:`SAMSEG_ATLASES`).

    Returns:
        The tissue code volume (uint8) and counts of the rules.
    """
    brain_mask = brain != 0
    codes = np.where(brain_mask, brain, 0).astype(np.uint8)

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
