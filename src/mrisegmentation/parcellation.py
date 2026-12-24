"""Cortical parcels of a subject from an atlas on fsaverage.

Each subject vertex takes the label of the nearest fsaverage vertex on the
registered spheres (``?h.sphere.reg`` of the subject and of fsaverage), either
computed here (:func:`vertex_labels`) or read from the subject annotation that
FreeSurfer's ``mri_surf2surf`` maps from the atlas (:func:`subject_labels`). The
results are written as ``parcels.json`` (one entry per hemisphere and parcel
with 0-based vertex indices, colour in 0..1, name and hemisphere) and as one
labelmap per hemisphere (``key``, ``name``, ``color`` per atlas label).

The labelled volume of an atlas (cortex parcels and ``aseg`` structures) has one
lookup table in FreeSurfer's colour table format: left parcel k has the code
1000 + k, right parcel k 2000 + k, with k the annotation index.
"""

import hashlib
import json
import re
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

HEMISPHERES = {"lh": "LH", "rh": "RH"}
CORTEX_CODE_OFFSET = {"lh": 1000, "rh": 2000}
LABELMAP_HEMISPHERE = {"lh": "L", "rh": "R"}

_CBIG = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
    "d1454a611f7de10a3b36665e6fbb3fb6c770d140/stable_projects/brain_parcellation/"
    "Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label/"
)
# Atlases on fsaverage, fetched from a pinned upstream commit and checked by SHA256.
ATLASES = {
    "Schaefer17_600": {
        "lh": (
            _CBIG + "lh.Schaefer2018_600Parcels_17Networks_order.annot",
            "dfc93d71adb4d257a95b5b5e1606b408e78e9089e3cdabf6f99b82a25bbd7a74",
        ),
        "rh": (
            _CBIG + "rh.Schaefer2018_600Parcels_17Networks_order.annot",
            "580be858a4bbbf6a939d24e90300c75d211c28b7c2b1049ad82d1b5232b90dd9",
        ),
    },
}


@dataclass(frozen=True)
class Atlas:
    """One hemisphere of an fsaverage annotation, with names in output form."""

    labels: np.ndarray  # label index per fsaverage vertex
    names: list[str]
    colors: np.ndarray  # RGB 0..255 per label index
    keys: np.ndarray  # FreeSurfer annotation value r + 256 g + 65536 b
    transparency: np.ndarray  # 0..255 per label index, the colour table's fourth column


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_atlas(name: str, hemisphere: str, destination: str | Path) -> Path:
    """Download one hemisphere of an atlas annotation and check its SHA256.

    Raises:
        ValueError: If the downloaded file has another SHA256.
    """
    url, expected = ATLASES[name][hemisphere]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    urllib.request.urlretrieve(url, partial)
    digest = sha256(partial)
    if digest != expected:
        partial.unlink()
        raise ValueError(f"{url}: SHA256 {digest}, expected {expected}")
    partial.replace(destination)
    return destination


def output_name(annot_name: str, hemisphere: str) -> str:
    """``17Networks_LH_VisCent_ExStr_1`` -> ``VisCent_ExStr_1_LH``; other names get the suffix."""
    tag = HEMISPHERES[hemisphere]
    match = re.fullmatch(rf"\d+Networks_{tag}_(.+)", annot_name)
    return f"{match.group(1) if match else annot_name}_{tag}"


def read_atlas(annot: str | Path, hemisphere: str) -> Atlas:
    """An fsaverage annotation with names converted by :func:`output_name`.

    Raises:
        ValueError: If a vertex has no label.
    """
    labels, ctab, names = nib.freesurfer.read_annot(annot)
    if np.any(labels < 0):
        raise ValueError(f"{annot}: {np.sum(labels < 0)} vertices have no label.")
    return Atlas(
        labels=labels,
        names=[output_name(n.decode(), hemisphere) for n in names],
        colors=ctab[:, :3],
        keys=ctab[:, 4],
        transparency=ctab[:, 3],
    )


def vertex_labels(
    subject_sphere_reg: np.ndarray, atlas_sphere_reg: np.ndarray, atlas: Atlas
) -> np.ndarray:
    """Atlas label index of every subject vertex: nearest atlas vertex on the registered spheres."""
    _, nearest = cKDTree(atlas_sphere_reg).query(subject_sphere_reg, workers=-1)
    return atlas.labels[nearest]


def subject_labels(annot: str | Path, atlas: Atlas, hemisphere: str) -> np.ndarray:
    """Atlas label index of every subject vertex, from an annotation mapped from ``atlas``.

    Raises:
        ValueError: If a vertex has no label, or the annotation's labels are not
            those of ``atlas`` in the same order.
    """
    subject = read_atlas(annot, hemisphere)
    if subject.names != atlas.names or not np.array_equal(subject.keys, atlas.keys):
        raise ValueError(f"{annot}: its labels are not those of the atlas.")
    return subject.labels


def parcels_entries(labels: dict[str, np.ndarray], atlases: dict[str, Atlas]) -> list[dict]:
    """Entries of ``parcels.json`` for the hemispheres in order (left first).

    Args:
        labels: Label index per vertex of each hemisphere's surface; vertex
            indices run over the hemispheres in the order of the mapping.
        atlases: The atlas of each hemisphere.

    Returns:
        One entry per hemisphere and label that has a vertex, in atlas order.
    """
    entries, offset = [], 0
    for hemisphere, hemisphere_labels in labels.items():
        atlas = atlases[hemisphere]
        order = np.argsort(hemisphere_labels, kind="stable")
        bounds = np.searchsorted(hemisphere_labels[order], np.arange(len(atlas.names) + 1))
        for index, name in enumerate(atlas.names):
            vertices = order[bounds[index] : bounds[index + 1]] + offset
            if len(vertices) == 0:
                continue
            entries.append(
                {
                    "Vertices": vertices.tolist(),
                    "Color": (atlas.colors[index] / 255).tolist(),
                    "Label": name,
                    "Region": HEMISPHERES[hemisphere],
                }
            )
        offset += len(hemisphere_labels)
    return entries


def labelmap_entries(atlas: Atlas) -> list[dict]:
    """Entries ``key``, ``name``, ``color`` (0..1) of every atlas label, in index order."""
    return [
        {"key": int(key), "name": name, "color": (color / 255).tolist()}
        for key, name, color in zip(atlas.keys, atlas.names, atlas.colors, strict=True)
    ]


def write_json(path: str | Path, content) -> None:
    Path(path).write_text(json.dumps(content, indent=1))


def cortex_codes(atlases: Mapping[str, Atlas]) -> dict[int, tuple[str, tuple[int, ...]]]:
    """Code, name and RGBA colour of every parcel in the labelled volume."""
    return {
        CORTEX_CODE_OFFSET[hemisphere] + index: (
            name,
            (*(int(c) for c in atlas.colors[index]), int(atlas.transparency[index])),
        )
        for hemisphere, atlas in atlases.items()
        for index, name in enumerate(atlas.names)
    }


def read_color_table(path: str | Path) -> dict[int, tuple[str, tuple[int, ...]]]:
    """A colour table in FreeSurfer's text format (``index name R G B A`` per line)."""
    table = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[0].startswith("#"):
            continue
        table[int(fields[0])] = (fields[1], tuple(int(v) for v in fields[2:6]))
    return table


def write_color_table(path: str | Path, table: Mapping[int, tuple[str, tuple[int, ...]]]) -> None:
    """Write a colour table in FreeSurfer's text format, in code order."""
    width = max(len(name) for name, _ in table.values()) + 2
    lines = [
        f"{code:<6d}{name:<{width}s}" + "".join(f"{value:<4d}" for value in rgba).rstrip()
        for code, (name, rgba) in sorted(table.items())
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def volume_color_table(
    codes: np.ndarray,
    atlases: Mapping[str, Atlas],
    freesurfer_table: Mapping[int, tuple[str, tuple[int, ...]]],
) -> dict[int, tuple[str, tuple[int, ...]]]:
    """Colour table of the codes of a labelled volume, with 0 as ``Unknown``.

    Parcels take their names and colours from the atlas, every other code from
    ``freesurfer_table`` (FreeSurfer's ``FreeSurferColorLUT.txt``).

    Raises:
        ValueError: If a code is in neither.
    """
    parcels = cortex_codes(atlases)
    table = {0: ("Unknown", (0, 0, 0, 0))}
    for code in np.unique(codes).tolist():
        if code == 0:
            continue
        entry = parcels.get(code) or freesurfer_table.get(code)
        if entry is None:
            raise ValueError(f"code {code} is neither a parcel nor in FreeSurfer's colour table.")
        table[code] = entry
    return table
