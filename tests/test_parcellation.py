"""Vertex labels from an fsaverage atlas, parcels.json, labelmaps and colour tables."""

import json

import nibabel as nib
import numpy as np
import pytest

from mrisegmentation import parcellation


def test_output_name():
    assert parcellation.output_name("17Networks_LH_VisCent_ExStr_1", "lh") == "VisCent_ExStr_1_LH"
    assert parcellation.output_name("17Networks_RH_TempPar_13", "rh") == "TempPar_13_RH"
    assert (
        parcellation.output_name("Background+FreeSurfer_Defined_Medial_Wall", "rh")
        == "Background+FreeSurfer_Defined_Medial_Wall_RH"
    )


def write_atlas(path, labels):
    ctab = np.array([[1, 1, 1, 0], [120, 18, 135, 0], [70, 130, 180, 0]])
    keys = ctab[:, 0] + 256 * ctab[:, 1] + 65536 * ctab[:, 2]
    names = [
        b"Background+FreeSurfer_Defined_Medial_Wall",
        b"17Networks_LH_A_1",
        b"17Networks_LH_B_2",
    ]
    nib.freesurfer.write_annot(path, labels, np.c_[ctab, keys], names, fill_ctab=False)


def test_vertex_labels_nearest_on_sphere(tmp_path):
    """Analytic oracle: subject vertices next to known atlas vertices take their label."""
    atlas_sphere = 100 * np.eye(3)
    write_atlas(tmp_path / "lh.annot", np.array([0, 1, 2]))
    atlas = parcellation.read_atlas(tmp_path / "lh.annot", "lh")
    subject = np.array([[99.0, 5, 0], [3, 98, 2], [0, 4, 99], [97, 0, 9]])
    np.testing.assert_array_equal(
        parcellation.vertex_labels(subject, atlas_sphere, atlas), [0, 1, 2, 0]
    )
    assert atlas.names == ["Background+FreeSurfer_Defined_Medial_Wall_LH", "A_1_LH", "B_2_LH"]


def test_parcels_entries_and_labelmap(tmp_path):
    write_atlas(tmp_path / "lh.annot", np.array([0, 1, 2]))
    left = parcellation.read_atlas(tmp_path / "lh.annot", "lh")
    right = parcellation.Atlas(
        left.labels,
        [n.replace("_LH", "_RH") for n in left.names],
        left.colors,
        left.keys,
        left.transparency,
    )
    entries = parcellation.parcels_entries(
        {"lh": np.array([1, 1, 0, 2]), "rh": np.array([2, 0, 2])}, {"lh": left, "rh": right}
    )
    assert [(e["Label"], e["Vertices"], e["Region"]) for e in entries] == [
        ("Background+FreeSurfer_Defined_Medial_Wall_LH", [2], "LH"),
        ("A_1_LH", [0, 1], "LH"),
        ("B_2_LH", [3], "LH"),
        ("Background+FreeSurfer_Defined_Medial_Wall_RH", [5], "RH"),
        ("B_2_RH", [4, 6], "RH"),
    ]
    np.testing.assert_allclose(entries[1]["Color"], np.array([120, 18, 135]) / 255)
    labelmap = parcellation.labelmap_entries(left)
    assert labelmap[1] == {
        "key": 120 + 256 * 18 + 65536 * 135,
        "name": "A_1_LH",
        "color": (np.array([120, 18, 135]) / 255).tolist(),
    }
    parcellation.write_json(tmp_path / "parcels.json", entries)
    assert json.loads((tmp_path / "parcels.json").read_text()) == entries


def test_unlabelled_vertex_raises(tmp_path):
    write_atlas(tmp_path / "lh.annot", np.array([0, -1, 2]))
    with pytest.raises(ValueError, match="no label"):
        parcellation.read_atlas(tmp_path / "lh.annot", "lh")


def test_pinned_atlas_hashes_are_sha256():
    for hemispheres in parcellation.ATLASES.values():
        for url, digest in hemispheres.values():
            assert url.startswith("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/d1454a6")
            assert len(digest) == 64


def test_subject_labels_from_annotation_of_the_atlas(tmp_path):
    write_atlas(tmp_path / "atlas.annot", np.array([0, 1, 2]))
    atlas = parcellation.read_atlas(tmp_path / "atlas.annot", "lh")
    write_atlas(tmp_path / "subject.annot", np.array([2, 2, 1, 0, 1]))
    np.testing.assert_array_equal(
        parcellation.subject_labels(tmp_path / "subject.annot", atlas, "lh"), [2, 2, 1, 0, 1]
    )
    other = parcellation.Atlas(
        atlas.labels, atlas.names[::-1], atlas.colors, atlas.keys, atlas.transparency
    )
    with pytest.raises(ValueError, match="not those of the atlas"):
        parcellation.subject_labels(tmp_path / "subject.annot", other, "lh")


FREESURFER_TABLE = """#$Id: FreeSurferColorLUT.txt
#No. Label Name:                            R   G   B   A

0   Unknown                                 0   0   0   0
2   Left-Cerebral-White-Matter              245 245 245 0
17  Left-Hippocampus                        220 216 20  0
"""


def test_color_table_parser_and_writer(tmp_path):
    """Oracle: the lines of FreeSurfer's colour table, written by hand."""
    (tmp_path / "lut.txt").write_text(FREESURFER_TABLE)
    table = parcellation.read_color_table(tmp_path / "lut.txt")
    assert table == {
        0: ("Unknown", (0, 0, 0, 0)),
        2: ("Left-Cerebral-White-Matter", (245, 245, 245, 0)),
        17: ("Left-Hippocampus", (220, 216, 20, 0)),
    }
    parcellation.write_color_table(tmp_path / "copy.txt", table)
    assert parcellation.read_color_table(tmp_path / "copy.txt") == table
    assert (tmp_path / "copy.txt").read_text().splitlines()[1].split() == [
        "2",
        "Left-Cerebral-White-Matter",
        "245",
        "245",
        "245",
        "0",
    ]


def test_volume_color_table_codes(tmp_path):
    """Left parcel k is 1000 + k, right parcel k 2000 + k; other codes from FreeSurfer."""
    write_atlas(tmp_path / "lh.annot", np.array([0, 1, 2]))
    left = parcellation.read_atlas(tmp_path / "lh.annot", "lh")
    right = parcellation.Atlas(
        left.labels,
        [n.replace("_LH", "_RH") for n in left.names],
        left.colors,
        left.keys,
        left.transparency,
    )
    (tmp_path / "lut.txt").write_text(FREESURFER_TABLE)
    freesurfer = parcellation.read_color_table(tmp_path / "lut.txt")
    codes = np.array([[0, 2, 1000], [1002, 2001, 17]])
    table = parcellation.volume_color_table(codes, {"lh": left, "rh": right}, freesurfer)
    assert table == {
        0: ("Unknown", (0, 0, 0, 0)),
        2: ("Left-Cerebral-White-Matter", (245, 245, 245, 0)),
        17: ("Left-Hippocampus", (220, 216, 20, 0)),
        1000: ("Background+FreeSurfer_Defined_Medial_Wall_LH", (1, 1, 1, 0)),
        1002: ("B_2_LH", (70, 130, 180, 0)),
        2001: ("A_1_RH", (120, 18, 135, 0)),
    }
    with pytest.raises(ValueError, match="neither a parcel"):
        parcellation.volume_color_table(np.array([5]), {"lh": left, "rh": right}, freesurfer)
