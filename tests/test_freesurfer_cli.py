"""Steps of the command line on small synthetic inputs (no FreeSurfer needed)."""

import json

import jsonschema
import nibabel as nib
import numpy as np
import pytest

from mrisegmentation import parcellation
from mrisegmentation.freesurfer import __main__ as cli
from mrisegmentation.freesurfer import volumes

COLOR_TABLE = """\
0   Unknown                     0   0   0   0
2   Left-Cerebral-White-Matter  245 245 245 0
4   Left-Lateral-Ventricle      120 18  134 0
"""


def write_annot(path, hemisphere):
    ctab = np.array([[1, 1, 1, 0], [120, 18, 135, 0], [70, 130, 180, 0]])
    keys = ctab[:, 0] + 256 * ctab[:, 1] + 65536 * ctab[:, 2]
    tag = hemisphere.upper()
    names = [
        b"Background+FreeSurfer_Defined_Medial_Wall",
        *(f"17Networks_{tag}_A_{k}".encode() for k in (1, 2)),
    ]
    nib.freesurfer.write_annot(path, np.array([0, 1, 2]), np.c_[ctab, keys], names, fill_ctab=False)


@pytest.fixture
def test_atlas(tmp_path, monkeypatch):
    """An atlas ``Test`` of three labels per hemisphere, pinned by the SHA256 of its files."""
    source = tmp_path / "source"
    source.mkdir()
    entry = {}
    for hemisphere in cli.HEMISPHERES:
        path = source / f"{hemisphere}.test.annot"
        write_annot(path, hemisphere)
        entry[hemisphere] = (f"https://example.invalid/{path.name}", parcellation.sha256(path))
    monkeypatch.setitem(parcellation.ATLASES, "Test", entry)
    return source


def test_atlas_step_copies_from_the_source_folder_and_checks_sha256(tmp_path, test_atlas):
    out = tmp_path / "atlas"
    cli.main(["atlas", "--atlas", "Test", "--out-dir", str(out), "--source-dir", str(test_atlas)])
    for hemisphere in cli.HEMISPHERES:
        copy = out / f"{hemisphere}.test.annot"
        assert copy.read_bytes() == (test_atlas / copy.name).read_bytes()
    (test_atlas / "lh.test.annot").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        cli.main(
            ["atlas", "--atlas", "Test", "--out-dir", str(out), "--source-dir", str(test_atlas)]
        )


def phantom(shape=(30, 30, 30)):
    """Labelled volume and SAMSEG segmentation of nested balls (analytic tissues)."""
    radius = np.linalg.norm(np.indices(shape).transpose(1, 2, 3, 0) - 14.5, axis=-1)
    labels = np.zeros(shape, np.int32)
    labels[radius < 9] = volumes.EXTRACEREBRAL_CSF
    labels[radius < 8] = 2001
    labels[(radius < 8) & (np.indices(shape)[0] < 15)] = 1002
    labels[radius < 5] = 2
    labels[radius < 2] = 4
    samseg = np.zeros(shape, np.int32)
    samseg[radius < 14] = 258
    samseg[radius < 12] = 165
    samseg[radius < 10] = 24
    samseg[radius < 8.5] = 3
    return radius, labels, samseg


def test_masks_step_writes_masks_and_the_labelled_volume_inside_them(tmp_path, test_atlas):
    affine = np.array([[1.0, 0, 0, -15], [0, 1, 0, -14], [0, 0, 1, -13], [0, 0, 0, 1]])
    radius, labels, samseg = phantom()
    for name, data in (("t1", np.zeros(labels.shape, np.float32)), ("labels", labels)):
        nib.save(nib.Nifti1Image(data, affine), tmp_path / f"{name}.nii")
    nib.save(nib.MGHImage(samseg, affine), tmp_path / "seg.mgz")
    (tmp_path / "lut.txt").write_text(COLOR_TABLE)
    out = tmp_path / "out"
    argv = ["masks", "--image", str(tmp_path / "t1.nii"), "--labels", str(tmp_path / "labels.nii")]
    argv += ["--samseg", str(tmp_path / "seg.mgz"), "--samseg-atlas", "default"]
    argv += ["--annot-dir", str(test_atlas), "--atlas", "Test"]
    argv += ["--color-table", str(tmp_path / "lut.txt"), "--out-dir", str(out)]
    cli.main(argv)
    masks = {t: np.asarray(nib.load(out / f"mask_{t}.nii").dataobj) for t in volumes.TISSUES}
    assert all(np.allclose(nib.load(out / f"mask_{t}.nii").affine, affine) for t in masks)
    assert np.sum(list(masks.values()), axis=0).max() == 1
    np.testing.assert_array_equal(masks["gray"] > 0, (radius >= 5) & (radius < 8))
    np.testing.assert_array_equal(masks["white"] > 0, (radius >= 2) & (radius < 5))
    assert np.all(masks["csf"][radius < 2])
    assert np.all(masks["csf"][(radius >= 8) & (radius < 10)])
    assert np.all(masks["bone"][(radius >= 10) & (radius < 12)])
    labelled = np.asarray(nib.load(out / "parcellation_Test.nii").dataobj)
    inside = (masks["gray"] > 0) | (masks["white"] > 0)
    np.testing.assert_array_equal(labelled, np.where(inside, labels, 0))
    table = parcellation.read_color_table(out / "parcellation_Test_lut.txt")
    assert sorted(table) == [0, 2, 1002, 2001]
    assert table[2001][0] == "A_1_RH"

    nib.save(nib.Nifti1Image(labels, affine @ np.diag([1, 1, 1.01, 1])), tmp_path / "labels.nii")
    with pytest.raises(ValueError, match="not on the grid"):
        cli.main(argv)


def test_freesurfer_version_of_the_build_stamp():
    stamp = "freesurfer-linux-rocky8_x86_64-8.2.0-20260314-d932c45"
    assert cli.freesurfer_version(stamp) == "8.2.0-20260314-d932c45"
    with pytest.raises(ValueError, match="no version"):
        cli.freesurfer_version("freesurfer-dev")


# Schema of segmentation.json.
SEGMENTATION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "format_version": {"const": 1},
        "pipeline": {"const": "MRIsegmentation-FreeSurfer"},
        "version": {"type": "string", "pattern": "^[0-9]+\\.[0-9]+\\.[0-9]+"},
        "tools": {
            "type": "object",
            "properties": {
                "freesurfer": {"type": "string", "pattern": "^[0-9]+\\.[0-9]+\\.[0-9]+"},
                "samseg_atlas": {"type": "string", "minLength": 1},
            },
            "required": ["freesurfer", "samseg_atlas"],
            "additionalProperties": False,
        },
        "resample_mm": {"type": ["number", "null"], "exclusiveMinimum": 0},
        "mni_registration": {"const": "talairach"},
        "template_space": {"const": "MNI152"},
    },
    "required": [
        "format_version",
        "pipeline",
        "version",
        "tools",
        "resample_mm",
        "mni_registration",
        "template_space",
    ],
    "additionalProperties": False,
}


@pytest.mark.parametrize("resample_mm", [None, 1.0])
@pytest.mark.parametrize(
    "samseg_atlas, folder",
    [
        ("charm-combined", "samseg+cc+pons+verm+charm+wmcrowns"),
        ("default", "20Subjects_smoothing2_down2_smoothingForAffine2"),
    ],
)
def test_segmentation_json(tmp_path, resample_mm, samseg_atlas, folder):
    from mrisegmentation import __version__

    (tmp_path / "sub01" / "scripts").mkdir(parents=True)
    stamp = "freesurfer-linux-rocky8_x86_64-8.2.0-20260314-d932c45\n"
    (tmp_path / "sub01" / "scripts" / "build-stamp.txt").write_text(stamp)
    out = tmp_path / "segmentation.json"
    argv = ["segmentation-json", "--subject-dir", str(tmp_path / "sub01"), "--out", str(out)]
    argv += ["--samseg-atlas", samseg_atlas]
    if resample_mm is not None:
        argv += ["--resample-mm", str(resample_mm)]
    cli.main(argv)
    content = json.loads(out.read_text())
    jsonschema.validate(content, SEGMENTATION_SCHEMA)
    assert content == {
        "format_version": 1,
        "pipeline": "MRIsegmentation-FreeSurfer",
        "version": __version__,
        "tools": {"freesurfer": "8.2.0-20260314-d932c45", "samseg_atlas": folder},
        "resample_mm": resample_mm,
        "mni_registration": "talairach",
        "template_space": "MNI152",
    }
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**content, "format_version": 2}, SEGMENTATION_SCHEMA)


def test_transfer_step_moves_labels_onto_the_input_grid(tmp_path, test_atlas):
    """Integer voxel offset: the step's output equals plain indexing of the source."""
    codes = [0, 2, 4, 24, 1001, 2002]
    labels = np.random.default_rng(2).choice(codes, size=(12, 12, 12)).astype(np.int32)
    nib.save(nib.MGHImage(labels, np.eye(4)), tmp_path / "labels.mgz")
    affine = np.eye(4)
    affine[:3, 3] = [2, 3, 1]
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), affine), tmp_path / "t1.nii")
    out = tmp_path / "moved.nii"
    argv = [
        "transfer",
        "--labels",
        str(tmp_path / "labels.mgz"),
        "--image",
        str(tmp_path / "t1.nii"),
    ]
    cli.main([*argv, "--annot-dir", str(test_atlas), "--atlas", "Test", "--out", str(out)])
    moved = nib.load(out)
    assert np.allclose(moved.affine, affine)
    np.testing.assert_array_equal(np.asarray(moved.dataobj), labels[2:10, 3:11, 1:9])


def test_medial_wall_step_keeps_the_header_of_the_labels(tmp_path):
    affine = np.array([[-1.0, 0, 0, 4], [0, 0, 1, -4], [0, -1, 0, 4], [0, 0, 0, 1]])
    cortex_input = np.full((6, 6, 6), 3, np.int32)
    cortex_input[3:] = 42
    labels = np.zeros((6, 6, 6), np.int32)
    labels[:, :3] = 1005
    nib.save(nib.MGHImage(cortex_input, affine), tmp_path / "aseg.mgz")
    nib.save(nib.MGHImage(labels, affine), tmp_path / "labels.mgz")
    out = tmp_path / "out.mgz"
    argv = ["medial-wall", "--cortex-input", str(tmp_path / "aseg.mgz")]
    cli.main([*argv, "--labels", str(tmp_path / "labels.mgz"), "--out", str(out)])
    image = nib.load(out)
    assert np.allclose(image.affine, affine)
    expected = np.where(labels != 0, labels, np.where(cortex_input == 3, 1000, 2000))
    np.testing.assert_array_equal(np.asarray(image.dataobj), expected)
    nib.save(nib.MGHImage(labels, affine @ np.diag([1, 1, 1.01, 1])), tmp_path / "labels.mgz")
    with pytest.raises(ValueError, match="not on the grid"):
        cli.main([*argv, "--labels", str(tmp_path / "labels.mgz"), "--out", str(out)])


def test_ribbon_cortex_step_keeps_the_aseg_header(tmp_path):
    affine = np.array([[-1.0, 0, 0, 4], [0, 0, 1, -4], [0, -1, 0, 4], [0, 0, 0, 1]])
    aseg = np.full((8, 8, 8), 24, np.int32)
    aseg[:4] = 17
    ribbon = np.zeros((8, 8, 8), np.uint8)
    ribbon[2:6, 2:6, 2:6] = 42
    nib.save(nib.MGHImage(aseg, affine), tmp_path / "aseg.mgz")
    nib.save(nib.MGHImage(ribbon, affine), tmp_path / "ribbon.mgz")
    out = tmp_path / "out.mgz"
    argv = ["ribbon-cortex", "--aseg", str(tmp_path / "aseg.mgz")]
    cli.main([*argv, "--ribbon", str(tmp_path / "ribbon.mgz"), "--out", str(out)])
    image = nib.load(out)
    assert np.allclose(image.affine, affine)
    expected = np.where((aseg == 24) & (ribbon == 42), 42, aseg)
    np.testing.assert_array_equal(np.asarray(image.dataobj), expected)
    assert image.get_data_dtype().newbyteorder("=") == np.int32
