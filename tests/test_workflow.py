"""The workflow's start checks, recon_all's input record, surf2surf's fsaverage link
and the T1 each rule reads.

Snakemake runs the real rules with engine none; recon-all and mri_surf2surf are
stub programs on the PATH and $FREESURFER_HOME is a stub folder, so no FreeSurfer
installation or licence is needed. Oracle of the input record: hashlib's SHA256
of the input files.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

pytest.importorskip("snakemake")

REPOSITORY = Path(__file__).resolve().parents[1]
SNAKEFILE = REPOSITORY / "workflow" / "Snakefile"
RECORD = "scripts/headmodel_input_sha256.txt"
BUILD_STAMP = "freesurfer-linux-rocky8_x86_64-8.2.0-20260314-d932c45"

RECON_ALL_STUB = """#!/bin/bash
# Stub of recon-all: creates the subject directory, logs its arguments.
echo "recon-all $*" >> "$STUB_CALLS"
while [ $# -gt 0 ]; do
  case $1 in -sd) sd=$2; shift ;; -s) s=$2; shift ;; esac
  shift
done
mkdir -p "$sd/$s/scripts" "$sd/$s/mri"
if [ -n "$STUB_RECON_ALL_FAILS" ]; then
  # the end of recon-all's output on an error: bytes of the input, blank lines
  printf 'header \\000\\001 of the input\\n'
  printf '\nrecon-all -s %s exited with ERRORS\n\nFor more details, see the log file\n\n' "$s"
  exit 1
fi
touch "$sd/$s/scripts/recon-all.done"
"""
SURF2SURF_STUB = """#!/bin/bash
# Stub of mri_surf2surf: writes the file of --tval.
echo "mri_surf2surf $*" >> "$STUB_CALLS"
while [ $# -gt 0 ]; do
  case $1 in --tval) out=$2; shift ;; esac
  shift
done
echo stub > "$out"
"""
FAILING_STUB = "#!/bin/bash\nexit 1\n"


def write_executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def run_folder(tmp_path):
    """A folder with stub programs, a stub $FREESURFER_HOME and the atlas files."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_executable(bin_dir / "recon-all", RECON_ALL_STUB)
    write_executable(bin_dir / "mri_surf2surf", SURF2SURF_STUB)
    home = tmp_path / "freesurfer_home"
    for hemisphere in ("lh", "rh"):
        sphere = home / "subjects" / "fsaverage" / "surf" / f"{hemisphere}.sphere.reg"
        sphere.parent.mkdir(parents=True, exist_ok=True)
        sphere.write_text("stub\n")
    (home / "build-stamp.txt").write_text(BUILD_STAMP + "\n")
    atlas_dir = tmp_path / "results" / "freesurfer" / "atlas"
    atlas_dir.mkdir(parents=True)
    for hemisphere in ("lh", "rh"):
        (atlas_dir / f"{hemisphere}.Schaefer2018_600Parcels_17Networks_order.annot").write_text(
            "stub\n"
        )
    return tmp_path


def write_scan(path: Path, value: float) -> None:
    """A 2 x 2 x 2 NIfTI image of one value with 1 mm voxels."""
    image = nib.Nifti1Image(np.full((2, 2, 2), value, np.float32), np.eye(4))
    nib.save(image, path)


def write_inputs(folder: Path, sample: str, t2: bool = False) -> dict:
    sample_dir = folder / "results" / sample
    sample_dir.mkdir(parents=True, exist_ok=True)
    write_scan(sample_dir / f"{sample}.nii", 1.0)
    if t2:
        write_scan(sample_dir / f"T2_{sample}.nii", 2.0)
    return {"t2": t2}


def write_config(folder: Path, samples: dict, **settings) -> Path:
    config = {
        "samples": samples,
        "results_dir": "results",
        "subjects_dir": "subjects",
        "container": {
            "engine": "none",
            "images": {"freesurfer": "fs", "package": "package"},
            "apptainer_images": {"freesurfer": "fs", "package": "package"},
            "user": "host",
            "extra_args": "",
        },
        **settings,
    }
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def snakemake(folder: Path, *arguments: str, path_dirs=()) -> subprocess.CompletedProcess:
    """Snakemake in ``folder`` with the stubs; stdout holds its output and error messages."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([*map(str, path_dirs), str(folder / "bin"), env["PATH"]])
    env["FREESURFER_HOME"] = str(folder / "freesurfer_home")
    env["STUB_CALLS"] = str(folder / "calls.txt")
    command = [sys.executable, "-m", "snakemake", "-s", str(SNAKEFILE), "--cores", "1"]
    return subprocess.run(
        [*command, *arguments, "--configfile", str(folder / "config.yaml")],
        cwd=folder,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calls(folder: Path) -> list[str]:
    path = folder / "calls.txt"
    return path.read_text().splitlines() if path.exists() else []


def recon_all_done(folder: Path, sample: str) -> str:
    return str(folder / "results" / sample / "freesurfer" / "recon_all.done")


def recon_all_log(folder: Path, sample: str) -> str:
    return (folder / "results" / sample / "freesurfer" / "logs" / "recon_all.log").read_text()


# ---------------------------------------------------------------------------
# Start checks (dry runs)
# ---------------------------------------------------------------------------
def test_dry_run_of_the_test_config():
    result = subprocess.run(
        [sys.executable, "-m", "snakemake", "-n", "--configfile", ".test/config/config.yaml"],
        cwd=REPOSITORY,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert result.returncode == 0, result.stdout


def test_licence_path_that_is_no_file_stops_the_workflow(run_folder):
    write_inputs(run_folder, "sub")
    config = write_config(run_folder, {"sub": {}}, freesurfer_license="missing/license.txt")
    data = yaml.safe_load(config.read_text())
    data["container"]["engine"] = "docker"
    config.write_text(yaml.safe_dump(data))
    result = snakemake(run_folder, "-n")
    assert result.returncode != 0
    assert "freesurfer_license: no such file" in result.stdout


def test_engine_none_needs_no_licence_file(run_folder):
    write_inputs(run_folder, "sub")
    write_config(run_folder, {"sub": {}}, freesurfer_license="missing/license.txt")
    result = snakemake(run_folder, "-n")
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("key", ["results_dir", "subjects_dir", "freesurfer_license"])
def test_path_with_whitespace_stops_the_workflow(run_folder, key):
    write_inputs(run_folder, "sub")
    write_config(run_folder, {"sub": {}}, **{key: "with space/path"})
    result = snakemake(run_folder, "-n")
    assert result.returncode != 0
    assert f"{key}: FreeSurfer's programs need a path without whitespace" in result.stdout


def test_subjects_dir_that_is_a_file_stops_the_workflow(run_folder):
    write_inputs(run_folder, "sub")
    (run_folder / "subjects").write_text("not a folder\n")
    write_config(run_folder, {"sub": {}})
    result = snakemake(run_folder, "-n")
    assert result.returncode != 0
    assert "subjects_dir: a folder is needed, this is a file" in result.stdout


# ---------------------------------------------------------------------------
# recon_all: the SHA256 record of the input images
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("t2", [False, True])
def test_new_subject_directory_records_the_sha256_of_its_input(run_folder, t2):
    samples = {"sub": write_inputs(run_folder, "sub", t2=t2)}
    write_config(run_folder, samples)
    result = snakemake(run_folder, recon_all_done(run_folder, "sub"))
    assert result.returncode == 0, result.stdout
    t1 = run_folder / "results" / "sub" / "sub.nii"
    expected = f"t1 {sha256(t1)}"
    if t2:
        expected += f" t2 {sha256(run_folder / 'results' / 'sub' / 'T2_sub.nii')}"
    assert (run_folder / "subjects" / "sub" / RECORD).read_text() == expected + "\n"
    [call] = calls(run_folder)
    assert f"-i {t1}" in call
    assert ("-T2pial" in call) == t2


def test_subject_directory_made_from_another_t1_stops_the_job(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    assert snakemake(run_folder, recon_all_done(run_folder, "sub")).returncode == 0
    write_scan(run_folder / "results" / "sub" / "sub.nii", 3.0)
    result = snakemake(run_folder, recon_all_done(run_folder, "sub"), "--forcerun", "recon_all")
    assert result.returncode != 0
    assert "was made from other input images" in result.stdout
    assert len(calls(run_folder)) == 1


def test_finished_subject_directory_without_record_is_used_unchecked(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    scripts = run_folder / "subjects" / "sub" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "recon-all.done").write_text("finished elsewhere\n")
    result = snakemake(run_folder, recon_all_done(run_folder, "sub"))
    assert result.returncode == 0, result.stdout
    log = recon_all_log(run_folder, "sub")
    assert f"has no {RECORD}: its input images are not checked" in log
    assert "is used as it is" in log
    assert calls(run_folder) == []
    assert not (run_folder / "subjects" / "sub" / RECORD).exists()


def test_failed_recon_all_keeps_the_record_and_shows_the_log_tail(run_folder, monkeypatch):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    monkeypatch.setenv("STUB_RECON_ALL_FAILS", "1")
    result = snakemake(run_folder, recon_all_done(run_folder, "sub"))
    assert result.returncode != 0
    assert "recon-all -s sub exited with ERRORS" in result.stdout
    t1 = run_folder / "results" / "sub" / "sub.nii"
    assert (run_folder / "subjects" / "sub" / RECORD).read_text() == f"t1 {sha256(t1)}\n"


def test_no_sha256_tool_stops_the_job(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    no_digest = run_folder / "no_digest"
    no_digest.mkdir()
    for program in ("sha256sum", "shasum"):
        write_executable(no_digest / program, FAILING_STUB)
    result = snakemake(run_folder, recon_all_done(run_folder, "sub"), path_dirs=[no_digest])
    assert result.returncode != 0
    assert "no SHA256 of the input images" in result.stdout
    assert calls(run_folder) == []


# ---------------------------------------------------------------------------
# surf2surf: fsaverage in the subjects folder
# ---------------------------------------------------------------------------
def subject_annotations(folder: Path, sample: str) -> list[str]:
    work_dir = folder / "results" / sample / "freesurfer"
    return [str(work_dir / f"{h}.Schaefer17_600.annot") for h in ("lh", "rh")]


def test_missing_fsaverage_is_linked_from_freesurfer_home(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    result = snakemake(run_folder, *subject_annotations(run_folder, "sub"))
    assert result.returncode == 0, result.stdout
    link = run_folder / "subjects" / "fsaverage"
    assert link.is_symlink()
    assert os.readlink(link) == str(run_folder / "freesurfer_home" / "subjects" / "fsaverage")
    assert sum(call.startswith("mri_surf2surf") for call in calls(run_folder)) == 2


def test_existing_fsaverage_is_left_as_it_is(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    surf = run_folder / "subjects" / "fsaverage" / "surf"
    surf.mkdir(parents=True)
    for hemisphere in ("lh", "rh"):
        (surf / f"{hemisphere}.sphere.reg").write_text("own fsaverage\n")
    result = snakemake(run_folder, *subject_annotations(run_folder, "sub"))
    assert result.returncode == 0, result.stdout
    assert not (run_folder / "subjects" / "fsaverage").is_symlink()


def test_fsaverage_without_sphere_stops_the_job(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    (run_folder / "subjects" / "fsaverage").mkdir(parents=True)
    result = snakemake(run_folder, *subject_annotations(run_folder, "sub"))
    assert result.returncode != 0
    assert not any(call.startswith("mri_surf2surf") for call in calls(run_folder))


# ---------------------------------------------------------------------------
# MNI deformations; resample_mm
# ---------------------------------------------------------------------------
def dry_run_commands(folder: Path) -> str:
    result = snakemake(folder, "-n", "-p")
    assert result.returncode == 0, result.stdout
    return result.stdout


def test_deformations_come_from_talairach(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    out = dry_run_commands(run_folder)
    subject = run_folder / "subjects" / "sub"
    assert f"deformations --subject-dir {subject} " in out
    assert "mri_warp_convert" not in out
    assert "--mni-registration" not in out


def test_without_resample_mm_every_step_uses_the_input_t1(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")})
    out = dry_run_commands(run_folder)
    t1 = run_folder / "results" / "sub" / "sub.nii"
    assert "mri_convert" not in out
    assert "t1_resampled.nii" not in out
    assert f"run_samseg -i {t1} " in out
    assert f"--image {t1} --annot-dir" in out
    assert f"masks --image {t1} " in out
    assert "--resample-mm" not in out


def test_resample_mm_gives_samseg_and_the_outputs_the_resampled_t1(run_folder):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")}, resample_mm=1)
    out = dry_run_commands(run_folder)
    t1 = run_folder / "results" / "sub" / "sub.nii"
    resampled = run_folder / "results" / "sub" / "freesurfer" / "t1_resampled.nii"
    assert f"mri_convert --voxsize 1 1 1 -rt interpolate {t1} {resampled}" in out
    assert f"run_samseg -i {resampled} " in out
    assert f"--image {resampled} " in out
    assert f"masks --image {resampled} " in out
    assert f"-i {t1}" in out  # recon-all keeps the input T1
    assert "--resample-mm 1 " in out


@pytest.mark.parametrize("value", [0, -1, "1mm"])
def test_resample_mm_must_be_a_positive_number(run_folder, value):
    write_config(run_folder, {"sub": write_inputs(run_folder, "sub")}, resample_mm=value)
    assert snakemake(run_folder, "-n").returncode != 0
