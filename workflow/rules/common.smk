# Settings, paths and the container runner of the FreeSurfer pipeline.

import functools
import os
import re
import shlex
import subprocess
from pathlib import Path

import yaml
from snakemake.utils import validate

TISSUES = ["air", "skin", "bone", "csf", "gray", "white"]
HEMISPHERES = ["lh", "rh"]

# ---------------------------------------------------------------------------
# Config: the defaults of config/config.yaml, then the user's settings
# ---------------------------------------------------------------------------
REPOSITORY = Path(str(workflow.current_basedir)).resolve().parents[1]


def merged(defaults, overrides):
    """defaults updated with overrides, nested mappings key by key."""
    out = dict(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            value = merged(out[key], value)
        out[key] = value
    return out


with open(REPOSITORY / "config" / "config.yaml") as stream:
    _config = merged(yaml.safe_load(stream), config)
config.clear()
config.update(_config)
del _config

validate(config, "../schemas/config.schema.yaml")

SAMPLES = config["samples"] or {}
RESULTS_DIR = os.path.abspath(config["results_dir"])
SUBJECTS_DIR = os.path.abspath(config["subjects_dir"])
ATLAS = config["atlas"]
# Annotation files of each atlas on fsaverage (``<hemisphere>.<name>``)
ATLAS_FILE_NAMES = {"Schaefer17_600": "Schaefer2018_600Parcels_17Networks_order.annot"}
ATLAS_FILE_NAME = ATLAS_FILE_NAMES[ATLAS]
MNI_REGISTRATION = config["mni_registration"]
THREADS = int(config["resources"]["threads"])
MEM_MB = int(config["resources"]["mem_mb"])
RECON_ALL_MEM_MB = 24000
LICENSE = config["freesurfer_license"]
LICENSE = os.path.abspath(LICENSE) if LICENSE else None
if config["container"]["engine"] != "none" and LICENSE is None:
    raise ValueError("freesurfer_license: the FreeSurfer image needs a licence file")


def sample_regex(names):
    """Wildcard constraint matching exactly the given samples (nothing if empty)."""
    return "|".join(re.escape(name) for name in names) if names else "(?!)"


wildcard_constraints:
    sample=sample_regex(SAMPLES),
    hemisphere="|".join(HEMISPHERES),


def has_t2(sample):
    return bool(SAMPLES[sample].get("t2"))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SAMPLE_DIR = f"{RESULTS_DIR}/{{sample}}"
SEG_DIR = f"{SAMPLE_DIR}/segmentation"
WORK_DIR = f"{SAMPLE_DIR}/freesurfer"
LOG_DIR = f"{WORK_DIR}/logs"
SUBJECT = f"{SUBJECTS_DIR}/{{sample}}"
# Files shared by all samples
SHARED_DIR = f"{RESULTS_DIR}/freesurfer"
VERSION_FILE = f"{SHARED_DIR}/freesurfer_version.txt"
ATLAS_DIR = f"{SHARED_DIR}/atlas"
COLOR_TABLE = f"{SHARED_DIR}/FreeSurferColorLUT.txt"
RECON_ALL_DONE = f"{WORK_DIR}/recon_all.done"
SUBJECT_ANNOT = f"{WORK_DIR}/{{hemisphere}}.{ATLAS}.annot"
ASEG_RIBBON_CORTEX = f"{WORK_DIR}/aseg_ribbon_cortex.mgz"
SURF2VOLSEG = f"{WORK_DIR}/{ATLAS}+aseg_surf2volseg.mgz"
LABELS_CONFORMED = f"{WORK_DIR}/{ATLAS}+aseg.mgz"
LABELS = f"{WORK_DIR}/{ATLAS}+aseg.nii"
SAMSEG = f"{WORK_DIR}/samseg/seg.mgz"
CORTEX_SUBSET = f"{WORK_DIR}/cortex_subset.json"
WARPS = {
    "warp": f"{WORK_DIR}/mni152_warp_ras.nii.gz",
    "inverse_warp": f"{WORK_DIR}/mni152_inverse_warp_ras.nii.gz",
}
SYNTHMORPH_DIR = "mri/transforms/synthmorph.1.0mm.1.0mm"


def segmentation_files(sample):
    """The files of <results_dir>/<sample>/segmentation/."""
    folder = SEG_DIR.format(sample=sample)
    return [f"{folder}/mask_{tissue}.nii" for tissue in TISSUES] + [
        f"{folder}/mask_scalp.obj",
        f"{folder}/mask_brain.obj",
        *(f"{folder}/cortex_{name}.obj" for name in ("pial", "mid", "white", "inflated")),
        f"{folder}/parcels.json",
        f"{folder}/y_{sample}.nii",
        f"{folder}/iy_{sample}.nii",
        f"{folder}/parcellation_{ATLAS}.nii",
        f"{folder}/parcellation_{ATLAS}_lut.txt",
        f"{folder}/segmentation.json",
    ]


def folder_of(wildcards, output):
    return os.path.dirname(output[0])


def subject_dir(wildcards):
    return SUBJECT.format(sample=wildcards.sample)


# Folders of the SAMSEG atlases under $FREESURFER_HOME/average/samseg
SAMSEG_ATLAS_DIRS = {"charm-combined": "samseg+cc+pons+verm+charm+wmcrowns", "default": None}


def samseg_atlas_argument():
    folder = SAMSEG_ATLAS_DIRS[config["samseg_atlas"]]
    return "" if folder is None else f" --atlas $FREESURFER_HOME/average/samseg/{folder}"


def deformation_inputs(wildcards):
    if MNI_REGISTRATION == "synthmorph":
        return {name: path.format(sample=wildcards.sample) for name, path in WARPS.items()}
    return {"recon": RECON_ALL_DONE.format(sample=wildcards.sample)}


def deformation_arguments(wildcards, input):
    if MNI_REGISTRATION == "synthmorph":
        return f"--warp {input.warp} --inverse-warp {input.inverse_warp}"
    return f"--subject-dir {subject_dir(wildcards)}"


# ---------------------------------------------------------------------------
# Container runner: each image rule builds its own docker run / apptainer exec
# ---------------------------------------------------------------------------
@functools.cache
def docker_is_rootless():
    """Whether `docker` is rootless Podman or rootless Docker (container root is the caller)."""
    queries = [
        ["docker", "info", "--format", "{{.Host.Security.Rootless}}"],
        ["docker", "info", "--format", "{{json .SecurityOptions}}"],
    ]
    for command in queries:
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if out.returncode == 0:
            return out.stdout.strip() == "true" or "rootless" in out.stdout
    return False


def package_source():
    """src/ of this checkout, for runs without an image."""
    return (REPOSITORY / "src").as_posix()


def image_mounts_and_env(image):
    """Folders mounted at the same path and environment variables of an image."""
    mounts = [RESULTS_DIR, SUBJECTS_DIR]
    env = []
    if image == "freesurfer":
        env.append(("SUBJECTS_DIR", shlex.quote(SUBJECTS_DIR)))
        if LICENSE:
            mounts.append(LICENSE)
            env.append(("FS_LICENSE", shlex.quote(LICENSE)))
    return mounts, env


def mount_spec(path):
    """``path:path``, read-only for the licence file."""
    return f"{shlex.quote(path)}:{shlex.quote(path)}" + (":ro" if path == LICENSE else "")


def run(image, command):
    """Shell line that runs ``command`` (bash, Snakemake placeholders allowed) in an image.

    The log of the rule is written on the host. Docker starts the command in the
    results folder, because recon-all needs a starting folder that its user can
    enter. With engine none the command runs in the local environment, the package
    from src/ of a local checkout.
    """
    c = config["container"]
    engine = c["engine"]
    mounts, env = image_mounts_and_env(image)
    extra = c.get("extra_args") or ""
    inner = f"bash -c {shlex.quote(command)}"
    if engine == "none":
        if image == "package":
            env.append(("PYTHONPATH", shlex.quote(package_source())))
        prefix = "env " + " ".join(f"{k}={v}" for k, v in env) + " " if env else ""
        return f"{prefix}{inner} > {{log}} 2>&1"
    if engine == "docker":
        user = str(c.get("user", "host"))
        if user == "host" and docker_is_rootless():
            user_flag = ""
        elif user == "host":
            user_flag = "--user $(id -u):$(id -g)"
            env.append(("HOME", "/tmp"))
        elif user == "root":
            user_flag = ""
        else:
            user_flag = f"--user {shlex.quote(user)}"
            env.append(("HOME", "/tmp"))
        volumes = " ".join(f"-v {mount_spec(m)}" for m in mounts)
        envs = " ".join(f"-e {k}={v}" for k, v in env)
        return (
            f"mkdir -p {' '.join(shlex.quote(m) for m in mounts if m != LICENSE)} && "
            f"docker run --rm -w {shlex.quote(RESULTS_DIR)} {user_flag} {volumes} {envs} "
            f"{extra} {c['images'][image]} "
            f"{inner} > {{log}} 2>&1"
        )
    if engine == "apptainer":
        volumes = " ".join(f"--bind {mount_spec(m)}" for m in mounts)
        envs = " ".join(f"--env {k}={v}" for k, v in env)
        return (
            f"mkdir -p {' '.join(shlex.quote(m) for m in mounts if m != LICENSE)} && "
            f"apptainer exec {volumes} {envs} {extra} {c['apptainer_images'][image]} "
            f"{inner} > {{log}} 2>&1"
        )
    raise ValueError(f"container engine must be docker, apptainer or none: {engine!r}")


CLI = "python -m mrisegmentation.freesurfer"
