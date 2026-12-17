# Paths, settings and helper functions of the rules.

SAMPLES = config["samples"]
SUBJECTS_DIR = os.path.abspath(config["subjects_dir"])
RESULTS_DIR = os.path.abspath(config["results_dir"])
ATLAS_DIR = os.path.abspath(config["atlas_dir"])
SRC = os.path.normpath(os.path.join(workflow.basedir, "..", "src"))
TISSUES = ["air", "skin", "bone", "csf", "gray", "white"]
LABELMAPS = [f"fsaverage6.{side}.{config['atlas']}.labelmap.json" for side in ("L", "R")]


def contract(sample):
    """Files of a sample that the head model step reads."""
    folder = os.path.join(RESULTS_DIR, sample)
    names = [f"mask_{tissue}.nii" for tissue in TISSUES] + [
        "mask_scalp.obj",
        "mask_brain.obj",
        "cortex_inflated.obj",
        "parcels.json",
        *LABELMAPS,
        f"y_{sample}.nii",
        f"iy_{sample}.nii",
    ]
    return [os.path.join(folder, name) for name in names]


FREESURFER_IMAGE = "docker://freesurfer/freesurfer:8.2.0"
PACKAGE_IMAGE = "docker://ghcr.io/harmening/mrisegmentation-freesurfer"
SUBJECT = os.path.join(SUBJECTS_DIR, "{sample}")
SAMPLE_DIR = os.path.join(RESULTS_DIR, "{sample}")
WORK_DIR = os.path.join(SAMPLE_DIR, "freesurfer")
LOG_DIR = os.path.join(RESULTS_DIR, "logs", "{sample}")
CLI = f"PYTHONPATH={SRC} python -m mrisegmentation.freesurfer"
# recon-all outputs the Python steps read
RECON_FILES = [
    "mri/orig.mgz",
    "mri/aseg.mgz",
    "mri/ribbon.mgz",
    "mri/transforms/talairach.xfm",
    *[
        f"surf/{hemisphere}.{name}"
        for hemisphere in ("lh", "rh")
        for name in ("white", "pial", "sphere", "sphere.reg", "inflated")
    ],
]


def subject_dir(wildcards, input):
    """Subject directory of the recon-all files among the inputs."""
    return os.path.dirname(os.path.dirname(input.recon[0]))


def folder_of(wildcards, output):
    return os.path.dirname(output[0])


# Folders of the SAMSEG atlases under $FREESURFER_HOME/average/samseg
SAMSEG_ATLAS_DIRS = {"charm-combined": "samseg+cc+pons+verm+charm+wmcrowns", "default": None}


def samseg_atlas_argument():
    folder = SAMSEG_ATLAS_DIRS[config["samseg_atlas"]]
    return "" if folder is None else f" --atlas $FREESURFER_HOME/average/samseg/{folder}"


def erase_arguments(wildcards):
    boxes = SAMPLES[wildcards.sample].get("erase") or []
    return " ".join(
        "--erase=" + ",".join(str(v) for axis in "xyz" for v in box[axis]) for box in boxes
    )
