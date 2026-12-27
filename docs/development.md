# Development

## Layout

| Path | |
|---|---|
| `workflow/Snakefile`, `workflow/rules/` | the workflow: `common.smk` (settings, paths, start checks, container runner), `freesurfer.smk` (the rules) |
| `workflow/schemas/config.schema.yaml` | schema of the merged config |
| `config/config.yaml` | defaults of every setting |
| `src/mrisegmentation/` | the Python package; `freesurfer/` holds the steps (`__main__.py`), volumes, surfaces and the MNI152 fields |
| `tests/` | unit tests on synthetic volumes and surfaces, and the workflow tests |
| `.test/` | config and tiny inputs for dry runs |
| `Dockerfile` | the package image |

## Workflow

```bash
snakemake -n -p --configfile my_config.yaml      # dry run, with the shell commands
snakemake --cores 4 --configfile my_config.yaml
```

Target `all` (the default) makes the `segmentation/` folder of every sample. Keys
your config leaves out take the values of `config/config.yaml`; the merged config
is validated against `workflow/schemas/config.schema.yaml`.

Settings (defaults in `config/config.yaml`):

| Key | |
|---|---|
| `samples` | sample name to `{t2: true\|false, options: {}}` |
| `results_dir` | input and output folders, `<results_dir>/<sample>/` |
| `num_scalp_vertices`, `cortex_vertices`, `brain_surface`, `atlas` | surfaces and parcels |
| `container` | `engine: docker \| apptainer \| none`, `images` and `apptainer_images` (`freesurfer`, `package`), `user`, `extra_args` |
| `resources` | `threads`, `mem_mb` of each job; recon-all asks for 24000 MB |
| `subjects_dir` | FreeSurfer subject directories |
| `samseg_atlas`, `samseg_threads` | SAMSEG |
| `resample_mm` | `null`, or the isotropic voxel size (mm) the T1 is resampled to before SAMSEG |
| `freesurfer_license` | licence file, mounted into the FreeSurfer image (needed with docker and apptainer) |

The workflow stops at the start if the licence path is no file (docker and
apptainer), if `results_dir`, `subjects_dir` or the licence path contain whitespace,
or if `subjects_dir` is a file. A setting the schema does not know, such as
`mni_registration` of 0.2.0, stops it too.

Each image rule builds its own `docker run` or `apptainer exec` line, mounts
`results_dir` and `subjects_dir` at the same path and runs as the calling user
(`user: host`). FreeSurfer programs run in the official image
`freesurfer/freesurfer:8.2.0`, the Python steps in the package image
`ghcr.io/harmening/mrisegmentation-freesurfer:v0.3.0`. With `engine: none` both run
in the local environment (FreeSurfer on the `PATH`, `FS_LICENSE` set); the package
comes from `src/` of the checkout through `PYTHONPATH`, so its dependencies
(`pip install .`) must be installed. Docker starts each command in `results_dir`,
because recon-all needs a starting folder that its user can enter.

## Steps

`mrisegmentation-freesurfer <step>` (or `python -m mrisegmentation.freesurfer`)
reads files and writes files. No step calls a FreeSurfer program.

| Step | Reads | Writes |
|---|---|---|
| `ribbon-cortex` | `aseg.mgz`, `ribbon.mgz` | `aseg_ribbon_cortex.mgz` |
| `medial-wall` | the input and the output of `mri_surf2volseg` | the labelled volume with the medial-wall codes |
| `transfer` | that volume, the T1 (`<sample>.nii`, or `t1_resampled.nii` with `resample_mm`), the atlas | the labelled volume on the grid of the T1 |
| `masks` | the T1, the labelled volume on its grid, SAMSEG's `seg.mgz`, the atlas, `FreeSurferColorLUT.txt` | `mask_<tissue>.nii`, `parcellation_<atlas>.nii`, `parcellation_<atlas>_lut.txt` |
| `surfaces` | masks, `?h.{white,pial,sphere,inflated}` | `mask_scalp.obj`, `mask_brain.obj`, `cortex_{pial,mid,white}.obj`, `cortex_inflated.obj`, `cortex_subset.json` |
| `atlas` | | Schaefer 2018 annotations, copied from `$MRISEGMENTATION_ATLAS_DIR` (set in the image) or downloaded from a pinned commit, SHA256 checked |
| `parcels` | the subject annotation of `mri_surf2surf`, the atlas, `cortex_subset.json` | `parcels.json` |
| `deformations` | `talairach.xfm`, masks | `y_<sample>.nii`, `iy_<sample>.nii` |
| `segmentation-json` | `scripts/build-stamp.txt`, SAMSEG atlas, `resample_mm` | `segmentation.json` |

## Docker

```bash
docker build -t ghcr.io/harmening/mrisegmentation-freesurfer:v0.3.0 .
```

The image holds the Python package and the Schaefer annotations (fetched at build
time from the pinned commit, SHA256 checked). FreeSurfer is not in it.

After a release, the image is pushed with the same tag:

```bash
docker push ghcr.io/harmening/mrisegmentation-freesurfer:v0.3.0
```

## Tests and CI

```bash
pip install ".[test,workflow]" ruff
pytest
ruff check . && ruff format --check .
snakemake -n --configfile .test/config/config.yaml
```

The tests need no FreeSurfer installation and no licence. The unit tests run the
steps on synthetic volumes and surfaces. `tests/test_workflow.py` runs the real rules
with `engine: none`, with stub `recon-all` and `mri_surf2surf` programs on the `PATH`
and a stub `$FREESURFER_HOME`: the start checks, the input record of `recon_all`, the `fsaverage` link of
`surf2surf`, and in dry runs which T1 each rule reads with and without `resample_mm`. The dry run of `.test/config/config.yaml`
resolves the whole workflow on two 4 x 4 x 4 images (`.test/license.txt` is an empty
placeholder that only passes the licence check).

GitHub Actions (`.github/workflows/ci.yml`) runs these commands on every push
and pull request, on Ubuntu with Python 3.12.
