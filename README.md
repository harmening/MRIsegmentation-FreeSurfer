# MRIsegmentation-FreeSurfer

Head models for [cedalion](https://github.com/ibs-lab/cedalion) from FreeSurfer.
The Python package is `mrisegmentation`; the FreeSurfer path lives in
`mrisegmentation.freesurfer`. It reads the output files of FreeSurfer
(`recon-all`, SAMSEG) and writes the files from which cedalion's head model
workflow builds a head model folder. The package does not import cedalion.

## Status

Development version 0.1.0.dev0. The steps below write the segmentation files of
cedalion's head model workflow; the extracerebral tissues come from SAMSEG.

## Steps

`mrisegmentation-freesurfer <step>` (or `python -m mrisegmentation.freesurfer`)
reads files and writes files. No step calls a FreeSurfer program.

| Step | Reads | Writes |
|---|---|---|
| `grid` | native T1 | the T1 on the output grid (native directions and field of view, 1 mm voxels), boxes erased: the input of SAMSEG |
| `masks` | `aseg.mgz`, `ribbon.mgz`, SAMSEG's `seg.mgz` | `mask_{air,skin,bone,csf,gray,white}.nii` |
| `surfaces` | masks, `?h.{white,pial,sphere,inflated}` | `mask_scalp.obj`, `mask_brain.obj`, `cortex_{pial,mid,white}.obj`, `cortex_inflated.obj`, `cortex_subset.json` |
| `atlas` | | Schaefer 2018 annotations from a pinned commit, SHA256 checked |
| `parcels` | `?h.sphere.reg` of subject and fsaverage, the atlas | `parcels.json`, `fsaverage6.{L,R}.<atlas>.labelmap.json` |
| `deformations` | `talairach.xfm`, masks | `y_<sample>.nii`, `iy_<sample>.nii` (SPM format) |

Inside the brain (every `aseg.mgz` label but the CSF outside the brain, 24),
`ribbon.mgz` and `aseg.mgz` decide; outside it, SAMSEG decides CSF, bone, skin and
air. The brain labels move from FreeSurfer's conformed grid to the output grid by
the largest interpolated share of each label. OBJ vertices are 1-based voxel
indices of the mask grid. The FreeSurfer programs run in the official image:

```bash
recon-all -s sub01 -i T1.nii -all
mrisegmentation-freesurfer grid --t1 T1.nii --out t1_grid.nii
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 run_samseg -i t1_grid.nii -o samseg --threads 1
```

SAMSEG gives the same segmentation on every run only with one thread for its own
code (`--threads 1`) and for the linear algebra library (the two variables). The
`samseg` rule of the development workflow sets these and the other OpenMP and BLAS
thread variables to its thread count (`samseg_threads`, default 1).

SAMSEG runs with FreeSurfer's `samseg+cc+pons+verm+charm+wmcrowns` atlas
(`samseg_atlas: charm-combined`, the default; `run_samseg --atlas`), which splits
skull and soft tissue into the structures of SimNIBS charm's atlas and labels the
paranasal sinuses. `samseg_atlas: default` runs SAMSEG with its own default atlas.
`masks --samseg-atlas` must name the atlas that made `seg.mgz`; each atlas has its
own table from SAMSEG label to tissue in `mrisegmentation.freesurfer.volumes`. The
charm-combined atlas labels arteries (902) and veins (914) separately; both are
mapped to CSF.

If the field of view of the scan ends above the chin (the lower face cut off),
SAMSEG labels only part of the head in the lowest slices of the image, with either
atlas. The head mask and the scalp surface then taper towards the bottom of the
image, and the lower face is missing.

## Development workflow

`workflow/Snakefile` runs all steps for the samples of a config (see
`config/config.yaml`):

```bash
snakemake -n -p --configfile my_config.yaml
snakemake --cores 4 --configfile my_config.yaml
```

## Docker

```bash
docker build -t mrisegmentation-freesurfer .
docker run --rm -it mrisegmentation-freesurfer
```

The image holds the Python package only. FreeSurfer steps run in the official
image `freesurfer/freesurfer:8.2.0`, with your own licence mounted:

```bash
docker run --rm -v /path/to/license.txt:/license.txt:ro -e FS_LICENSE=/license.txt \
    -v /path/to/subjects:/subjects -e SUBJECTS_DIR=/subjects \
    freesurfer/freesurfer:8.2.0 recon-all -s sub01 -i /subjects/T1.nii -all
```

## Tests

```bash
pytest
ruff check . && ruff format --check .
```

The tests need no FreeSurfer licence.

## Licence

GPL-3.0-or-later, see `LICENSE`. FreeSurfer has its own licence and is not part
of this repository or its image.
