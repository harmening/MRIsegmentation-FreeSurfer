# MRIsegmentation-FreeSurfer

Head models for [cedalion](https://github.com/ibs-lab/cedalion) from FreeSurfer.
The Python package is `mrisegmentation`; the FreeSurfer path lives in
`mrisegmentation.freesurfer`. It reads the output files of FreeSurfer
(`recon-all`, SAMSEG) and writes the files from which cedalion's head model
workflow builds a head model folder. The package does not import cedalion.

## Status

Development version 0.1.0.dev0. The steps below write the segmentation files of
cedalion's head model workflow; the extracerebral tissues come from SAMSEG. The
labelled volume of the atlas comes from `mri_surf2surf` and `mri_aparc2aseg`.

## Steps

`mrisegmentation-freesurfer <step>` (or `python -m mrisegmentation.freesurfer`)
reads files and writes files. No step calls a FreeSurfer program.

| Step | Reads | Writes |
|---|---|---|
| `grid` | native T1 | the T1 on the output grid (native directions and field of view, 1 mm voxels), boxes erased: the input of SAMSEG |
| `masks` | `aseg.mgz`, `ribbon.mgz`, SAMSEG's `seg.mgz` | `mask_{air,skin,bone,csf,gray,white}.nii` |
| `surfaces` | masks, `?h.{white,pial,sphere,inflated}` | `mask_scalp.obj`, `mask_brain.obj`, `cortex_{pial,mid,white}.obj`, `cortex_inflated.obj`, `cortex_subset.json` |
| `atlas` | | Schaefer 2018 annotations from a pinned commit, SHA256 checked |
| `subject-links` | subject directory, fsaverage's `?h.{sphere.reg,orig}` | a subjects directory of links to the files `mri_surf2surf` and `mri_aparc2aseg` read, with an empty `label/` of its own |
| `parcels` | the subject annotation of `mri_surf2surf`, the atlas, `cortex_subset.json` | `parcels.json`, `fsaverage6.{L,R}.<atlas>.labelmap.json` |
| `parcellation` | the labelled volume of `mri_aparc2aseg`, the gray and white masks, the atlas, `FreeSurferColorLUT.txt` | `parcellation_<atlas>.nii`, `parcellation_<atlas>_lut.txt` |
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

The parcels come from FreeSurfer as well, through a subjects directory of links
(`subject-links`), so that nothing is written into the subject directory:

```bash
mrisegmentation-freesurfer subject-links --subject-dir subjects/sub01 --name sub01 \
    --fsaverage-dir fsaverage --out-dir tmp/subjects
mri_surf2surf --sd tmp/subjects --srcsubject fsaverage --trgsubject sub01 --hemi lh \
    --sval-annot lh.Schaefer2018_600Parcels_17Networks_order.annot \
    --tval tmp/subjects/sub01/label/lh.Schaefer17_600.annot      # and rh
mri_aparc2aseg --sd tmp/subjects --s sub01 --annot Schaefer17_600 \
    --o tmp/parcellation_Schaefer17_600_conformed.mgz --threads 1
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

## Parcels and the labelled volume

`parcels.json` and the labelled volume take their cortex labels from one subject
annotation. `mri_surf2surf` maps the fsaverage atlas onto the subject: with an
annotation it maps nearest neighbour forward only, so every subject vertex takes
the label of the nearest fsaverage vertex on the two `?h.sphere.reg`.
`parcels.json` holds the labels of the vertices that the cortex reduction kept.
The package's own nearest-neighbour search (`parcellation.vertex_labels`) follows
the same rule.

`mri_aparc2aseg` writes the labelled volume on FreeSurfer's conformed grid. Its
help text says that it labels the `aseg` cortex voxels inside the ribbon. What
FreeSurfer 8.2.0 does differs from that:

- every voxel that `ribbon.mgz` calls cortex gets a cortex code, also where
  `aseg.mgz` has the CSF outside the brain (24);
- a ribbon cortex voxel with a subcortical `aseg` label (hippocampus, amygdala,
  ...) keeps that label;
- the closest white or pial vertex is searched over both hemispheres, so a few
  voxels at the midline carry a parcel of the other hemisphere.

The volume is used as `mri_aparc2aseg` writes it; its parcels of the other
hemisphere at the midline stay. Codes: `aseg` codes unchanged, left parcel k is
1000 + k and right parcel k is 2000 + k, with k the annotation index (k = 0 is the
medial wall, `Background+FreeSurfer_Defined_Medial_Wall_<LH|RH>` in
`parcels.json`).

With several threads (`--threads`), `mri_aparc2aseg` splits the volume into
slices, and the result differs between thread counts in a few voxels, most of
them at the midline. The `aparc2aseg` rule of the
development workflow therefore runs it with `aparc2aseg_threads` threads (default
1), a key of its own, so that the labelled volume depends neither on the machine
nor on recon-all's `threads`.

The `parcellation` step moves the volume onto the output grid, with the masks
deciding the tissue first and the label second: a voxel of `mask_gray` takes,
among the gray labels (parcels and the gray `aseg` structures), the one with the
largest interpolated share; a voxel of `mask_white` the same among the white
labels; every other voxel is 0. The interpolation and the tie rule are those of
the brain labels of the `masks` step. A mask voxel none of whose eight
surrounding conformed voxels carries a label of its tissue then takes the label
of the nearest labelled voxel of the same tissue on the output grid (gray among
gray, white among white; Euclidean distance in mm; among equally near voxels the
first in C order of the grid). Every voxel of `mask_gray` and `mask_white` thus has
a label of its tissue; the step prints how many voxels were filled.

`parcellation_<atlas>_lut.txt` is a colour table in FreeSurfer's format
(`index name R G B A`) with one line per code of the volume and 0 = `Unknown`:
parcel names as in `parcels.json` and colours from the annotation, the other
names and colours from `FreeSurferColorLUT.txt`. Both files sit beside the head
model files; cedalion's head model workflow does not read them.

## Development workflow

`workflow/Snakefile` runs all steps for the samples of a config (see
`config/config.yaml`). The target `head_model_files` makes the files that
cedalion's head model workflow reads, `parcellations` the labelled volumes, and
`all` both:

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
