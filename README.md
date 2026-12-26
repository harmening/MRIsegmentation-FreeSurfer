# MRIsegmentation-FreeSurfer

`workflow/Snakefile` turns a T1 into the files of a head model: six tissue masks,
scalp and cortex surfaces, a cortical parcellation and the deformation fields to and
from MNI152. Every volume lies on the grid of the T1 you give it. The Python package
is `mrisegmentation`; the FreeSurfer steps live in `mrisegmentation.freesurfer`.

## Status

Version 0.2.0, see `CHANGELOG.md`. Output format version 1.

## Input and output

Input in `<results_dir>/<sample>/`: `<sample>.nii`, and with `t2: true` also
`T2_<sample>.nii`. The pipeline does not resample the T1. Output in
`<results_dir>/<sample>/segmentation/`:

| File | Content |
|---|---|
| `mask_{air,skin,bone,csf,gray,white}.nii` | uint8, 0/1, disjoint, shape and affine of `<sample>.nii` |
| `mask_scalp.obj` | scalp surface, vertices as 1-based voxel indices of that grid, none outside its field of view (0.5 to n + 0.5) |
| `mask_brain.obj` | cortex surface of `brain_surface`, left hemisphere first, same convention |
| `cortex_{pial,mid,white}.obj` | the three reduced cortex surfaces, same convention |
| `cortex_inflated.obj` | inflated cortex in mm, vertex order and faces of `mask_brain.obj` |
| `parcels.json` | per parcel `Vertices` (0-based, into `mask_brain.obj`), `Color`, `Label`, `Region` |
| `y_<sample>.nii`, `iy_<sample>.nii` | MNI152 to native and native to MNI152, SPM-format deformation fields (X, Y, Z, 1, 3); `iy_` on the grid of the masks |
| `parcellation_<atlas>.nii`, `parcellation_<atlas>_lut.txt` | labelled volume on the grid of the masks and its colour table |
| `segmentation.json` | `format_version` (1), `pipeline` (`MRIsegmentation-FreeSurfer`), `version`, `tools` (`freesurfer`, `samseg_atlas`), `mni_registration`, `template_space` |

Intermediate files go to `<results_dir>/<sample>/freesurfer/`, files shared by all
samples to `<results_dir>/freesurfer/`.

### Why the grid of the input T1

The T1 you give is the one grid every other tool shares: other segmentation
pipelines write their masks on it, and fMRI and anatomical analyses register to it.
FreeSurfer works on its own conformed grid (256³, 1 mm, coronal slices), which is
another grid for most scans. So every volume here is on the input grid, and the
surfaces carry voxel indices of that grid.

### The subject directory stays complete

The pipeline writes nothing into `<subjects_dir>/<sample>/`. Its own copies
(`aseg_ribbon_cortex.mgz`, the subject annotations of the atlas, the labelled volume
on the conformed grid) go to `<results_dir>/<sample>/freesurfer/`. Tools that read a
FreeSurfer subject directory directly (FreeView, MNE-Python's BEM and source space
functions, FreeSurfer's own statistics) find it as `recon-all` left it.

## How the files are made

FreeSurfer's own programs make every label. The package adds three steps of its
own: the ribbon rule (step 4), the medial-wall rule (step 6) and the move onto the
input grid (step 7).

1. `recon-all` on `<sample>.nii` (with a T2: `-T2 T2_<sample>.nii -T2pial`). A
   subject directory with `scripts/recon-all.done` is used as it is; one without
   that file is resumed with `recon-all -s <sample> -all`, never deleted.
2. SAMSEG (`run_samseg`) on `<sample>.nii`, with the atlas
   `samseg+cc+pons+verm+charm+wmcrowns` (`samseg_atlas: charm-combined`, the default)
   or SAMSEG's own (`default`). SAMSEG runs on the T1 only, on the input grid, so its
   labels need no move.
3. `mri_surf2surf` maps the fsaverage annotation onto the subject (each subject
   vertex takes the label of the nearest fsaverage vertex on the registered
   spheres) and writes it to `<sample>/freesurfer/`, outside the subject directory.
4. The step `ribbon-cortex` writes a copy of `aseg.mgz` in which every voxel that
   `ribbon.mgz` calls cortex and `aseg.mgz` calls CSF outside the brain (24) gets the
   cortex label of its hemisphere (3 or 42). Those voxels lie between the white and
   the pial surface, so they count as gray matter.
5. `mri_surf2volseg` builds `aseg` with the atlas parcels on the conformed grid from
   that copy. The call is the one with which recon-all writes `aparc+aseg.mgz`, with
   the atlas annotations, the copy as `--i` and another output file. Left parcel k
   has the code 1000 + k, right parcel k 2000 + k (k: annotation index).
6. The step `medial-wall` gives the medial-wall code of its hemisphere (1000 left,
   2000 right: annotation index 0, named as in `parcels.json`) to every voxel that
   is cortex (3, 42) in the input of `mri_surf2volseg` and 0 in its output.
   `mri_surf2volseg` leaves cortex unlabelled where the nearest vertex lies on the
   atlas's medial wall; these voxels lie between the white and the pial surface and
   stay gray matter.
7. The step `transfer` moves that volume onto the input grid (see below).
8. The step `masks` reads the moved volume and SAMSEG's `seg.mgz`. Inside the brain
   the labelled volume decides: parcels and the gray `aseg` structures are gray, the
   white `aseg` structures white, the ventricles CSF (table `ASEG_TISSUE` in
   `mrisegmentation.freesurfer.volumes`). Outside it SAMSEG decides CSF, bone, skin
   and air (one table per SAMSEG atlas). `parcellation_<atlas>.nii` is the labelled
   volume inside `mask_gray` and `mask_white` and 0 elsewhere, so every voxel of
   these masks has a label of its tissue.
9. The step `surfaces` writes the scalp (isosurface of the head mask) and the cortex
   reduced to `cortex_vertices` vertices on `?h.sphere`; `parcels` takes the labels
   of the kept vertices from the annotation of step 3.
10. `y_` and `iy_` come from the affine `talairach.xfm` and FreeSurfer's
    MNI305-to-MNI152 affine (`mni_registration: talairach`, the default). With
    `mni_registration: synthmorph` they come from recon-all's SynthMorph
    registration to the MNI152 2009c asymmetric template:
    `mri_warp_convert --outras` turns
    `mri/transforms/synthmorph.1.0mm.1.0mm/warp.to.mni152.1.0mm.1.0mm{,.inv}.nii.gz`
    into RAS displacement fields, and the step `deformations` samples them (`iy_`
    from the inverse warp, `y_` from the forward warp). Inside the brain `iy_`
    followed by `y_` returns to within 0.5 mm; in parts of the scalp and face the
    two warps disagree by several millimetres.
11. The step `segmentation-json` records the version of this package, the FreeSurfer
    version of the subject directory (`scripts/build-stamp.txt`), the SAMSEG atlas
    folder, the registration and the template space (`MNI152NLin2009cAsym` for
    synthmorph, `MNI152` for talairach).

### The label transfer

`mri_label2vol --regheader` moves a labelled volume by taking the nearest source
voxel. On a 1 mm grid whose voxel centres lie half a voxel off the conformed ones,
every target centre sits exactly between source centres. FreeSurfer 8.2.0 then picks
the same one of the eight corners for nearly every voxel, so the labels move by half
a voxel on each axis (0.87 mm) against the T1, SAMSEG and the surfaces.

`transfer_labels` (in `mrisegmentation.freesurfer.volumes`) votes. For each target
voxel, every label's indicator is interpolated trilinearly from the eight
surrounding source voxels, and the label with the largest weight wins. At a tie (two
or more labels within 1e-9 of the largest, as at a centre half-way between source
centres) the tied labels are compared again with cubic B-spline weights over the
4 x 4 x 4 surrounding voxels, which looks one voxel further out on each side. If they
are still tied, the label of the first of the eight trilinear neighbours in C order
of their offsets wins. The comparisons use the tolerance, so the result depends
neither on the order in which weights are summed nor on the memory layout.

The step `transfer` decides the tissue of a voxel before its label
(`transfer_tissue_then_label`). It first runs this vote with every label replaced by
its tissue, the labels without a tissue (0 and 24) forming one class outside the
brain. The voxel then takes, among the labels of the winning tissue around it, the
one with the largest weight, with the same tie rule. A vote per label would let one
white label beat several parcels that together outweigh it, so the masks would
depend on how finely the atlas splits the cortex; voted by tissue, they are the same
for every atlas. The log of the rule `transfer` counts the ties and those left
unresolved, for both votes.

The workflow stops at its first FreeSurfer rule unless the image reports
FreeSurfer 8.2.0 or later: 8.1.0 ignores `run_samseg --atlas`.

SAMSEG gives the same segmentation on every run only with one thread for its own
code and for the linear algebra library; the `samseg` rule sets these to
`samseg_threads` (default 1).

If the field of view of the scan ends above the chin, SAMSEG labels only part of
the head in the lowest slices, with either atlas. The head mask and the scalp then
taper towards the bottom of the image.

## Workflow

```bash
snakemake -n -p --configfile my_config.yaml      # dry run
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
| `mni_registration` | `synthmorph` or `talairach` |
| `freesurfer_license` | licence file, mounted into the FreeSurfer image (needed with docker and apptainer) |

Each image rule builds its own `docker run` or `apptainer exec` line, mounts
`results_dir` and `subjects_dir` at the same path and runs as the calling user
(`user: host`). FreeSurfer programs run in the official image
`freesurfer/freesurfer:8.2.0`, the Python steps in the package image
`ghcr.io/harmening/mrisegmentation-freesurfer:v0.2.0`. With `engine: none` both run
in the local environment (FreeSurfer on the `PATH`, `FS_LICENSE` set).

`.test/config/config.yaml` is for dry runs only:

```bash
snakemake -n --configfile .test/config/config.yaml
```

## Steps

`mrisegmentation-freesurfer <step>` (or `python -m mrisegmentation.freesurfer`)
reads files and writes files. No step calls a FreeSurfer program.

| Step | Reads | Writes |
|---|---|---|
| `ribbon-cortex` | `aseg.mgz`, `ribbon.mgz` | `aseg_ribbon_cortex.mgz` |
| `medial-wall` | the input and the output of `mri_surf2volseg` | the labelled volume with the medial-wall codes |
| `transfer` | that volume, `<sample>.nii`, the atlas | the labelled volume on the input grid |
| `masks` | `<sample>.nii`, the labelled volume on its grid, SAMSEG's `seg.mgz`, the atlas, `FreeSurferColorLUT.txt` | `mask_<tissue>.nii`, `parcellation_<atlas>.nii`, `parcellation_<atlas>_lut.txt` |
| `surfaces` | masks, `?h.{white,pial,sphere,inflated}` | `mask_scalp.obj`, `mask_brain.obj`, `cortex_{pial,mid,white}.obj`, `cortex_inflated.obj`, `cortex_subset.json` |
| `atlas` | | Schaefer 2018 annotations, copied from `$MRISEGMENTATION_ATLAS_DIR` (set in the image) or downloaded from a pinned commit, SHA256 checked |
| `parcels` | the subject annotation of `mri_surf2surf`, the atlas, `cortex_subset.json` | `parcels.json` |
| `deformations` | the RAS displacement fields of the SynthMorph warps, or `talairach.xfm`; masks | `y_<sample>.nii`, `iy_<sample>.nii` |
| `segmentation-json` | `scripts/build-stamp.txt`, SAMSEG atlas, registration | `segmentation.json` |

## Docker

```bash
docker build -t ghcr.io/harmening/mrisegmentation-freesurfer:v0.2.0 .
```

The image holds the Python package and the Schaefer annotations (fetched at build
time from the pinned commit, SHA256 checked). FreeSurfer is not in it.

## Tests

```bash
pytest
ruff check . && ruff format --check .
```

The tests need no FreeSurfer licence.

## Licence

GPL-3.0-or-later, see `LICENSE`. FreeSurfer has its own licence and is not part
of this repository or its image.
