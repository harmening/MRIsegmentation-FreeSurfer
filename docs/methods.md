# Methods

How `workflow/Snakefile` makes the files of `<results_dir>/<sample>/segmentation/`
from `<results_dir>/<sample>/<sample>.nii`. "The T1" below is that file, or with
`resample_mm` its resampled copy `<results_dir>/<sample>/freesurfer/t1_resampled.nii`.

## Output files

| File | Content |
|---|---|
| `mask_{air,skin,bone,csf,gray,white}.nii` | uint8, 0/1, disjoint, shape and affine of the T1 |
| `mask_scalp.obj` | scalp surface, vertices as 1-based voxel indices of that grid, none outside its field of view (0.5 to n + 0.5) |
| `mask_brain.obj` | cortex surface of `brain_surface`, left hemisphere first, same convention |
| `cortex_{pial,mid,white}.obj` | the three reduced cortex surfaces, same convention |
| `cortex_inflated.obj` | inflated cortex in mm, vertex order and faces of `mask_brain.obj` |
| `parcels.json` | per parcel `Vertices` (0-based, into `mask_brain.obj`), `Color`, `Label`, `Region` |
| `y_<sample>.nii`, `iy_<sample>.nii` | MNI152 to native and native to MNI152, SPM-format deformation fields (X, Y, Z, 1, 3); `iy_` on the grid of the masks |
| `parcellation_<atlas>.nii`, `parcellation_<atlas>_lut.txt` | labelled volume on the grid of the masks and its colour table |
| `segmentation.json` | `format_version` (1), `pipeline` (`MRIsegmentation-FreeSurfer`), `version`, `tools` (`freesurfer`, `samseg_atlas`), `resample_mm` (voxel size of the resampled T1, or `null`), `mni_registration` (`talairach`), `template_space` (`MNI152`) |

Intermediate files go to `<results_dir>/<sample>/freesurfer/`, files shared by all
samples to `<results_dir>/freesurfer/`.

## Why the grid of the input T1

The T1 you give is the one grid every other tool shares: other segmentation
pipelines write their masks on it, and fMRI and anatomical analyses register to it.
FreeSurfer works on its own conformed grid (256³, 1 mm, coronal slices), which is
another grid for most scans. So every volume here is on the input grid, and the
surfaces carry voxel indices of that grid.

Very fine scans are the exception. SAMSEG's memory grows with the number of voxels:
on a scan of 512 x 512 x 160 voxels of 0.48 x 0.48 x 1 mm it needed more than 15 GiB,
on the same scan resampled to 1 mm 7.2 GiB.
With `resample_mm: 1` the rule `resample` writes a copy of the T1 with isotropic
1 mm voxels (`mri_convert --voxsize 1 1 1 -rt interpolate`: trilinear, the axes of
the scan, the first voxel centre in place), and SAMSEG and every output use that
grid instead. `recon-all` reads the T1 as given: it resamples to its conformed 1 mm
grid itself, so subject directories made before stay valid with their input record.
`resample_mm` is off by default; how much memory a scan needs depends on the machine
it runs on, so the workflow does not check the voxel size.

`mri_convert` keeps the scan's first voxel centre, so the 1 mm grid can end up to one
output voxel before the scan's edge on the high side of an axis. On a scan of
512 x 512 x 160 voxels of 0.48 x 0.48 x 1 mm that is a strip of 0.26 mm at the high
side of the first two axes, which holds only background there.

## The subject directory stays complete

The pipeline writes nothing into an existing `<subjects_dir>/<sample>/`; into one
that `recon-all` makes it writes only the input record
(`scripts/headmodel_input_sha256.txt`). Its own copies
(`aseg_ribbon_cortex.mgz`, the subject annotations of the atlas, the labelled volume
on the conformed grid) go to `<results_dir>/<sample>/freesurfer/`. Tools that read a
FreeSurfer subject directory directly (FreeView, MNE-Python's BEM and source space
functions, FreeSurfer's own statistics) find it as `recon-all` left it.

## How the files are made

FreeSurfer's own programs make every label. The package adds three steps of its
own: the ribbon rule (step 4), the medial-wall rule (step 6) and the move onto the
grid of the T1 (step 7).

1. `recon-all` on `<sample>.nii` (with a T2: `-T2 T2_<sample>.nii -T2pial`). A new
   subject directory gets the SHA256 of its input images in
   `scripts/headmodel_input_sha256.txt`; a subject directory whose record names
   other images stops the job. A subject directory with `scripts/recon-all.done` is
   used as it is; one without that file is resumed with `recon-all -s <sample> -all`,
   never deleted. One without a record (made elsewhere) is used or resumed, and the
   log says that its input is not checked.
2. SAMSEG (`run_samseg`) on the T1, with the atlas
   `samseg+cc+pons+verm+charm+wmcrowns` (`samseg_atlas: charm-combined`, the default)
   or SAMSEG's own (`default`). SAMSEG runs on the T1 only, on its grid, so its
   labels need no move. A T2 goes to `recon-all` only.
3. `mri_surf2surf` maps the fsaverage annotation onto the subject (each subject
   vertex takes the label of the nearest fsaverage vertex on the registered
   spheres) and writes it to `<sample>/freesurfer/`, outside the subject directory.
   A subjects folder without `fsaverage` gets a link to
   `$FREESURFER_HOME/subjects/fsaverage`.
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
7. The step `transfer` moves that volume onto the grid of the T1 (see below).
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
    MNI305-to-MNI152 affine (see "MNI152 registration").
11. The step `segmentation-json` records the version of this package, the FreeSurfer
    version of the subject directory (`scripts/build-stamp.txt`), the SAMSEG atlas
    folder, `resample_mm`, the registration (`talairach`) and the template space
    (`MNI152`).

## The label transfer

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

## SAMSEG: atlas, threads, field of view

`samseg_atlas: charm-combined` (the default) is the atlas
`samseg+cc+pons+verm+charm+wmcrowns` of FreeSurfer 8.2, which splits the skull and
soft tissue of SAMSEG's own atlas into the structures of SimNIBS charm's atlas:
cortical and cancellous bone, paranasal sinuses (air), arteries and veins (CSF),
fat, muscle and mucosa (skin). SAMSEG's own atlas (`default`) has no air label;
there the head's air is SAMSEG's unknown label inside the head mask. The tables are
`SAMSEG_CHARM_COMBINED_TISSUE` and `SAMSEG_TISSUE` in
`mrisegmentation.freesurfer.volumes`.

The workflow stops at its first FreeSurfer rule unless the image holds
FreeSurfer 8.2.0 or later: 8.1.0 ignores `run_samseg --atlas`.

SAMSEG gives the same segmentation on every run only with one thread for its own
code and for the linear algebra library; the `samseg` rule sets these to
`samseg_threads` (default 1).

If the field of view of the scan ends above the chin, SAMSEG labels only part of
the head in the lowest slices, with either atlas. The head mask and the scalp then
taper towards the bottom of the image.

## MNI152 registration

`y_<sample>.nii` holds, on an MNI152 grid around the head, the scanner position of
each MNI152 position; `iy_<sample>.nii` holds, on the grid of the T1, the
MNI152 position of each voxel. Both are 5-D (X, Y, Z, 1, 3) in mm, as SPM writes them.

The registration is recon-all's affine `talairach.xfm` (scanner RAS to MNI305)
followed by FreeSurfer's fixed MNI305-to-MNI152 affine; `iy_` and `y_` are inverses
of each other.

Version 0.2.0 offered `mni_registration: synthmorph`, recon-all's nonlinear
SynthMorph registration. It was removed in 0.3.0: recon-all registers a cropped
template (MNI152 x -76 to 75, y -112 to 76, z -76 to 85 mm), and outside that box
its warps give no usable position, so the nasion, inion, right preauricular point
and vertex of the 10-10 system and parts of the scalp and face had wrong
coordinates.

`segmentation.json` records `mni_registration: talairach` and `template_space: MNI152`.
