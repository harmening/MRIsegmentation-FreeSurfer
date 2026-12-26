# Changelog

## 0.2.0

- Every result lies on the grid of the input T1 `<results_dir>/<sample>/<sample>.nii`
  and goes to `<results_dir>/<sample>/segmentation/`; intermediate files stay in
  `<results_dir>/<sample>/freesurfer/`. The pipeline no longer resamples or erases
  (step `grid` and sample key `erase` removed).
- The labelled volume comes from `mri_surf2volseg`, called as recon-all calls it for
  `aparc+aseg.mgz`, on a copy of `aseg.mgz` in which ribbon cortex over `aseg` label 24
  is cortex (new step `ribbon-cortex`). Cortex that `mri_surf2volseg` leaves
  unlabelled gets the medial-wall code of its hemisphere, 1000 or 2000 (new step
  `medial-wall`). The new step `transfer` moves the volume onto the input grid,
  deciding each voxel's tissue before its label (`transfer_tissue_then_label`), so
  the masks do not depend on the atlas; the masks are read from the moved volume.
  Removed: steps `subject-links` and `parcellation` and the fill from the nearest
  voxel of a tissue.
- `segmentation.json`: `format_version`, `pipeline`, `version`, `tools` (FreeSurfer
  version, SAMSEG atlas), `mni_registration`, `template_space`.
- `mni_registration: synthmorph` takes `y_` and `iy_` from recon-all's SynthMorph
  registration to MNI152; `talairach` (default) keeps the affine.
- recon-all: a finished subject directory is used as it is, an unfinished one is
  resumed; `-T2 -T2pial` with a T2; 24000 MB. Nothing is written into the subject
  directory.
- The workflow stops unless FreeSurfer is 8.2.0 or later.
- Each image rule builds its own `docker run` or `apptainer exec` line (FreeSurfer
  image and package image); `engine: none` runs in the local environment.
- The package image holds the Schaefer annotations.
- No more `fsaverage6.{L,R}.<atlas>.labelmap.json`.

## 0.1.0.dev0

First development version.
