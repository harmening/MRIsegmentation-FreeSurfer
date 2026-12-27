# Changelog

## 0.3.0

- recon-all writes the SHA256 of the T1 (and T2) to
  `scripts/headmodel_input_sha256.txt` of a new subject directory and stops on a
  subject directory whose record names other images, and when neither `sha256sum`
  nor `shasum` gives a digest. A subject directory without a record is used or
  resumed, and the log says its input is not checked. When recon-all fails, the last
  lines of its log go to the terminal.
- `surf2surf` links `$FREESURFER_HOME/subjects/fsaverage` into a subjects folder
  that has no `fsaverage`.
- The workflow stops at the start if the licence path is no file (docker and
  apptainer), if `results_dir`, `subjects_dir` or the licence path contain
  whitespace, or if `subjects_dir` is a file.
- Removed: `mni_registration` and its option `synthmorph` (rule `mni152_warps`, the
  options `--registration`, `--warp`, `--inverse-warp` of the step `deformations` and
  `--mni-registration` of `segmentation-json`). recon-all's SynthMorph warps cover a
  cropped template only, so `y_` and `iy_` were wrong in parts of the scalp and face
  and at four 10-10 fiducials. `talairach` is the only registration.
- `resample_mm` (default `null`): the T1 is resampled to isotropic voxels of that
  size by `mri_convert` (rule `resample`, `<sample>/freesurfer/t1_resampled.nii`),
  and SAMSEG and every output use that grid; recon-all keeps the input T1.
  `segmentation.json` records `resample_mm` (format version 1).
- README for users; methods in `docs/methods.md`, development in
  `docs/development.md`.
- Tests of these rules with stub programs, and CI (GitHub Actions: tests, ruff, dry
  run of `.test/config/config.yaml`).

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
