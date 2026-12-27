# MRIsegmentation-FreeSurfer

From one T1-weighted MRI scan of a head, this pipeline makes the files you need to
build a head model for fNIRS and diffuse optical tomography (DOT): which voxel is
skin, bone, CSF, gray or white matter, the scalp and cortex surfaces, a parcellation
of the cortex, and the mapping to and from MNI152 space. It runs FreeSurfer 8.2.0
(`recon-all` and SAMSEG) in containers and writes every result on the grid of the
scan you give it, or of a 1 mm copy of it for very fine scans (`resample_mm`).

Version 0.3.0, see `CHANGELOG.md`.

Output in `results/<sample>/segmentation/`:

| File | What it is for |
|---|---|
| `mask_air.nii`, `mask_skin.nii`, `mask_bone.nii`, `mask_csf.nii`, `mask_gray.nii`, `mask_white.nii` | one 0/1 volume per tissue, no voxel in two masks: the optical (or electrical) properties of the head |
| `mask_scalp.obj` | the scalp surface: where optodes or electrodes sit |
| `mask_brain.obj` | the cortex surface, reduced to 25,000 vertices: where the image is reconstructed |
| `cortex_pial.obj`, `cortex_mid.obj`, `cortex_white.obj` | the same cortex at the pial surface, half-way and at the white matter |
| `cortex_inflated.obj` | the inflated cortex, for plots |
| `parcels.json` | the parcel (Schaefer 2018, 600 parcels) of each vertex of `mask_brain.obj` |
| `parcellation_Schaefer17_600.nii`, `parcellation_Schaefer17_600_lut.txt` | the same parcels, and FreeSurfer's subcortical structures, as a volume, with its colour table |
| `y_<sample>.nii`, `iy_<sample>.nii` | from MNI152 to the scan and back (SPM's format): for template positions such as the 10-10 system |
| `segmentation.json` | the pipeline, its version and the settings that made the folder |

`docs/methods.md` says how each file is made; `docs/development.md` covers the code,
the steps, the image and the tests.

## What you need

- Docker, or Apptainer.
- A FreeSurfer licence file, free from
  <https://surfer.nmr.mgh.harvard.edu/registration.html>.
- Python 3.11 or later with Snakemake 8 or later.
- Memory: one subject at a time ran in a Docker VM with 13 GiB; SAMSEG needs 7 to
  9 GiB on scans of about 1 mm (finer scans: `resample_mm`, see below), and two
  `recon-all` at once ran out of memory there. The `recon_all` step
  asks for 24000 MB, every other step for 8000 MB (`resources: mem_mb`).
- Time per subject, with 4 threads: `recon-all` took 2.3 to 3.4 hours on three
  subjects, SAMSEG about 16 minutes, the rest a few minutes.

## Quick start

1. Get the workflow:

   ```bash
   git clone https://github.com/harmening/MRIsegmentation-FreeSurfer
   cd MRIsegmentation-FreeSurfer
   ```

2. Install Snakemake: `pip install snakemake`.

3. Put your T1 (NIfTI, `.nii`) at `results/sub01/sub01.nii`:

   ```bash
   mkdir -p results/sub01
   cp /path/to/your_t1.nii results/sub01/sub01.nii
   ```

4. Write `my_config.yaml`:

   ```yaml
   samples:
     sub01: {}
   freesurfer_license: /path/to/license.txt
   ```

   If your scan is finer than about 1 mm (for example 0.5 x 0.5 x 1 mm) and memory
   is short, add the line `resample_mm: 1` (see "Fine scans" below).

5. Run it:

   ```bash
   snakemake --cores 4 --configfile my_config.yaml
   ```

The files are then in `results/sub01/segmentation/`. FreeSurfer's own subject
directory is in `subjects/sub01/`. Run `snakemake -n --configfile my_config.yaml`
first to see the steps without running them. More subjects: one more line each
under `samples:`, each scan in its own folder.

## Options

Add these to `my_config.yaml`; every other setting and its default is in
`config/config.yaml`.

| Setting | Default | |
|---|---|---|
| `t2: true` (per sample, `sub01: {t2: true}`) | `false` | a T2 at `results/sub01/T2_sub01.nii` improves the pial surface (`recon-all -T2pial`) |
| `brain_surface` | `mid` | `pial`, `mid` or `white`: the surface in `mask_brain.obj` |
| `resample_mm` | `null` | `1`: SAMSEG and every output use a copy of the T1 with 1 mm voxels (for fine scans when memory is short); `null`: the grid of the T1 |
| `atlas` | `Schaefer17_600` | the cortical parcellation (only this one so far) |
| `subjects_dir` | `subjects` | where FreeSurfer's subject directories are; an existing `<subjects_dir>/sub01` is used |
| `container: {engine: ...}` | `docker` | `docker`, `apptainer`, or `none` (see below) |

## Limits and common problems

- **Field of view.** If the scan ends above the chin, the lowest slices hold only
  part of the head, and the head mask and scalp taper towards the bottom of the
  image.
- **Scans with neck.** SAMSEG labels the head only as far down as its atlas reaches.
  On the ICBM-152 template, whose image reaches z = -148 mm, it stopped at
  z = -74 mm, and the head mask ends there.
- **Fine scans.** SAMSEG's memory grows with the number of voxels. On a scan of
  512 x 512 x 160 voxels of 0.48 x 0.48 x 1 mm it needed more than 15 GiB and was
  stopped in a container with 16 GB; on the same scan resampled to 1 mm it needed
  7.2 GiB. For scans finer than about 1 mm, set `resample_mm: 1` when memory is
  short. The T1 is then resampled to 1 mm voxels
  (FreeSurfer's `mri_convert`, trilinear, with the scan's own axes), and the masks,
  surfaces and fields lie on that grid; `recon-all` still reads the T1 as given.
- **Memory.** Snakemake limits memory only when you tell it how much there is:
  `snakemake --cores 4 --resources mem_mb=12000 --configfile my_config.yaml` runs
  one SAMSEG or `recon-all` at a time on a machine with 12 GB free. Without
  `--resources`, `--cores 4` runs up to four one-thread SAMSEG jobs of different
  subjects at once.
- **A subject directory from an earlier run.** A finished one is used as it is, an
  unfinished one is resumed. A new one records the SHA256 of its input images, and a
  later run with other images stops; delete `subjects/sub01` or set another
  `subjects_dir`. One made elsewhere is used without that check, and its log says so.
- **FreeSurfer 8.2.0 or later.** The workflow stops at the start with an older
  image: 8.1.0 ignores the SAMSEG atlas option.
- **Paths without spaces.** The workflow stops at the start if `results_dir`,
  `subjects_dir` or the licence path contain whitespace.
- **Without containers** (`container: {engine: none}`): FreeSurfer 8.2.0 must be on
  the `PATH` with `FS_LICENSE` set, and the Python packages of this repository must
  be installed (`pip install .` in this folder).

## Use from another workflow

Other tools read only `results/<sample>/segmentation/`, whatever made it. cedalion's
head model workflow (`workflows/headmodel`) has its own copy of these rules for its
`freesurfer` backend and builds fNIRS head models from the folder.

## Scope

Built for fNIRS/DOT head models. Nested BEM surfaces for EEG (scalp, outer and inner
skull) are not included yet; they are planned.

## Licence

GPL-3.0-or-later, see `LICENSE`. FreeSurfer has its own licence and is not part of
this repository or its image.
