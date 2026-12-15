# MRIsegmentation-FreeSurfer

Head models for [cedalion](https://github.com/ibs-lab/cedalion) from FreeSurfer.
The Python package is `mrisegmentation`; the FreeSurfer path lives in
`mrisegmentation.freesurfer`. It reads the output files of FreeSurfer
(`recon-all`, SAMSEG) and writes the files from which cedalion's head model
workflow builds a head model folder. The package does not import cedalion.

## Status

Development version 0.1.0.dev0. The FreeSurfer path is not written yet.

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
