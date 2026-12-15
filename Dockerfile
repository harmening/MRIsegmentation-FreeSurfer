###############################################################################
# mrisegmentation: the Python steps of the FreeSurfer path
#
#   docker build -t mrisegmentation-freesurfer .
#   docker run --rm -it mrisegmentation-freesurfer
#
# FreeSurfer itself is not in this image. Its steps (recon-all, SAMSEG) run in
# the official image freesurfer/freesurfer:8.2.0 with the user's own licence;
# this image only reads the files they write.
###############################################################################

ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/harmening/MRIsegmentation-FreeSurfer" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.description="Head models for cedalion from FreeSurfer outputs"

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /opt/mrisegmentation
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && \
    pip freeze > /opt/mrisegmentation/pip-freeze.txt && \
    python -c "import mrisegmentation.freesurfer"

WORKDIR /data
CMD ["python"]
