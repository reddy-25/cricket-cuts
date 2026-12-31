# syntax=docker/dockerfile:1
# Static ffmpeg/ffprobe builds: avoids pulling ~400 MB of Debian GPU/X11 dependencies with apt's ffmpeg.
FROM mwader/static-ffmpeg:9.1-1 AS ffmpeg

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=ffmpeg /ffmpeg /ffprobe /usr/local/bin/

WORKDIR /srv
COPY pyproject.toml ./
COPY app ./app
# RapidOCR depends on the GUI build of OpenCV, which needs libGL; swap in the headless wheel instead.
# The pip cache mount keeps downloaded wheels across rebuilds without baking them into the image.
RUN --mount=type=cache,target=/root/.cache/pip pip install ".[s3]" \
 && pip uninstall -y opencv-python \
 && pip install "opencv-python-headless>=4.8" \
 && python -c "import cv2, rapidocr_onnxruntime" \
 && useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data
COPY alembic.ini ./
COPY alembic ./alembic

USER app
ENV CC_DATA_DIR=/data
EXPOSE 8301
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8301"]
