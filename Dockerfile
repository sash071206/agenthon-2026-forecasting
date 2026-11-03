# Agenthon 2026 Track 2 (Forecasting) - submission image.
#
# The organisers run:  docker run <image> forecast --panels /input/panels --text /input/text \
#                                  --asof YYYY-MM-DD --out /output/forecast.parquet
# with /input mounted read-only, /output writable and no network except the House model route.
#
#   docker build --platform linux/amd64 -t <dockerhub-user>/agenthon-t2:final .
#
# The image uploaded for the Final pinned the same library versions, the organisers' toolkit at
# v2.6.1 and their Track 2 kit at commit b9c663d. Both are installed here from their official
# GitHub archives rather than copied into this repository (see README, "Licences").
FROM python:3.13-slim-bookworm

LABEL qfbench2.interface_version=2.0
LABEL qfbench2.track=forecasting
LABEL qfbench2.verb=forecast

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir \
        "numpy==2.1.3" "pandas==2.2.3" "pyarrow==18.1.0" "jsonschema==4.23.0" \
        "qfbench2-common @ https://github.com/Agenthon-2026/Agenthon2026-public/archive/refs/tags/v2.6.1.tar.gz#subdirectory=common" \
        "qfbench2-track-forecasting @ https://github.com/Agenthon-2026/track2-forecasting-public/archive/b9c663d239a0e6b86ebd3f3f2d5aead88516067d.tar.gz"

WORKDIR /work
COPY t2agent /opt/t2agent
COPY tools/make_descriptor.py /opt/make_descriptor.py
ENV PYTHONPATH=/opt

# The verb on PATH (replaces the kit's reference `forecast` script).
RUN printf '#!/bin/sh\nexec python3 -m t2agent.cli "$@"\n' > /usr/local/bin/forecast \
 && chmod +x /usr/local/bin/forecast

# Non-root: the harness mounts /input read-only and /output writable; nothing else is written.
RUN useradd --create-home --uid 1000 runner
USER runner

CMD ["forecast", "--help"]
