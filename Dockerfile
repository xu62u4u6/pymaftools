FROM python:3.11-slim

# procps is required by Nextflow to collect task metrics (ps)
RUN apt-get update \
    && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY pymaftools ./pymaftools

# setuptools-scm needs a fallback version when .git is excluded from build context
ARG PYMAFTOOLS_VERSION=0.6.0.dev0
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYMAFTOOLS=${PYMAFTOOLS_VERSION}

RUN pip install --no-cache-dir . \
    && rm -rf /src

WORKDIR /data
CMD ["pymaftools", "--help"]
