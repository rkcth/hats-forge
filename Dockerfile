# hats-forge: Model-agnostic HATS / CAST v3 Control-Vector Trainer for Radiance
# Blackwell-ready (CUDA 12.8+) container for Google Cloud Run RTX PRO 6000 / L4 & local GPUs.
# ZERO baked secrets — pass HF_TOKEN at runtime via env or GCP Secret Manager.

FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    WATCHDOG_MAX_SECONDS=18000 \
    WATCHDOG_IDLE_SECONDS=900

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml LICENSE README.md /app/
COPY hats_forge /app/hats_forge
COPY entrypoint.sh /app/entrypoint.sh

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[hf,quant]" \
    && python3 -c "import transformers, google.protobuf, PIL; from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'gemma4_unified' in CONFIG_MAPPING or 'gemma4' in CONFIG_MAPPING, f'transformers {transformers.__version__} missing gemma4 support'; print('transformers verified:', transformers.__version__)" \
    && chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
CMD []
