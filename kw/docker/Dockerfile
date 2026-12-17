# Sandbox image for auditing untrusted, LLM-written kernels.
# Run with: --network none --read-only --tmpfs /tmp --user 65534 --gpus device=0 (see kw/sandbox.py)
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 \
      torch==2.6.0+cu124 triton==3.2.0 "numpy>=1.26,<3" pyyaml liger-kernel==0.8.6
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TRITON_CACHE_DIR=/tmp/triton HOME=/tmp
WORKDIR /kw
