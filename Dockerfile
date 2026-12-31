# mini-vllm server image.
#
# GPU (default): CUDA 13.2 devel base, matching torch 2.16's cu132 wheel. It carries nvcc
# and the CUDA headers; g++, python3-dev and ninja are added here, so the paged-attention
# kernel can JIT-compile inside the container (--attention-backend paged).
#
#   docker build -t mini-vllm:gpu .
#
# CPU (the Mac compose override): plain Ubuntu with CPU torch wheels; works on arm64.
# It has no nvcc, so it cannot build the paged kernel, and does not need to.
#
#   docker build -t mini-vllm:cpu --build-arg BASE=ubuntu:24.04 \
#     --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
ARG BASE=nvidia/cuda:13.2.1-devel-ubuntu24.04
FROM ${BASE}

# The torch every published result used. Pinned here only; pyproject.toml keeps its range.
ARG TORCH_VERSION=2.16.0
# Empty: PyPI's default build (CUDA 13.2 for torch 2.16 on x86_64 Linux).
ARG TORCH_INDEX=

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ python3 python3-dev python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch first, from the chosen index, so the project install below does not replace it.
RUN pip install --upgrade pip \
 && if [ -n "$TORCH_INDEX" ]; then \
      pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"; \
    else \
      pip install "torch==${TORCH_VERSION}"; \
    fi

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY mini_vllm ./mini_vllm
COPY bench ./bench
COPY tests ./tests
# structured: response_format support, named here rather than relying on dev to pull it in.
RUN pip install -e ".[serving,structured,cuda,dev]" \
 && python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# Ubuntu 24.04 images ship a user "ubuntu" with UID 1000; replace it with our own.
RUN (userdel --remove ubuntu 2>/dev/null || true) \
 && useradd --create-home --uid 1000 app \
 && mkdir -p /models /cache/torch_extensions \
 && chown -R app:app /models /cache /app
USER app

EXPOSE 8000
# Healthy once warm-up has finished, not merely once the port is open.
HEALTHCHECK --interval=10s --timeout=5s --start-period=600s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"

ENTRYPOINT ["python", "-m", "mini_vllm.server", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--model", "Qwen/Qwen2.5-0.5B-Instruct"]
