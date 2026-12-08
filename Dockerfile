# Cloud GPU (RunPod / AWS / GCP) Docker image supporting both
# Lightweight Rasterizer (PyRender EGL) and BlenderProc2 + Cycles (CUDA/OptiX)
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYOPENGL_PLATFORM=egl \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    libegl1 \
    libegl1-mesa \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/syngen

COPY pyproject.toml requirements.txt requirements-blenderproc.txt ./
RUN pip3 install --no-cache-dir -r requirements-blenderproc.txt

COPY . .
RUN pip3 install --no-cache-dir --no-deps -e .

# Pre-warm Blender installation for BlenderProc on image build
RUN blenderproc quickstart || true

ENTRYPOINT ["python3", "scripts/generate.py"]
CMD ["--config", "configs/pipeline.yaml"]
