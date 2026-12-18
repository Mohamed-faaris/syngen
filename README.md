# SynGen

Config-driven 3D-to-2D synthetic data generation pipeline built for detecting **white-and-blue boxes on mostly white shelves**.

## Key Features

- **Zero Hardcoding**: Every input model, shelf preset, lighting range, camera pose, distractor rule, and annotation export option is driven by YAML files in `configs/` (validated by Pydantic) with optional `--set` CLI overrides.
- **Dual Rendering Backends**:
  - `lightweight`: Fast rasterizer (`pyrender` EGL/OSMesa on Cloud GPU or pure-NumPy/OpenCV fallback) with depth-based ambient occlusion and contact shadows—ideal for rapid iteration and high-volume prototyping.
  - `blenderproc`: Photorealistic headless **BlenderProc2 + Cycles** (CUDA/OptiX/CPU) with physically based white-on-white bounce lighting, specular metal shelf reflections, under-shelf LED strips, and PyBullet physics settling.
- **White-Shelf Domain Presets**:
  - `white_retail_shelf.yaml`: Matte white laminate gondola with solid back panel and price rails.
  - `glossy_metal_rack.yaml`: Semi-gloss powder-coated white metal rack with cool LEDs and specular highlights.
  - `cluttered_aisle.yaml`: Warm-lit off-white/cream shelves with denser white/blue hard-negative distractors and blue price rails.
- **Unified Annotations**: Exports **YOLO** (`labels/<split>/*.txt` + `data.yaml`), **COCO JSON** (`annotations/instances_<split>.json` with simplified polygons), **16-bit Instance Segmentation PNGs** (`masks/<split>/*.png`), and visual **QC Overlays** (`qc/<split>/*_qc.jpg`).

## Quickstart (Cloud GPU: Colab / RunPod / AWS)

### 1. Install Dependencies

For **Lightweight mode**:
```bash
pip install -r requirements.txt
pip install -e .
```

For **BlenderProc2 + Cycles mode** (recommended for final photorealistic training data on NVIDIA GPU):
```bash
pip install -r requirements-blenderproc.txt
pip install -e .
```

### 2. Add Your `.glb` / `.gltf` 3D Models

Place your 3D models inside `assets/models/` and list them in `configs/models.yaml`. To test immediately without your own asset, generate a sample white-and-blue `.glb` box:

```bash
python3 scripts/create_sample_box.py
```

### 3. Run the Pipeline

Run with the default lightweight rasterizer:
```bash
python3 scripts/generate.py --config configs/pipeline.yaml
```

Switch to **BlenderProc2 + Cycles** on Cloud GPU without editing any files:
```bash
python3 scripts/generate.py --config configs/pipeline.yaml \
  --set runtime.backend=blenderproc \
  --set runtime.device=cuda \
  --set runtime.num_images=500
```

### 4. Validate the Generated Dataset

```bash
python3 scripts/validate_dataset.py --dataset-dir outputs/white_blue_box_shelf_v1
```

## Docker (RunPod / AWS / GCP)

```bash
docker build -t syngen:latest .
docker run --gpus all -v $(pwd)/assets:/workspace/syngen/assets -v $(pwd)/outputs:/workspace/syngen/outputs \
  syngen:latest --config configs/pipeline.yaml --set runtime.backend=blenderproc
```

## Pushing to GitHub

This repository is pre-configured with `origin` pointing to `https://github.com/Mohamed-faaris/syngen.git`:

```bash
git status
git push -u origin main
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```


## ModernGL EGL Backend

ModernGL provides a headless OpenGL 3.3 renderer for supported EGL devices, including the tested Jetson Orin NX configuration. It renders RGB and exact integer instance IDs in separate framebuffer attachments and uses the depth buffer for contact-shadow/AO post-processing.

Install the optional renderer dependencies in the environment used to run SynGen:

```bash
pip install -e '.[moderngl]'
```

Select it in `configs/runtime.yaml`:

```yaml
backend: "moderngl"
moderngl:
  backend: "egl"
  require_hardware: true
```

Or override the backend for one run:

```bash
python3 scripts/generate.py --config configs/pipeline.yaml \
  --set runtime.backend=moderngl \
  --set runtime.moderngl.require_hardware=true
```

Set `require_hardware: true` to reject software OpenGL renderers such as llvmpipe. The backend requires EGL and OpenGL 3.3; it does not install or configure system graphics drivers. No root privileges are required if ModernGL and glcontext are installed in the active Python environment.

The ModernGL test uses a deterministic synthetic box to verify RGB output and the integer instance-ID attachment:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_moderngl_backend.py' -v
```

Current limitations: the first implementation uses the existing centered-FOV camera model, does not yet consume calibrated camera intrinsics/distortion, and returns no per-instance unoccluded-area estimate. It supports the current uint16 annotation export range (instance IDs 1–65535).
