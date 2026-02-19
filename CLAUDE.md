# opensplat-cpu

Standalone pip-installable CPU Gaussian Splatting rasterizer extracted from [OpenSplat](https://github.com/pierotofy/OpenSplat). Forward-only (rendering, no training).

## Project Structure

- `csrc/` — C++ source files (copied from OpenSplat's `rasterizer/gsplat-cpu/` and `rasterizer/gsplat/`)
  - `gsplat_cpu.cpp` — Core rasterizer: projection, rasterization, SH evaluation, backward pass
  - `pybind_module.cpp` — pybind11 bindings exposing 4 functions to Python
  - `bindings.h` — C++ function declarations
  - `config.h` — Constants (originally for CUDA, included for compatibility)
- `opensplat_cpu/` — Python package
  - `__init__.py` — Re-exports (must `import torch` first to load shared libs)
  - `render.py` — High-level `render()` function (activations, projection matrix, SH eval, rasterize)
  - `ply.py` — `load_ply()` for binary little-endian PLY files (standard 3DGS format)
- `examples/render_ply.py` — CLI example: load PLY, render, save PNG
- `setup.py` — Build via `torch.utils.cpp_extension.CppExtension`

## Build

```bash
pip install -e .
```

Requires `torch>=2.0`. pybind11 is bundled with PyTorch. Compiles with `-std=c++17 -O3`.

## Key API

```python
from opensplat_cpu import load_ply, render

data = load_ply("model.ply")
image, transmittances = render(
    data["means3d"], data["scales"], data["quats"],
    data["opacities"], data["sh_coeffs"],
    view_matrix, width, height, fx, fy,
)
```

Low-level C++ functions also available: `project_gaussians_forward`, `rasterize_forward`, `compute_sh_forward`, `num_sh_bases`.

## Technical Notes

- `render.py` applies activations matching OpenSplat's `model.cpp`: `exp(scales)`, `normalize(quats)`, `sigmoid(opacities)`
- Projection matrix construction matches `model.cpp:projectionMatrix()` (OpenGL-style, znear=0.001, zfar=1000)
- The C++ `rasterize_forward` returns a `px2gid` raw pointer (for backward pass); the pybind wrapper immediately `delete[]`s it since we only need forward
- PLY loader handles variable SH degree (0–4); SH rest coefficients are stored interleaved per-channel in the PLY format
- License: AGPLv3 (inherited from OpenSplat)

## View matrix convention

The view matrix is a 4x4 world-to-camera transform following gsplat conventions: y and z axes are flipped from standard OpenGL. See `examples/render_ply.py` `look_at()` for a reference implementation.
