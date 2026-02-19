"""High-level render function that wraps the low-level CPU rasterizer."""

import math
import torch
from opensplat_cpu._opensplat_cpu import (
    project_gaussians_forward,
    rasterize_forward,
    compute_sh_forward,
    num_sh_bases,
)


def _projection_matrix(fx, fy, width, height, znear=0.001, zfar=1000.0):
    """Build an OpenGL-style projection matrix from focal lengths.

    Matches OpenSplat model.cpp projectionMatrix().
    """
    fov_x = 2.0 * math.atan(width / (2.0 * fx))
    fov_y = 2.0 * math.atan(height / (2.0 * fy))

    t = znear * math.tan(0.5 * fov_y)
    b = -t
    r = znear * math.tan(0.5 * fov_x)
    l = -r

    return torch.tensor(
        [
            [2.0 * znear / (r - l), 0.0, (r + l) / (r - l), 0.0],
            [0.0, 2.0 * znear / (t - b), (t + b) / (t - b), 0.0],
            [0.0, 0.0, (zfar + znear) / (zfar - znear), -1.0 * zfar * znear / (zfar - znear)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )


def render(
    means3d,
    scales,
    quats,
    opacities,
    sh_coeffs,
    view_matrix,
    width,
    height,
    fx,
    fy,
    cx=None,
    cy=None,
    glob_scale=1.0,
    background=None,
    clip_thresh=0.01,
    sh_degree=None,
):
    """Render Gaussians to an image using the CPU rasterizer.

    Args:
        means3d: (N, 3) Gaussian centres in world space.
        scales: (N, 3) log-scales (will be exp'd).
        quats: (N, 4) quaternions (will be normalized).
        opacities: (N,) or (N, 1) logit-opacities (will be sigmoided).
        sh_coeffs: (N, K, 3) spherical harmonic coefficients.
        view_matrix: (4, 4) world-to-camera transform.
        width: image width in pixels.
        height: image height in pixels.
        fx: focal length x.
        fy: focal length y.
        cx: principal point x (default: width / 2).
        cy: principal point y (default: height / 2).
        glob_scale: global scale multiplier (default 1.0).
        background: (3,) background color (default black).
        clip_thresh: near plane clip threshold.
        sh_degree: SH degree to evaluate (default: inferred from sh_coeffs).

    Returns:
        image: (H, W, 3) rendered RGB image, values in [0, 1].
        transmittances: (H, W) per-pixel remaining transmittance.
    """
    if cx is None:
        cx = width / 2.0
    if cy is None:
        cy = height / 2.0
    if background is None:
        background = torch.zeros(3, dtype=torch.float32)

    n = means3d.shape[0]

    # Activations (matching OpenSplat model.cpp)
    activated_scales = torch.exp(scales)
    normalized_quats = quats / quats.norm(dim=-1, keepdim=True)
    activated_opacities = torch.sigmoid(opacities.squeeze(-1))  # (N,)

    # Infer SH degree from coefficient count
    num_coeffs = sh_coeffs.shape[1]
    if sh_degree is None:
        if num_coeffs >= 25:
            sh_degree = 4
        elif num_coeffs >= 16:
            sh_degree = 3
        elif num_coeffs >= 9:
            sh_degree = 2
        elif num_coeffs >= 4:
            sh_degree = 1
        else:
            sh_degree = 0

    # Build projection matrix
    proj_mat = _projection_matrix(fx, fy, width, height)
    full_proj = proj_mat @ view_matrix

    # Project Gaussians
    xys, radii, conics, cov2d, cam_depths = project_gaussians_forward(
        n,
        means3d.contiguous(),
        activated_scales.contiguous(),
        glob_scale,
        normalized_quats.contiguous(),
        view_matrix.contiguous(),
        full_proj.contiguous(),
        fx,
        fy,
        cx,
        cy,
        height,
        width,
        clip_thresh,
    )

    # Compute view directions for SH evaluation
    camera_pos = torch.linalg.inv(view_matrix)[:3, 3]  # world-space camera position
    view_dirs = means3d - camera_pos.unsqueeze(0)  # (N, 3)
    view_dirs = view_dirs / view_dirs.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    # Evaluate SH -> RGB colours per Gaussian
    colors = compute_sh_forward(n, sh_degree, sh_degree, view_dirs.contiguous(), sh_coeffs.contiguous())
    colors = torch.clamp(colors + 0.5, 0.0, 1.0)  # SH offset & clamp

    # Rasterize
    image, transmittances = rasterize_forward(
        width,
        height,
        xys.contiguous(),
        conics.contiguous(),
        colors.contiguous(),
        activated_opacities.contiguous(),
        background.contiguous(),
        cov2d.contiguous(),
        cam_depths.contiguous(),
    )

    return image, transmittances
