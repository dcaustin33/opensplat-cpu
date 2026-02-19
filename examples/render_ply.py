#!/usr/bin/env python3
"""Example: load a 3DGS PLY and render from a given camera pose."""

import argparse
import math
import torch
from opensplat_cpu import load_ply, render


def look_at(eye, target, up=None):
    """Build a 4x4 world-to-camera (view) matrix using OpenSplat/gsplat conventions.

    The gsplat convention expects:
      - R flips y and z (right-handed to gsplat's coordinate system)
      - viewmat = [R | t; 0 0 0 1] where R is transposed cam-to-world rotation
    """
    if up is None:
        up = torch.tensor([0.0, -1.0, 0.0])
    eye = torch.as_tensor(eye, dtype=torch.float32)
    target = torch.as_tensor(target, dtype=torch.float32)
    up = torch.as_tensor(up, dtype=torch.float32)

    forward = target - eye
    forward = forward / forward.norm()
    right = torch.cross(forward, up)
    right = right / right.norm()
    new_up = torch.cross(right, forward)

    # cam-to-world rotation (columns = right, up, -forward)
    R_c2w = torch.stack([right, new_up, -forward], dim=1)  # 3x3

    # Flip y and z to match gsplat convention
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    R_c2w = R_c2w @ flip

    # world-to-camera
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ eye

    view = torch.eye(4)
    view[:3, :3] = R_w2c
    view[:3, 3] = t_w2c
    return view


def main():
    parser = argparse.ArgumentParser(description="Render a 3DGS PLY file")
    parser.add_argument("ply", help="Path to input .ply file")
    parser.add_argument("-o", "--output", default="render.png", help="Output PNG path")
    parser.add_argument("-W", "--width", type=int, default=800)
    parser.add_argument("-H", "--height", type=int, default=600)
    parser.add_argument("--fx", type=float, default=None, help="Focal length x (default: width)")
    parser.add_argument("--fy", type=float, default=None, help="Focal length y (default: height)")
    parser.add_argument(
        "--eye",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 3.0],
        help="Camera position (x y z)",
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Look-at target (x y z)",
    )
    args = parser.parse_args()

    fx = args.fx if args.fx is not None else float(args.width)
    fy = args.fy if args.fy is not None else float(args.height)

    print(f"Loading {args.ply} ...")
    data = load_ply(args.ply)
    n = data["means3d"].shape[0]
    n_sh = data["sh_coeffs"].shape[1]
    print(f"  {n} Gaussians, {n_sh} SH bases")

    view_matrix = look_at(args.eye, args.target)
    print(f"Rendering {args.width}x{args.height} (fx={fx}, fy={fy}) ...")

    image, transmittances = render(
        data["means3d"],
        data["scales"],
        data["quats"],
        data["opacities"],
        data["sh_coeffs"],
        view_matrix,
        args.width,
        args.height,
        fx,
        fy,
    )

    # Save as PNG
    img_np = (image.clamp(0, 1) * 255).byte().numpy()
    try:
        from PIL import Image
        Image.fromarray(img_np).save(args.output)
        print(f"Saved {args.output}")
    except ImportError:
        print("Pillow not installed. Install with: pip install Pillow")
        print(f"Image tensor shape: {image.shape}, dtype: {image.dtype}")


if __name__ == "__main__":
    main()
