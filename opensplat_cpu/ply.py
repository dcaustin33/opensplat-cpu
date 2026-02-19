"""PLY file loader for 3D Gaussian Splatting models."""

import struct
import torch


def load_ply(path):
    """Load a 3DGS PLY file and return Gaussian parameters as tensors.

    Supports binary little-endian PLY files in the standard 3DGS / OpenSplat
    format with variable SH degree (0-4).

    Args:
        path: path to the .ply file.

    Returns:
        dict with keys:
            means3d:   (N, 3) float32 - Gaussian centres
            scales:    (N, 3) float32 - log-scales
            quats:     (N, 4) float32 - quaternions (wxyz)
            opacities: (N, 1) float32 - logit-opacities
            sh_coeffs: (N, K, 3) float32 - SH coefficients (K depends on degree)
    """
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii").strip()
            header_lines.append(line)
            if line == "end_header":
                break

        # Parse header
        n_vertices = 0
        properties = []
        for line in header_lines:
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
            elif line.startswith("property"):
                parts = line.split()
                prop_type = parts[1]
                prop_name = parts[2]
                properties.append((prop_name, prop_type))

        if n_vertices == 0:
            raise ValueError("No vertices found in PLY header")

        # Build struct format
        type_map = {
            "float": "f",
            "double": "d",
            "uchar": "B",
            "int": "i",
            "uint": "I",
            "short": "h",
            "ushort": "H",
        }
        fmt = "<"
        for _, ptype in properties:
            if ptype not in type_map:
                raise ValueError(f"Unsupported PLY property type: {ptype}")
            fmt += type_map[ptype]

        prop_names = [name for name, _ in properties]
        vertex_size = struct.calcsize(fmt)

        # Read all vertex data
        raw = f.read(n_vertices * vertex_size)
        if len(raw) != n_vertices * vertex_size:
            raise ValueError(
                f"Expected {n_vertices * vertex_size} bytes, got {len(raw)}"
            )

    # Parse into a list of tuples
    vertices = [struct.unpack_from(fmt, raw, i * vertex_size) for i in range(n_vertices)]

    # Build index map
    idx = {name: i for i, name in enumerate(prop_names)}

    # Extract fields
    means3d = torch.zeros((n_vertices, 3), dtype=torch.float32)
    means3d[:, 0] = torch.tensor([v[idx["x"]] for v in vertices], dtype=torch.float32)
    means3d[:, 1] = torch.tensor([v[idx["y"]] for v in vertices], dtype=torch.float32)
    means3d[:, 2] = torch.tensor([v[idx["z"]] for v in vertices], dtype=torch.float32)

    scales = torch.zeros((n_vertices, 3), dtype=torch.float32)
    scales[:, 0] = torch.tensor([v[idx["scale_0"]] for v in vertices], dtype=torch.float32)
    scales[:, 1] = torch.tensor([v[idx["scale_1"]] for v in vertices], dtype=torch.float32)
    scales[:, 2] = torch.tensor([v[idx["scale_2"]] for v in vertices], dtype=torch.float32)

    quats = torch.zeros((n_vertices, 4), dtype=torch.float32)
    quats[:, 0] = torch.tensor([v[idx["rot_0"]] for v in vertices], dtype=torch.float32)
    quats[:, 1] = torch.tensor([v[idx["rot_1"]] for v in vertices], dtype=torch.float32)
    quats[:, 2] = torch.tensor([v[idx["rot_2"]] for v in vertices], dtype=torch.float32)
    quats[:, 3] = torch.tensor([v[idx["rot_3"]] for v in vertices], dtype=torch.float32)

    opacities = torch.tensor(
        [v[idx["opacity"]] for v in vertices], dtype=torch.float32
    ).unsqueeze(-1)

    # Count SH coefficients: f_rest_0, f_rest_1, ... plus f_dc_0, f_dc_1, f_dc_2
    sh_rest_names = sorted(
        [n for n in prop_names if n.startswith("f_rest_")],
        key=lambda n: int(n.split("_")[-1]),
    )
    n_sh_rest = len(sh_rest_names)
    n_sh_total = (n_sh_rest + 3) // 3  # total SH coefficients per channel -> per basis
    # Actually: f_dc gives 1 basis (3 values), f_rest gives the remaining bases
    # Total bases = 1 + n_sh_rest // 3
    # But the standard format stores interleaved: all R, then all G, then all B for rest
    n_sh_bases = 1 + n_sh_rest // 3

    sh_coeffs = torch.zeros((n_vertices, n_sh_bases, 3), dtype=torch.float32)

    # DC component
    sh_coeffs[:, 0, 0] = torch.tensor([v[idx["f_dc_0"]] for v in vertices], dtype=torch.float32)
    sh_coeffs[:, 0, 1] = torch.tensor([v[idx["f_dc_1"]] for v in vertices], dtype=torch.float32)
    sh_coeffs[:, 0, 2] = torch.tensor([v[idx["f_dc_2"]] for v in vertices], dtype=torch.float32)

    # Rest components - stored as f_rest_0..f_rest_{n-1}
    # Layout: first n_rest_per_channel R values, then G, then B
    n_rest_per_channel = n_sh_rest // 3
    for ch in range(3):
        for k in range(n_rest_per_channel):
            rest_idx = ch * n_rest_per_channel + k
            rest_name = f"f_rest_{rest_idx}"
            if rest_name in idx:
                sh_coeffs[:, k + 1, ch] = torch.tensor(
                    [v[idx[rest_name]] for v in vertices], dtype=torch.float32
                )

    return {
        "means3d": means3d,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh_coeffs": sh_coeffs,
    }
