// Python bindings for OpenSplat CPU rasterizer
// Licensed under the AGPLv3

#include <torch/extension.h>
#include "bindings.h"

namespace py = pybind11;

// Wrapper for rasterize_forward that handles the px2gid raw pointer
// (only needed for backward pass / training, so we delete it immediately)
std::tuple<torch::Tensor, torch::Tensor>
rasterize_forward_wrapper(
    int width,
    int height,
    const torch::Tensor &xys,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const torch::Tensor &background,
    const torch::Tensor &cov2d,
    const torch::Tensor &camDepths
) {
    auto [outImg, finalTs, px2gid] = rasterize_forward_tensor_cpu(
        width, height, xys, conics, colors, opacities, background, cov2d, camDepths
    );
    // px2gid is only needed for backward pass; free it immediately
    delete[] px2gid;
    return std::make_tuple(outImg, finalTs);
}

PYBIND11_MODULE(_opensplat_cpu, m) {
    m.doc() = "OpenSplat CPU Gaussian Splatting rasterizer";

    m.def("project_gaussians_forward", &project_gaussians_forward_tensor_cpu,
        "Project 3D Gaussians to 2D (forward only, CPU)",
        py::arg("num_points"),
        py::arg("means3d"),
        py::arg("scales"),
        py::arg("glob_scale"),
        py::arg("quats"),
        py::arg("viewmat"),
        py::arg("projmat"),
        py::arg("fx"),
        py::arg("fy"),
        py::arg("cx"),
        py::arg("cy"),
        py::arg("img_height"),
        py::arg("img_width"),
        py::arg("clip_thresh")
    );

    m.def("rasterize_forward", &rasterize_forward_wrapper,
        "Rasterize projected Gaussians to an image (forward only, CPU)",
        py::arg("width"),
        py::arg("height"),
        py::arg("xys"),
        py::arg("conics"),
        py::arg("colors"),
        py::arg("opacities"),
        py::arg("background"),
        py::arg("cov2d"),
        py::arg("cam_depths")
    );

    m.def("compute_sh_forward", &compute_sh_forward_tensor_cpu,
        "Evaluate spherical harmonics (forward only, CPU)",
        py::arg("num_points"),
        py::arg("degree"),
        py::arg("degrees_to_use"),
        py::arg("viewdirs"),
        py::arg("coeffs")
    );

    m.def("num_sh_bases", &numShBases,
        "Return number of SH basis functions for a given degree",
        py::arg("degree")
    );
}
