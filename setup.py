from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    ext_modules=[
        CppExtension(
            name="opensplat_cpu._opensplat_cpu",
            sources=[
                "csrc/pybind_module.cpp",
                "csrc/gsplat_cpu.cpp",
            ],
            extra_compile_args=["-std=c++17", "-O3"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    packages=["opensplat_cpu"],
)
