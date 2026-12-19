import os
import numpy as np
from setuptools import Extension, find_packages, setup
from Cython.Build import cythonize

extra_compile_args = ["-O3", "-fopenmp"]
extra_link_args = ["-fopenmp"]

if os.environ.get("BMEL_NATIVE", "0") == "1":
    extra_compile_args.append("-march=native")

extensions = [
    Extension(
        "bmel._c_bme_dfree",
        ["src/bmel/_c_bme_dfree.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_lazy_dm",
        ["src/bmel/_c_lazy_dm.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_radius_r",
        ["src/bmel/_c_radius_r.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_bnni",
        ["src/bmel/_c_bnni.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
    Extension(
        "bmel._c_bspr",
        ["src/bmel/_c_bspr.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
]

setup(
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
        },
    ),
)
