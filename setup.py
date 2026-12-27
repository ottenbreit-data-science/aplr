import setuptools, sys
from pathlib import Path
import pybind11

extra_compile_args = []
extra_link_args = []
if "darwin" in sys.platform:
    extra_compile_args.append("-O2")
    extra_compile_args.append("-stdlib=libc++")
    extra_compile_args.append("-Xpreprocessor")
    extra_compile_args.append("-std=c++17")
    extra_compile_args.append("-pthread")
    extra_link_args.append("-stdlib=libc++")
elif "win" in sys.platform:
    extra_compile_args.append("/O2")
    extra_compile_args.append("/std:c++17")
    # Without this, Python crashes if another package, such as pandas, has already loaded an older msvcp140.dll
    extra_compile_args.append("/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR")
elif "win" not in sys.platform:
    extra_compile_args.append("-O2")
    extra_compile_args.append("-std=c++17")
    extra_compile_args.append("-pthread")

sfc_module = setuptools.Extension(
    name="aplr_cpp",
    sources=["cpp/pythonbinding.cpp"],
    include_dirs=["cpp", "dependencies/eigen-3.4.0", pybind11.get_include()],
    language="c++",
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

setuptools.setup(
    name="aplr",
    version="10.29.0",
    description="Automatic Piecewise Linear Regression",
    ext_modules=[sfc_module],
    author="Mathias von Ottenbreit",
    author_email="ottenbreitdatascience@gmail.com",
    long_description="The documentation for Automatic Piecewise Linear Regression is available at [https://github.com/ottenbreit-data-science/aplr](https://github.com/ottenbreit-data-science/aplr).",
    long_description_content_type="text/markdown",
    packages=["aplr"],
    install_requires=["numpy>=1.11", "pandas>=1.0.0"],
    extras_require={
        "plots": ["matplotlib>=3.0"],
        "test": ["pytest", "scikit-learn"],
    },
    python_requires=">=3.8",
    classifiers=["License :: OSI Approved :: MIT License"],
    license="MIT",
    platforms=["Windows", "Linux", "MacOS"],
    url="https://github.com/ottenbreit-data-science/aplr",
)
