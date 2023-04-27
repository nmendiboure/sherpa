#!/usr/bin/env  python3
# -*-coding:Utf-8 -*

import setuptools
from Cython.Build import cythonize
import numpy as np

with open("README.md", "r") as fh:
    long_description = fh.read()

#   to compile : python3 setup.py build_ext --inplace
cython_extension = setuptools.Extension(
    'cosmohs.cython.utils',
    sources=['cosmohs/cython/utils.pyx'],
    include_dirs=[np.get_include()],
    extra_compile_args=['-O3', '-Wall'],
)

setuptools.setup(
    name="dna_repair",
    version="1.0.1",
    package_dir={"cosmohs": "cosmohs"},
    packages=setuptools.find_packages(where="cosmohs"),
    ext_modules=cythonize(cython_extension),
    zip_safe=False,
    install_requires=[
        'pandas', 'numpy', 'matplotlib', 'seaborn',
        'biopython', 'tqdm', 'plotly', 'cython',
    ],
    author="Nicolas Mendiboure",
    author_email="nicolas.mendiboure@ens-lyon.fr",
    description="A model that simulates the homology search step during "
                "homologous recombination of double strand break",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/neonicoo/dna_repair",
    classifiers=[
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Programming Language :: Python :: 3.10",
        "Operating System :: Linux : Ubuntu / Debian / Fedora",
    ],
)
