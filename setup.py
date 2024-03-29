#!/usr/bin/env python3
# -*-coding:Utf-8 -*

# To install the package, run :"
# pip install -e ."

import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="genomatch",
    version="2.0",
    author="Nicolas Mendiboure",
    author_email="nicolas.mendiboure@ens-lyon.fr",
    description="A model that simulates the homology search step during "
                "homologous recombination of double strand break",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/nmendiboure/dna_repair",
    package_dir={"": "."},
    packages=setuptools.find_packages(where="."),
    install_requires=[
        'pandas', 'numpy', 'matplotlib', 'seaborn',
        'biopython', 'tqdm', 'plotly'
    ],
    classifiers=[
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Programming Language :: Python :: 3.10",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.10',
    zip_safe=False,
)
