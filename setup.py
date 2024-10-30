#!/usr/bin/env python3
# -*-coding:Utf-8 -*
from importlib.metadata import version

# To install the package, run :"
# pip install -e ."


import setuptools
import codecs

from src.genomatch.common.version import __version__


CLASSIFIERS = [
    "Intended Audience :: Science/Research",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.11",
    "Topic :: Scientific/Engineering",
    "Topic :: Scientific/Engineering :: Bio-Informatics",
    "Topic :: Scientific/Engineering :: System-Biology",
    "Operating System :: Unix",
    "Operating System :: MacOS",
]

NAME = "genomatch"
MAJOR, MINOR, MAINTENANCE = __version__.split(".")
VERSION = "{}.{}.{}".format(MAJOR, MINOR, MAINTENANCE)

LICENSE = "GPLv3"
AUTHOR = "Nicolas Mendiboure"
AUTHOR_EMAIL = "nicolas.mendiboure@ens-lyon.fr"
URL = "https://github.com/nmendiboure/genomatch"

with codecs.open("README.md", encoding="utf-8") as f:
    LONG_DESCRIPTION = f.read()

with open("requirements.txt", "r") as f:
    REQUIREMENTS = f.read().splitlines()


setuptools.setup(
    name=NAME,
    version=VERSION,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    license=LICENSE,
    description="Stochastic and comprehensive framework to study homology search in DNA repair",
    long_description=LONG_DESCRIPTION,
    url=URL,
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    include_package_data=True,
    classifiers=CLASSIFIERS,
    python_requires='>=3.11',
    install_requires=REQUIREMENTS,
    entry_points={
        "console_scripts": [
            "genomatch=genomatch.main:main",
        ]
    },
    zip_safe=False,
)
