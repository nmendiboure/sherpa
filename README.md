
![strip](img/logos/strip.png)

# GENOMATCH : Stochastic Homology Search model for homolgous recombination

**A computational framework of the process of homology search during recombinational repair of DNA double-strand break in the budding yeast _S. Cerevisiae_**

# ABOUT
Genome stability is crucial for cellular organisms, and homologous recombination (HR) plays a central role 
in DNA repair and replication. HR is the primary mechanism for accurately fixing double-strand breaks
(DSBs) in DNA. The intricate homology search process, guided by proteins like RAD51 and RAD54, 
helps locate matching sequences within the genome for repair. Unlike other repair pathways, 
HR ensures high-fidelity repair and preservation of genetic material. However, 
the detailed mechanisms governing HR dynamics and regulation are not fully understood. 
To address this, we introduce ***genomatch***, a computational framework that models and analyzes the 
stochastic dynamics of HR. ***Genomatch*** aims to enhance our understanding of factors involved 
in homology search and shed light on the complex dynamics of HR.

# INSTALLATION
## Clone the repository
```bash
git clone https://github.com/nmendiboure/genomatch.git
```

## Conda - Mamba
We recommand you to use a conda or mamba (conda faster version) environment to install the dependencies. 
Please refer to either Miniconda3, Miniforge or Mambaforge for leightweight installation of conda and mamba.

To install *genomatch_env*:

```bash
cd genomatch
```

```bash
mamba env create -f environment.yml
```

```bash
mamba activate genomatch_env
```
You'll ne to install the package in editable mode with the following command : 

```bash
pip install -e .
```

## DOCKER

You can also use the docker image to run the code. 
Git clone the repository, cd into the directory and run the following command:

```bash
docker build -t genomatch .
```

N.B. : You need to replace the path_to_data with the path to your data directory to be mounted in the docker container.

Then you can run the docker image with the following command:

```bash
docker run -it -v /path_to_data/:/opt/genomatch/data genomatch 
```

# SINGULARITY

To build :
```bash
singularity build genomatch_ubuntu22.sif Singularity
```

To run :
```bash
singularity shell -B /path_to_data/:/opt/genomatch/data genomatch_ubuntu22.sif
```

# SLURM

Basic slurm scripts for HPC Cluster are provided in the slurm directory.


# USAGE

## Command line

### Run the kmerization of the genome

Kmerization is a crucial step of memoization of the genome in short tracks called k-mers. 
It allows to store the kmerized genome in a binary file that will be used for the homology search like 
a cache file.

In brief, the kmerization of the genome is the process of breaking the genome into small pieces of size k, by 
default 8-mers, so 4**8 = 65536 possible k-mers. For each of them we account every position in the genome where
the k-mer is found. We record it by bin (resolution of the genome) and by strand (forward or reverse).
It'll give us a distribution of the k-mers occurences in the genome we will then merge with the SSHIC data : contacts made
by the ssDNA nucleo-protein filament RAD51 on the genome.

```bash
genomatch kmerize -g GENOME -s SSHIC -p PROBES... [-k KSIZE] [-b BINSIZE] [-F] [-o OUTPUT] [-t THREADS]
```

### Run the homology search

You first need to fill a configuration file with the parameters of the homology search. 

```
Run the main homology search process simulation using the k-mers index generated.

Usage:
    run -c CONFIG [-b BASEDIR] [-g GENOME] [-k KMERUS] [-o OUTPUT] [-t THREADS]

Arguments:

    -c CONFIG, --config CONFIG              Path to YAML configuration input file.
    
    -g GENOME, --genome GENOME              Path to the genome file [default: None]

    -k KMERUS, --kmerus KMERUS              Path to the kmerus file [default: None]

    -o OUTPUT, --output OUTPUT              Path to the output directory [default: None]

Options:

    -t THREADS, --threads THREADS           Number of threads to use [default: 1]
```

Example : 

```bash
genomatch run -c path_to_yaml -g path_to_genome.fa -k path_to_kmerus.pkl -o path_to_output_dir -t 16
```


# STANDARDS FOLLOWED

The overall code is structured according to the FAIR-BioRS guidelines using 
[FAIRshare](https://github.com/fairdataihub/FAIRshare). 

The Python code follows the [PEP-8](https://peps.python.org/pep-0008/) style guide. 
The documentation follows the [Numpy/Scipy](https://numpydoc.readthedocs.io/en/latest/format.html) docstring style guide.


# License

This work is licensed under
[AGPLv3](https://www.gnu.org/licenses/agpl-3.0.en.html). See [LICENSE](LICENSE) for more information.

## Feedback and contribution

**main** : Stable and functional code. \
**dev** : Latest improvements and fixes. \
**experimental** : unstable stuff, new features, big code refactoring.

You can also use the tags in the [TAGs](https://github.com/nmendiboure/dna_repair/tags) section

Regularly **experimental** branch is merged into the **dev** branch, and then the **dev** branch is merged with the 
**main** when code is tested and stable.

## How to cite

MENDIBOURE Nicolas, genomatch (2024), https://github.com/nmendiboure/genomatch


## Credits :

**Genome mechanics team** 

<div style="display: flex; flex-direction: row; align-items: center;">
  <p style="flex: 1;">We gratefully acknowledge support from the PSMN (Pôle Scientifique de Modélisation Numérique) of the ENS de Lyon for the computing resources</p>
  <img src="img/logos/psmn.png" alt="PSMN Logo" width="104" height="58">
</div>
