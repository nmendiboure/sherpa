
![strip](img/logos/strip.png)

Maintainer : MENDIBOURE Nicolas, PhD Student

# COSMOHS : COmputational Stochastic MOdeling for Homology Search
**This is a computational framework of the process of homology search during recombinational repair of DNA double-strand break in the budding yeast _S. Cerevisiae_**

# ABOUT THIS REPO
This is a complete re-implementation in **python** of an existing code written in *R* language.  
The original code was started at UC Davis in 2017 and was picked up and improved in 2021 by myself during a master 1 internship. 
The R code is no more available in this repository, browse first commit if you want it.

In an effort to re-use this code for my PhD in bioinformatics and modeling, I decided to re-write it in python 3. I'm more comfortable with this language and I'm convinced that this one will allow a better flexibility and ease of adding new features thanks to its numerous libraries. Moreover I plan to optimize it in term of performance in order to parallelize it on a computing cluster and launch several simulations at the same time. 

# ENVS
The best to do is to install the conda environment given on this repo called `requirements.yml` with the following command : \
 `conda env create -f requirements.yml`

Libraries that are used in that model :
- numpy 
- pandas
- plotly
- cython
- biopython
- built-in : os, shutil, sys, typing, time


# BRANCHES
**main** : To have a stable and functional code. \
**dev** : To get the latest improvements, features and fixes. \
**experimental** : unstable stuff, very new features, big refactoring.\

Weekly the **experimental** branch is merged into the **dev** branch, and monthly the **dev** branch is merged with the main one.\
Release versions with tags will be available later.

## Credits :

**Genome mechanics team** 

DJEGHMOUM Yasmina \
DUMONT Agnès 	\
PIAZZA Aurele \
PIVETEAU Vinciane \
SAVOCCO Jérôme 

<div style="display: flex; flex-direction: row; align-items: center;">
  <p style="flex: 1;">We gratefully acknowledge support from the PSMN (Pôle Scientifique de Modélisation Numérique) of the ENS de Lyon for the computing resources</p>
  <img src="img/logos/psmn.png" alt="PSMN Logo" width="96" height="53">
</div>
