
![strip](img/logos/strip.png)

# COSMOHS : COmputational Stochastic MOdeling for Homology Search
**This is a computational framework of the process of homology search during recombinational repair of DNA double-strand break in the budding yeast _S. Cerevisiae_**

# ABOUT
Genome stability is crucial for cellular organisms, and homologous recombination (HR) plays a central role 
in DNA repair and replication. HR is the primary mechanism for accurately fixing double-strand breaks
(DSBs) in DNA. The intricate homology search process, guided by proteins like RAD51 and RAD54, 
helps locate matching sequences within the genome for repair. Unlike other repair pathways, 
HR ensures high-fidelity repair and preservation of genetic material. However, 
the detailed mechanisms governing HR dynamics and regulation are not fully understood. 
To address this, we introduce CoSMoHS, a computational framework that models and analyzes the 
stochastic dynamics of HR. CoSMoHS aims to enhance our understanding of factors involved 
in homology search and shed light on the complex dynamics of HR.

# Dependencies
The best to do is to install the conda environment given on this repo called `requirements.yml` with the following command : \
 `conda env create -f requirements.yml`

Libraries that are used in that model :
- numpy 
- pandas
- plotly
- biopython
- built-in : os, shutil, sys, typing, time

# Standards followed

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

MENDIBOURE Nicolas, cosmohs (2022), https://github.com/nmendiboure/dna_repair


## Credits :

**Genome mechanics team** 

DJEGHMOUM Yasmina \
DUMONT Agnès 	\
PIAZZA Aurele \
PIVETEAU Vinciane \
SAVOCCO Jérôme 

<div style="display: flex; flex-direction: row; align-items: center;">
  <p style="flex: 1;">We gratefully acknowledge support from the PSMN (Pôle Scientifique de Modélisation Numérique) of the ENS de Lyon for the computing resources</p>
  <img src="img/logos/psmn.png" alt="PSMN Logo" width="104" height="58">
</div>
