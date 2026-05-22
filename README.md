
![strip](img/logos/strip.png)

# SHERPA : Stochastic Homology Exploration and Recognition Pathway Analysis

**A computational framework of the process of homology search during recombinational repair of DNA double-strand break in the budding yeast _S. Cerevisiae_**

# ABOUT
Genome stability is crucial for cellular organisms, and homologous recombination (HR) plays a central role 
in DNA repair and replication. HR is the primary mechanism for accurately fixing double-strand breaks
(DSBs) in DNA. The intricate homology search process, guided by proteins like RAD51 and RAD54, 
helps locate matching sequences within the genome for repair. Unlike other repair pathways, 
HR ensures high-fidelity repair and preservation of genetic material. However, 
the detailed mechanisms governing HR dynamics and regulation are not fully understood. 
To address this, we introduce ***sherpa***, a computational framework that models and analyzes the 
stochastic dynamics of HR. ***SHERPA*** aims to enhance our understanding of factors involved 
in homology search and shed light on the complex dynamics of HR.

# INSTALLATION
## Clone the repository
```bash
git clone https://github.com/nmendiboure/sherpa.git
```

## Conda - Mamba
We recommand you to use a conda or mamba (conda faster version) environment to install the dependencies. 
Please refer to either Miniconda3, Miniforge or Mambaforge for leightweight installation of conda and mamba.

To install *sherpa_env*:

```bash
cd sherpa
```

```bash
mamba env create -f environment.yml
```

```bash
mamba activate sherpa_env
```
You'll ne to install the package in editable mode with the following command : 

```bash
python -m build .
```

```bash
pip install -e .
```

# Features and remaining work:

- [x] Kmerization of the genome
- [x] Fast and performant way to de/serialize the kmerized genome
- [x] Homology search using the kmerized genome (weighted k-mer index for kon)
- [x] Parallelization of the homology search using MPI multi-cores
- [X] Individual and averaged statistics
- [x] Individual and aggregated trajectory and plots
- [ ] Add a test suite
- [ ] Add a documentation
- [ ] Add Dockerfile
- [ ] Add Singularity file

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
sherpa kmerize -g GENOME -s SSHIC -p PROBES... [-k KSIZE] [-b BINSIZE] [-F] [-o OUTPUT] [-t THREADS]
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
sherpa run -c path_to_yaml -g path_to_genome.fa -k path_to_kmerus.pkl -o path_to_output_dir -t 16
```


# MODEL SCOPE AND LIMITATIONS

SHERPA is a model of **homology search and strand invasion** — not a complete
HR pathway model. The following choices are explicit abstractions; readers
and reviewers should be aware of them.

### What is explicitly modelled

| Mechanism | Implementation |
|---|---|
| Rad51 nucleoprotein filament with 3-nt monomer footprint | `Filament.RAD51_SIZE_NT`, k-mer site spacing |
| Microhomology sampling on ssDNA | `Filament.kmer_sampling` weighted by `kmer_weights × viewpoint` (k-mer presence × Hi-C contact frequency) |
| Processive Rad51 extension | `Filament.extend_all_processively` (deterministic, `r_ext` nt/min) |
| Mismatch tolerance with gap-based rejection | `_extension_rad51`, parameter `mm_gap` |
| Rad54-driven D-loop formation (3'→5' roadblock model) | `Filament.dloop_formation`, `find_5_prime_roadblock` |
| Length-dependent D-loop stability | `_koff2_adj_table` (1/L scaling) |
| Cooperative fragment stabilisation | `_koff1_adj_table` (per-triplet exponential) |
| Exo1 long-range resection (post-MRX/Sae2 initial cut) | `Filament.advance_resection`, `r_resec` (default 67 nt/min ≈ 4 kb/h) |
| Presynaptic onset latency | `Simu._compute_gamma_properties` (gamma distribution) |
| Cis/trans filament mobility post-DSB | Two-state telegraph (`pcis_inf`, `tau_open`) |
| Recombination commitment | `Filament.recombine` (rate `r_recomb`) |

### What is NOT modelled (deliberate scope choices)

- **Rad52 mediator step** is lumped into the gamma onset latency.
- **Srs2 / Mph1 / other anti-recombinases** are not modelled; filament
  disruption (`koff1`) is purely a thermodynamic stability process.
- **Rad55-Rad57** and the BCDX2 paralog complex are absent.
- **Two-end engagement**: only one 3' ssDNA tail is simulated. This is
  appropriate for SDSA-like outcomes but does not model second-end capture,
  double Holliday junctions, or crossovers explicitly.
- **Intersegmental sampling** of multiple loci in 3D contact at once
  (Forget & Kowalczykowski 2012, in vitro) is approximated by the cis/trans
  telegraph rather than reproduced mechanistically.
- **Rad54 / Rdh54 placement** is static and pre-assigned with the gap
  method, not dynamically recruited during synapsis.
- **Meiosis-specific players** (Hop1, Mek1, Dmc1, ZMM, Mer3) — the model
  is calibrated against mitotic DSB data.
- **Replication-associated repair** (BIR, fork restart).

### Phenomenological choices that are *not* directly measured

- The per-triplet exponential decay form of `koff1_adj` (free shape parameter,
  calibrated). Qualitative cooperativity is documented; this specific functional
  form is a modelling choice.
- The 1/L scaling of `koff2` adjustment. Length-dependent D-loop stability is
  supported (Piazza et al. 2017; Wright et al. 2020) but the exact form is
  not measured.
- The `mm_gap = 4` heuristic for clustered-mismatch rejection. The ~3 bp
  resolution of Rad51 heteroduplex rejection (Qi et al. 2015) is in the
  same range and motivates the order of magnitude.

# REFERENCES

Primary literature anchoring the modelling choices. Each entry maps to one
or more code locations (see the inline citations in `src/sherpa/classes/`).

**Rad51 filament structure and microhomology sampling**
- Galletto R., Amitani I., Baskin R. J., Kowalczykowski S. C. (2006). *Direct
  observation of individual RecA filaments assembling on single DNA molecules*.
  Nature 443, 875–878. — 3 nt/monomer footprint.
- Hilario J., Amitani I., Baskin R. J., Kowalczykowski S. C. (2009). *Direct
  imaging of human Rad51 nucleoprotein dynamics on individual DNA molecules*.
  PNAS 106, 361–368.
- Qi Z., Redding S., Lee J. Y., Gibb B., Kwon Y., Niu H., Gaines W. A., Sung
  P., Greene E. C. (2015). *DNA sequence alignment by microhomology sampling
  during homologous recombination*. Cell 160, 856–869. — k=8 nt threshold for
  stable engagement; ~3 bp mismatch resolution.

**DSB resection kinetics**
- Zhu Z., Chung W.-H., Shim E. Y., Lee S. E., Ira G. (2008). *Sgs1 helicase
  and two nucleases Dna2 and Exo1 resect DNA double-strand break ends*.
  Cell 134, 981–994. — Exo1 ~4 kb/h.
- Mimitou E. P., Symington L. S. (2008). *Sae2, Exo1 and Sgs1 collaborate
  in DNA double-strand break processing*. Nature 455, 770–774.
- Cannavo E., Cejka P. (2014). *Sae2 promotes dsDNA endonuclease activity
  within Mre11–Rad50–Xrs2 to resect DNA breaks*. Nature 514, 122–125. —
  MRX/Sae2 initial cut (~50–300 nt).

**Rad54 / Rdh54 strand exchange motors**
- Wright W. D., Heyer W.-D. (2014). *Rad54 functions as a heteroduplex DNA
  loading enzyme in concert with Rad51*. Mol Cell 53, 420–432.
- Petukhova G., Sung P., Klein H. (2000). *Promotion of Rad51-dependent
  D-loop formation by yeast recombination factor Rdh54/Tid1*. Genes Dev
  14, 2206–2215.
- Crickard J. B., Kaniecki K., Kwon Y., Sung P., Greene E. C. (2018).
  *Spontaneous self-segregation of Rad51 and Dmc1 DNA recombinases within
  mixed recombinase filaments*. J Biol Chem 293, 4191–4200.

**D-loop dynamics and stability**
- Piazza A., Wright W. D., Heyer W.-D. (2017). *Multi-invasions are recombination
  byproducts that induce chromosomal rearrangements*. Cell 170, 760–773.
- Wright W. D., Shah S. S., Heyer W.-D. (2018). *Homologous recombination and
  the repair of DNA double-strand breaks*. J Biol Chem 293, 10524–10535.

**Homology search in 3D genome context**
- Renkawitz J., Lademann C. A., Jentsch S. (2014). *Mechanisms and principles
  of homology search during recombination*. Nat Rev Mol Cell Biol 15, 369–383.
- Agmon N., Liefshitz B., Zimmer C., Fabre E., Kupiec M. (2013). *Effect of
  nuclear architecture on the efficiency of double-strand break repair*. Nat
  Cell Biol 15, 694–699.
- Lee C.-S., Wang R. W., Chang H.-H., Capurso D., Segal M. R., Haber J. E.
  (2016). *Chromosome position determines the success of double-strand break
  repair*. PLoS Biol 14, e1002411.
- Forget A. L., Kowalczykowski S. C. (2012). *Single-molecule imaging of DNA
  pairing by RecA reveals a three-dimensional homology search*. Nature 482,
  423–427.

**Post-DSB chromatin mobility**
- Miné-Hattab J., Rothstein R. (2012). *Increased chromosome mobility
  facilitates homology search during recombination*. Nat Cell Biol 14,
  510–517.
- Smith M. J., Bryant E. E., Rothstein R. (2018). *Increased chromosomal
  mobility after DNA damage is controlled by interactions between the
  recombination machinery and the checkpoint*. Genes Dev 32, 1242–1251.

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

MENDIBOURE Nicolas, sherpa (2026), https://github.com/nmendiboure/sherpa


## Credits :

**Genome mechanics team** 

<div style="display: flex; flex-direction: row; align-items: center;">
  <p style="flex: 1;">We gratefully acknowledge support from the PSMN (Pôle Scientifique de Modélisation Numérique) of the ENS de Lyon for the computing resources</p>
  <img src="img/logos/psmn.png" alt="PSMN Logo" width="104" height="58">
</div>
