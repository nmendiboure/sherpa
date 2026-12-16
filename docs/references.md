# References

From the thesis chapter (Mendiboure et al., *Mechanisms of homology search from multi-scale stochastic
simulations*), grouped by the part of the model they support.

## Pairing and stabilisation

*association, koff1*

- Qi et al. (2015). DNA sequence alignment by microhomology sampling during homologous recombination. *Cell*.
- Lee et al. (2015). Base triplet stepping by the Rad51/RecA family of recombinases. *Science*.
- Forget & Kowalczykowski (2012). Single-molecule imaging of DNA pairing by RecA reveals a three-dimensional homology search. *Nature*.

## Mismatches and divergence

*`mm_gap_rad51`, `s_mm`*

- Anand et al. (2017). Rad51-mediated double-strand break repair and mismatch correction of divergent substrates. *Nature*.
- Danilowicz et al. (2015). The poor homology stringency in the heteroduplex allows strand exchange to incorporate desirable mismatches without sacrificing recognition in vivo. *Nucleic Acids Res*.
- Datta et al. (1996). Mitotic crossovers between diverged sequences are regulated by mismatch repair proteins in *S. cerevisiae*. *Mol Cell Biol*.
- Datta et al. (1997). Dual roles for DNA sequence identity and the mismatch repair system in the regulation of mitotic crossing-over in yeast. *PNAS*.
- Sugawara et al. (2004). Heteroduplex rejection during single-strand annealing requires Sgs1 helicase and mismatch repair proteins Msh2 and Msh6 but not Pms1. *PNAS*.
- Choi et al. (2022). Repair of mismatched templates during Rad51-dependent break-induced replication. *PLoS Genet*.

## D-loop formation, length and fate

*`l_commit`, Rdh54, koff2, kdext, `k_stop`*

- Amitani et al. (2006). Visualization of Rad54, a chromatin remodeling protein, translocating on single DNA molecules. *Mol Cell*.
- Shah et al. (2020). Rdh54/Tid1 inhibits Rad51–Rad54-mediated D-loop formation and limits D-loop length. *eLife*.
- Danilowicz et al. (2017). ATP hydrolysis provides functions that promote rejection of pairings between different copies of long repeated sequences. *Nucleic Acids Res*.
- Piazza et al. (2019). Dynamic processing of displacement loops during recombinational DNA repair. *Mol Cell*.
- Piazza et al. (2017). Multi-invasions are recombination byproducts that induce chromosomal rearrangements. *Cell*.
- Wright et al. (2018). Homologous recombination and the repair of DNA double-strand breaks. *J Biol Chem*.
- Ira & Haber (2002). Characterization of RAD51-independent break-induced replication that acts preferentially with short homologous sequences. *Mol Cell Biol*.
- Jinks-Robertson et al. (1993). Substrate length requirements for efficient mitotic recombination in *S. cerevisiae*. *Mol Cell Biol*.
- Fujitani et al. (1995). Dependence of frequency of homologous recombination on the homology length. *Genetics*.
- Pâques & Haber (1997). Two pathways for removal of nonhomologous DNA ends during double-strand break repair in *Saccharomyces cerevisiae*. *Mol Cell Biol*.

## Mobility and nuclear context

*telegraph, Hi-C*

- Dumont et al. (2024). Mechanism of homology search expansion during recombinational DNA break repair in *S. cerevisiae*. *Mol Cell*.
- Piazza et al. (2021). Cohesin regulates homology search during recombinational DNA repair. *Nat Cell Biol*.
- Liu et al. (2023). In vivo tracking of functionally tagged Rad51 unveils a robust strategy of homology search. *Nat Struct Mol Biol*.
- Agmon et al. (2013). Effect of nuclear architecture on the efficiency of double-strand break repair. *Nat Cell Biol*.
- Renkawitz et al. (2013). Monitoring homology search during DNA double-strand break repair in vivo. *Mol Cell*.
- Lee et al. (2016). Chromosome position determines the success of double-strand break repair. *PNAS*.
- Hoang et al. (2010). Competitive repair by naturally dispersed repetitive DNA during non-allelic homologous recombination. *PLoS Genet*.

## Onset and resection

*`tau_cut`, `v_resec`*

- Zhu et al. (2008). Sgs1 helicase and two nucleases Dna2 and Exo1 resect DNA double-strand break ends. *Cell*.
- Fishman-Lobell et al. (1992). Two alternative pathways of double-strand break repair that are kinetically separable and independently modulated. *Mol Cell Biol*.
- Wolner et al. (2003). Recruitment of the recombinational repair machinery to a DNA double-strand break in yeast. *Mol Cell*.
- Sugawara et al. (2003). In vivo roles of Rad52, Rad54, and Rad55 proteins in Rad51-mediated recombination. *Mol Cell*.

## Assays

*calibration targets*

- Piazza et al. (2018). A proximity ligation-based method for quantitative measurement of D-loop extension in *S. cerevisiae*. *Methods Enzymol*.
- Piazza et al. (2019) and Dumont et al. (2024), above.

## Numerics and analysis

*time step, designs, importance, software*

- Gillespie (2001). Approximate accelerated stochastic simulation of chemically reacting systems. *J Chem Phys*.
- Tian & Burrage (2004). Binomial leap methods for simulating stochastic chemical kinetics. *J Chem Phys*.
- Sobol' (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Comput Math Math Phys*.
- Owen (1998). Scrambling Sobol' and Niederreiter–Xing points. *J Complex*.
- Owen (2003). Quasi-Monte Carlo sampling. *SIGGRAPH 2003 Course 44*.
- Breiman (2001). Random forests. *Mach Learn*.
- Pedregosa et al. (2011). Scikit-learn: machine learning in Python. *J Mach Learn Res*.
- Harris et al. (2020). Array programming with NumPy. *Nature*.
- Abdennur & Mirny (2020). Cooler: scalable storage for Hi-C data and other genomically labeled arrays. *Bioinformatics*.
- Matthey-Doret et al. (2020). hicstuff: simple library/pipeline to generate and handle Hi-C data.
- Mendiboure et al. (2026). ssHiCstuff: a package for the design and analysis of ssDNA-specific Hi-C experiments. *Bioinformatics*.
