# References

Grouped by the part of the model they support (see [model.md](model.md)).

## Rad51 filament and pairing

*association, elongation, `koff1_adj`, `koff1_clip_nt`*

- Galletto et al. (2006). Direct observation of individual RecA filaments assembling on single DNA molecules. *Nature*.
- Hilario et al. (2009). Direct imaging of human Rad51 nucleoprotein dynamics on individual DNA molecules. *PNAS*.
- Forget & Kowalczykowski (2012). Single-molecule imaging of DNA pairing by RecA reveals a three-dimensional homology search. *Nature*.
- Qi et al. (2015). DNA sequence alignment by microhomology sampling during homologous recombination. *Cell*.
- Lee et al. (2015). Base triplet stepping by the Rad51/RecA family of recombinases. *Science*.

## Mismatches and divergence

*`mm_gap_rad51`, `reject_stringency_S`*

- Datta et al. (1996). Mitotic crossovers between diverged sequences are regulated by mismatch repair proteins in *S. cerevisiae*. *Mol Cell Biol*.
- Datta et al. (1997). Dual roles for DNA sequence identity and the mismatch repair system in the regulation of mitotic crossing-over in yeast. *PNAS*.
- Sugawara et al. (2004). Heteroduplex rejection during single-strand annealing requires Sgs1 helicase and mismatch repair proteins Msh2 and Msh6 but not Pms1. *PNAS*.
- Danilowicz et al. (2015). The poor homology stringency in the heteroduplex allows strand exchange to incorporate desirable mismatches without sacrificing recognition in vivo. *Nucleic Acids Res*.
- Anand et al. (2017). Rad51-mediated double-strand break repair and mismatch correction of divergent substrates. *Nature*.
- Choi et al. (2022). Repair of mismatched templates during Rad51-dependent break-induced replication. *PLoS Genet*.

## D-loop formation, length and fate

*`r_dloop`, `dloop_min_size`, `dloop_mean_spacing` (Rdh54), `r_off2`, `r_dext`, `joint_l_min`*

- Jinks-Robertson et al. (1993). Substrate length requirements for efficient mitotic recombination in *S. cerevisiae*. *Mol Cell Biol*.
- Fujitani et al. (1995). Dependence of frequency of homologous recombination on the homology length. *Genetics*.
- Petukhova et al. (2000). Promotion of Rad51-dependent D-loop formation by yeast recombination factor Rdh54/Tid1. *Genes Dev*.
- Ira & Haber (2002). Characterization of RAD51-independent break-induced replication that acts preferentially with short homologous sequences. *Mol Cell Biol*.
- Amitani et al. (2006). Visualization of Rad54, a chromatin remodeling protein, translocating on single DNA molecules. *Mol Cell*.
- Wright & Heyer (2014). Rad54 functions as a heteroduplex DNA pump modulated by its DNA substrates and Rad51 during D loop formation. *Mol Cell*.
- Danilowicz et al. (2017). ATP hydrolysis provides functions that promote rejection of pairings between different copies of long repeated sequences. *Nucleic Acids Res*.
- Piazza et al. (2017). Multi-invasions are recombination byproducts that induce chromosomal rearrangements. *Cell*.
- Wright et al. (2018). Homologous recombination and the repair of DNA double-strand breaks. *J Biol Chem*.
- Piazza et al. (2019). Dynamic processing of displacement loops during recombinational DNA repair. *Mol Cell*.
- Shah et al. (2020). Rdh54/Tid1 inhibits Rad51–Rad54-mediated D-loop formation and limits D-loop length. *eLife*.

## Mobility and nuclear context

*telegraph (`r_jump1_max`, `tau_open`, `r_jump2`), Hi-C*

- Miné-Hattab & Rothstein (2012). Increased chromosome mobility facilitates homology search during recombination. *Nat Cell Biol*.
- Agmon et al. (2013). Effect of nuclear architecture on the efficiency of double-strand break repair. *Nat Cell Biol*.
- Renkawitz et al. (2013). Monitoring homology search during DNA double-strand break repair in vivo. *Mol Cell*.
- Renkawitz et al. (2014). Mechanisms and principles of homology search during recombination. *Nat Rev Mol Cell Biol*.
- Hoang et al. (2010). Competitive repair by naturally dispersed repetitive DNA during non-allelic homologous recombination. *PLoS Genet*.
- Lee et al. (2016). Chromosome position determines the success of double-strand break repair. *PNAS*.
- Smith et al. (2018). Increased chromosomal mobility after DNA damage is controlled by interactions between the recombination machinery and the checkpoint. *Genes Dev*.
- Piazza et al. (2021). Cohesin regulates homology search during recombinational DNA repair. *Nat Cell Biol*.
- Liu et al. (2023). In vivo tracking of functionally tagged Rad51 unveils a robust strategy of homology search. *Nat Struct Mol Biol*.
- Dumont et al. (2024). Mechanism of homology search expansion during recombinational DNA break repair in *S. cerevisiae*. *Mol Cell*.

## Onset and resection

*`t_cut_tau`, `r_resec`*

- Fishman-Lobell et al. (1992). Two alternative pathways of double-strand break repair that are kinetically separable and independently modulated. *Mol Cell Biol*.
- Sugawara et al. (2003). In vivo roles of Rad52, Rad54, and Rad55 proteins in Rad51-mediated recombination. *Mol Cell*.
- Wolner et al. (2003). Recruitment of the recombinational repair machinery to a DNA double-strand break in yeast. *Mol Cell*.
- Mimitou & Symington (2008). Sae2, Exo1 and Sgs1 collaborate in DNA double-strand break processing. *Nature*.
- Zhu et al. (2008). Sgs1 helicase and two nucleases Dna2 and Exo1 resect DNA double-strand break ends. *Cell*.
- Cannavo & Cejka (2014). Sae2 promotes dsDNA endonuclease activity within Mre11–Rad50–Xrs2 to resect DNA breaks. *Nature*.

## Assays

*the measured DLC, DLE and 4C*

- Piazza et al. (2018). A proximity ligation-based method for quantitative measurement of D-loop extension in *S. cerevisiae*. *Methods Enzymol*.
- Piazza et al. (2019) and Dumont et al. (2024), above.

## Numerics and analysis

*time step, designs, importance, software*

- Gillespie (2001). Approximate accelerated stochastic simulation of chemically reacting systems. *J Chem Phys*.
- Tian & Burrage (2004). Binomial leap methods for simulating stochastic chemical kinetics. *J Chem Phys*.
- Sobol' (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Comput Math Math Phys*.
- Owen (1998). Scrambling Sobol' and Niederreiter–Xing points. *J Complex*.
- Breiman (2001). Random forests. *Mach Learn*.
- Pedregosa et al. (2011). Scikit-learn: machine learning in Python. *J Mach Learn Res*.
- Harris et al. (2020). Array programming with NumPy. *Nature*.
- Abdennur & Mirny (2020). Cooler: scalable storage for Hi-C data and other genomically labeled arrays. *Bioinformatics*.
