
**This is a computational framework of the process of homology search during recombinational repair of DNA double-strand break**

# ABOUT THIS REPO
This is a complete re-implementation in **python** of an existing code written in *R* language.  
The original code was started at UC Davis in 2017 and was picked up and improved in 2021 by myself during a master 1 internship. 
The R code is no more available in this repository, if you want it, browse file of my first commits on `main`.

In an effort to re-use this code for my PhD in bioinformatics and modeling, I decided to re-write it in python 3. I'm more comfortable with this language and I'm convinced that this one will allow a better flexibility and ease of adding new features thanks to its numerous libraries. Moreover I plan to optimize it in term of performance in order to parallelize it on a computing cluster and launch several simulations at the same time. 

# ENVS
This code requires at least **Python 3.10**. \
You had to install some libraries like *numpy, pandas, seaborn, biopython*, etc ... \
The best to do is to install the conda environment given on this repo called `modeling.yml` with the following command : \
 `conda env create -f modeling.yml`

# BRANCHES
**main** : To have a stable and functional code. \
**dev** : To get the latest improvements, features and fixes. \
**experimental** : unstable stuff, very new features, big refactoring.\

To have a functional code, please use the `main` branch, use a tag. If you want last patches and novelties,
 go with `dev`. \

If you are a collaborator of this project and want to contribute and modify the code, please create your own branch with an evident name.

To switch branch : \
`git checkout <branch>`.


Weekly the **experimental** branch is merged into the **dev** branch, and monthly the **dev** branch is merged with the main one.\
Release versions with tags will be available.

# Use
To run the simulation, run the script `main.py`. \
Within the `main.py` you will have to define a **Protocole** that contains all the parameters : \ 

1. mode : "bins" | "no_bins".
2. progressbar : if you want to display progress bars. TRUE | FALSE.
3. seed : seed for random draw. 
4. num_time_step : length of one simulation in time steps.
5. nb_cells : how many cells to simulate, replicates.
6. kon : binding probabilities for every binding try.
7. koff1 : dissociation probabilities for each bound particle.
8. koff2 :dissociation probabilities for each invaded fragment.
9. ke1 : extension probability for terminal D-loop.
10. ke2 : extension probability for internal D-loop.
11. nb_rad54 : number of RAD54 nucleo-proteins.
12. nb_rdh54 : number of RDH54 nucleo-proteins.
13. mismatches : number of mismatches allowed
14. crosslink_density : number of nts we need to associate with in vitro data

# Results
Results are stored in a `data` folder. \
The name of each experiment is the timestamp of the running script .Plots, heatmap and other graphs are in the `data/plots` folder. 


`timeseries` : number et nature of bound as function of time for a single cell (one replicate). \

`population_timeseries` : aggregation of all timeseries, with a probability of detection similar as experimental *n vitro* results. \

`contact_bins` : number of contact made per genome bins during the whole simulation. 
