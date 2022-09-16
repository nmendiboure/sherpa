
**This is a computational framework of the process of homology search during recombinational repair of DNA double-strand break**

# ABOUT THIS REPO
This is a complete re-implementation in **python** of an existing code written in R language. The R code is in the `_R_scripts` folder.  The original code was started at UC Davis in 2017 and was picked up and improved in 2021 by myself during a master 1 internship. 

In an effort to re-use this code for my PhD in bioinformatics and modeling, I decided to re-write it in python 3. I'm more comfortable with this language and I'm convinced that this one will allow a better flexibility and ease of adding new features thanks to its numerous libraries. Moreover I plan to optimize it in term of performance in order to parallelize it on a computing cluster and launch several simulations at the same time. 

# ENVS
This code requires at least python 3.10. \
You had to install some libraries like *numpy, pandas, seaborn*, etc ... \
The best to do is to install the conda environment given on this repo called `modeling.yml` with the following command : \
 `conda env create -f modeling.yml`

# BRANCHES
**main** : To have a stable and functional code. \
**dev** : To get the latest improvements, features and fixes. \
**experimental** : unstable stuff.

To switch branch : \
`git checkout <branch>`.


Weekly the **experimental** branch is merged into the **dev** branch, and monthly the **dev** branch is merged with the main one. In the future release versions with tags will be available.

# Use
To run the simulation, run the script `main.py`. \
Within the `main.py` you will have to define a **Protocole** that contains all the parameters : \ 

1. mode : "bins" | "no_bins".
2. progressbar : if you want to display progress bars. TRUE | FALSE.
3. seed : seed for random draw. 
4. num_time_step : length of one simulation in time steps.
5. nb_cells : how many cells to simulate, replicates.
6. tethering : bindings allowed to occur per tethering.
7. sw : the genomic distance of the tethering effect (per side).
8. kon : binding probabilities for every binding try.
9. koff1 : dissociation probabilities for each bound particle.
10. koff2 :dissociation probabilities for each invaded fragment.
11. ke1 : extension probability for terminal D-loop.
12. ke2 : extension probability for internal D-loop.
13. nb_rad54 : number of RAD54 nucleo-proteins.
14. nb_rdh54 : number of RDH54 nucleo-proteins.

# Results
Results are stored in a `data` folder. The name of each experiment is the composition of the values of these parameters, *e.g.,* `600_100_0.8_0.4_0.05_5_500`. Plots, heatmap and other graphs are in the `data/plots` folder. 



`timeseries` : number et nature of bound as function of time for a single cell (one replicate). \

`population_timeseries` : aggregation of all timeseries, with a probability of detection similar as experimental *n vitro* results. \

`contact_bins` : number of contact made per genome bins during the whole simulation. 
