# Architecture du code : arborescence, découpage, parallélisme

Note de travail du 12 décembre 2026. Elle répond à quatre questions : faut-il garder `main.py`,
comment découper les gros fichiers, la règle « une classe, un fichier » est-elle la bonne, et
faut-il garder MPI. La réorganisation décrite en partie 2 est faite (non commitée). Le passage de
MPI à `concurrent.futures` (partie 4) est mesuré sur un prototype, pas encore intégré.

## 1. Réponses courtes

**`main.py` n'est plus nécessaire.** Il ne faisait que construire le parseur. Le parseur vit
désormais dans `cli/__init__.py`, et deux points d'entrée y mènent :
- `sherpa run ...` : la commande installée par `pip install -e .` ;
- `python -m sherpa run ...` : via `sherpa/__main__.py`.

Les scripts `bash/` appelaient `python3 $MAINPY run` avec un chemin codé en dur. Ce chemin n'a
jamais choisi le code exécuté : `main.py` importait de toute façon le `sherpa` installé dans
l'environnement. Ils appellent maintenant `python3 -m sherpa run`, et les variables `MAINPY` ont
disparu.

**`commands.py` devient le paquet `cli/`**, découpé par thème :
- `simulate.py` : kmerize, run, profile ;
- `records.py` : aggregate, compress, extract, merge ;
- `analyse.py` : importance, calibrate, compare, combine ;
- `base.py` : ce qu'elles partagent.

`commands.py` contenait aussi la construction du plan d'expérience (`create_dataset`, Sobol) et la
préparation d'un run (`prepare_simulation_data`). Ce n'est pas de la ligne de commande : ces
fonctions sont parties dans `design.py` et `run/prepare.py`.

**`utils.py` disparaît.** Un module `utils` attire tout ce qu'on ne sait pas où ranger. Il
mélangeait les uid, les paramètres catégoriels, les crosslinks, les archives, la fusion des
batches, la police des figures et le communicateur MPI. Chaque morceau est parti là où il sert :
- `design.py` : uid, graines, paramètres catégoriels et logarithmiques ;
- `model/kinetics.py` : crosslinks ;
- `records/archive.py` : archives ;
- `records/merge.py` : fusion des batches ;
- `records/layout.py` : rangement d'un batch sur disque ;
- `plots/style.py` : police et couleurs.

**`plot.py` devient `plots/`** :
- `cell.py` : trajectoires, occupation ;
- `simulation.py` : figures agrégées d'un jeu de paramètres ;
- `hic.py` : carte Hi-C ;
- `style.py` : police, couleurs, backend Agg, réglés à un seul endroit.

**« Une classe, un fichier » n'est pas la bonne règle ; « un module, un concept » l'est.** Un
lecteur cherche un concept (le génome, les D-loops, l'archivage), pas un type d'objet. Concrètement :
- **Grosse classe** : elle garde son fichier, comme `Filament`.
- **Petites classes d'un même concept** : elles partagent un fichier, par exemple `Genome` et
  `Donor` dans `model/genome.py`.
- **Fonctions** : elles sont rangées par rôle, comme les classes. Ne pas être une classe n'est pas
  un critère de rangement, et c'est ce qui faisait grossir `utils.py` et `commands.py`.

Ordre de grandeur visé : 200 à 800 lignes par module. Au-delà, il faut une raison.

**Fragments, D-loops, donneurs et génome dans un seul fichier : non. Deux fichiers : oui.** Ce
sont deux concepts :
- **Ce que la cellule contient** : le génome et ses donneurs, dans `model/genome.py` (300 lignes).
- **Ce que le filament forme sur ce génome** : fragments et D-loops, dans `model/joints.py`
  (170 lignes).

Pour la même raison, `Occupancy` (38 lignes) a rejoint `Tracker` dans `model/tracker.py` : c'est
un enregistrement de la cellule.

**`orchestrator` est un bon nom, à condition d'être bien rangé.** Il y en avait deux, au même
niveau. Ils sont maintenant `run/orchestrator.py` (les cellules d'un run) et
`analysis/pipeline/orchestrator.py` (les étapes d'une analyse) : le paquet suffit à les distinguer.

**Imports : absolus, avec un alias stable par module, et dans un seul sens.**
- **Forme** : `import sherpa.model.genome as gn`, comme le code le faisait déjà. Les alias sont les
  mêmes partout : `gn`, `jt`, `fl`, `kn`, `tr`, `sm`, `ag`, `km`, `orc`.
- **Sens** : `cli` dépend de tout, et rien ne dépend de `cli`. `run` dépend de `model`, `records`
  et `plots`. `analysis` ne lit que `design`, `records`, `model.kinetics` et `plots.style`.
- **Pas de cycle.** Le seul cycle apparu au découpage (archive ↔ merge) a été cassé en sortant ce
  qu'ils partagent dans `records/layout.py`.

## 2. Arborescence mise en place

```
src/sherpa/
  __init__.py        __version__, et la carte ci-dessous
  __main__.py        python -m sherpa
  cli/               la commande `sherpa`
    __init__.py        parseur, COMMANDS, main()
    base.py            HelpFormatter, AbstractCommand, codes de sortie
    simulate.py        kmerize, run, profile
    records.py         aggregate, compress, extract, merge
    analyse.py         importance, calibrate, compare, combine
  design.py          les jeux de paramètres d'une étude (séquentiel, factoriel, QMC), uid, graines
  kmerization.py     le kmerus : index des k-mers d'un génome joint à sa carte Hi-C
  model/             une cellule
    genome.py          Genome, Donor
    joints.py          Fragment, Dloop
    filament.py        Filament
    indexset.py        IndexedSet
    kinetics.py        TimeGrid, crosslinks
    simulation.py      Simu : une cellule du début à la fin
    tracker.py         Tracker, Occupancy : ce qu'une cellule enregistre
  run/               une étude
    prepare.py         paramètres, génome, kmerus, filament, donneurs avant la première cellule
    orchestrator.py    distribution des cellules et des simulations
  records/           ce qu'une simulation laisse sur disque
    aggregate.py       agrégation des cellules d'une simulation
    position.py        contacts Hi-C selon la position
    layout.py          <uid>/, <uid>.tar, shards et parts : où sont les simulations d'un batch
    archive.py         compress, extract, rmtree
    merge.py           fusion de plusieurs batches
  plots/             figures d'une cellule ou d'une simulation
  analysis/          analyses d'un batch (inchangé, voir partie 3)
```

**Vérifications, toutes passées :**
- **Tests** : la suite passe dans `sherpa_env` et `sherpa_env_next` (122 tests), golden et runs
  sous `mpiexec` compris.
- **Imports** : chaque module s'importe sans erreur, et ruff ne trouve aucun nom indéfini.
- **Chaîne complète comparée à l'ancien code** sur le génome S288c-Lys2 réel, kmerus à 5 kb :
  kmerize, run sous MPI avec `-A -C`, extract, merge, calibrate, importance `--explain`, compare,
  combine.
  - Le kmerus et les 543 fichiers d'enregistrements sont identiques octet par octet.
  - Les tables sont identiques, ou égales à 10⁻¹² près.
  - Les 52 figures donnent le même rendu au pixel près.
  - Seul l'ordre des lignes de `completed_datasets.tsv` change. Il dépend de l'ordre de fin des
    rangs MPI et changeait déjà d'un run à l'autre.

**Points d'attention :**
- **Réinstallation** : relancer `pip install -e .` après la fusion. Le point d'entrée devient
  `sherpa.cli:main`, et `sherpa` est maintenant un paquet normal, plus un namespace.
- **Clusters** : les copies du code sur les clusters doivent être installées par `pip install -e`
  pour que `python3 -m sherpa` les trouve. C'était déjà nécessaire pour `$MAINPY`.

## 3. Ce qui reste trop gros (proposé, pas fait)

| Fichier | Lignes | Proposition |
|---|---|---|
| `model/filament.py` | 1693 | Sortir la tenue des sites ouverts dans une classe `SiteMap` (`model/sites.py`, environ 150 lignes) : `_block_interval`, `_release_interval`, `update_open_sites_*`, `_resection_lock`, `_get_blocked_interval`. Sortir aussi la table des paires k-mer × génome (`bind_donors`, `_build_pair_table`, `_rebuild_bin_cdf`). Le reste, environ 1200 lignes, est la cinétique du filament et doit rester d'un bloc. Le golden protège ce changement ; il faudra vérifier la vitesse. |
| `plots/simulation.py` | 1545 | Une famille de figures par module : courbes (DLC, fraction bp, 4C), événements (ECDF, périodes), bins (heatmap, histogrammes), donneurs (ratios). |
| `analysis/pipeline/stages.py` | 1258 | Un module par étape dans `stages/` : importance, fit, noisefloor, jointfit, posterior, figures. |
| `Simu._run`, `Tracker.summarize` | 268, 302 | Méthodes trop longues pour être relues d'un coup : les découper en étapes nommées. Ce n'est pas un problème de fichier. |
| `analysis/sweep/<étude>/` | — | Ces dossiers ont des tirets dans leur nom, donc on ne peut pas les importer. Ce sont des scripts de figures d'article : leur place est dans un `studies/` hors du paquet. |

## 4. MPI ou `concurrent.futures`

### Ce que fait MPI ici

Le rang 0 construit le génome, le filament et le plan, puis les envoie aux autres rangs avec
`bcast`. Deux schémas maître/ouvriers écrits à la main se partagent ensuite le travail :
- `-P cells` : les cellules d'une simulation, une simulation après l'autre ;
- `-P datasets` : des simulations entières.

Les scripts de production n'utilisent qu'**un seul nœud par job** (shards QMC et parts
factorielles en tableaux Slurm). Seuls d'anciens scripts demandent `--nodes=2`. MPI ne sert donc
qu'à lancer des processus sur une machine, ce que Python fait seul.

### Prototype

Le prototype remplace la boucle de l'orchestrateur par un `ProcessPoolExecutor` en mode fork :
- **Une seule file** de tâches `(simulation, cellule)`. Il n'y a plus de choix `-P` à faire.
- **Paramètres liés à la demande** : chaque processus ne lie le filament aux paramètres d'une
  simulation que lorsqu'il change de simulation.
- **Agrégation dans le pool** : quand la dernière cellule d'une simulation se termine, son
  agrégation part dans le pool, comme une tâche de plus.

Le génome, le kmerus et le filament sont construits une fois avant le fork. Les processus les
partagent en copie-sur-écriture, au lieu d'en recevoir chacun une copie par `bcast`.

Mesures sur le vrai génome (S288c-Lys2, 5 kb), cette machine (14 cœurs physiques, 20 threads) :

| Cas | MPI | Pool | Mémoire réelle (PSS) MPI → pool |
|---|---|---|---|
| 9 simulations × 40 cellules, 9 travailleurs | 43,8 s | 28,8 s | 5,5 → 3,3 Go |
| 1 simulation × 280 cellules, 14 travailleurs | 24,3 s | 14,5 s | 4,9 → 1,5 Go |

**Sorties identiques.** Les 81 fichiers agrégés sont identiques octet par octet entre MPI et le
pool. La graine d'une cellule ne dépend que de `(seed_zero, uid, cellule)`, jamais du processus
qui la calcule. Rien ne change donc pour les shards QMC, le curseur Sobol ou `-E`.

**D'où vient le gain :**
- **Équilibrage** : une file unique répartit la charge mieux qu'une simulation entière par rang.
- **Agrégation** : elle se chevauche avec le calcul des autres cellules.
- **Attente active de MPI** : pendant que le rang 0 agrège, les 14 autres rangs attendent dans un
  `bcast` en tournant à 100 % de CPU chacun (mesuré avec `top`). Ils ralentissent le seul
  processus qui travaille.
- **Mémoire** : avec le pool, un travailleur coûte environ 0,1 Go de plus quand toutes les
  cellules ont les mêmes paramètres, et environ 0,35 Go quand elles changent de simulation. Avec
  MPI, la documentation annonce 1 Go par rang. Un nœud de 52 cœurs ne demanderait plus 150 Go mais
  une vingtaine.

**Hyperthreading et épinglage**, sur 1120 cellules :

| Configuration | Temps |
|---|---|
| 14 travailleurs, sans épinglage | 33,8 s |
| 14 travailleurs épinglés un par cœur physique | 33,7 s |
| 20 travailleurs (hyperthreading en plus) | 42,3 s |

L'hyperthreading **ralentit** ce code de 25 % : il fait beaucoup d'accès mémoire aléatoires dans le
kmerus, et deux threads sur un même cœur se gênent. L'épinglage n'apporte rien, le noyau Linux
répartit déjà bien les processus. Par défaut, il faut donc un travailleur par cœur physique.

### Proposition

- **Options de `sherpa run`** :
  - `--workers N` : par défaut, le nombre de cœurs physiques que le processus a le droit
    d'utiliser, lu dans `os.sched_getaffinity` et `/sys/.../thread_siblings_list`.
  - `--hyperthreads` : utiliser tous les threads logiques.
  - `-P` disparaît.
- **Sur un cluster** : `#SBATCH --ntasks=1 --cpus-per-task=52 --hint=nomultithread`, sans
  `mpiexec`. Le nombre de cœurs vient du cgroup Slurm. Plusieurs nœuds, ce sont plusieurs jobs d'un
  tableau, avec `--shard-id` et `--part-id` comme aujourd'hui.
- **Erreurs** :
  - **Exception dans une cellule** : elle revient dans le futur de la tâche. La simulation est
    marquée ratée, les autres continuent, et le code de sortie vaut 1, comme maintenant, mais sans
    protocole maître/ouvrier à écrire.
  - **Processus tué par manque de mémoire** : le pool lève `BrokenProcessPool`. Il faut alors
    recréer le pool et relancer les tâches non terminées.
- **Taille de la file** : ne garder que quelques tâches d'avance par travailleur, et non
  6 millions de futurs pour une étude de 1000 simulations × 6000 cellules.
- **Fork** : à demander explicitement. Python 3.14 a changé la méthode par défaut sous Linux pour
  `forkserver`, qui perdrait le partage de mémoire. Sous macOS, `spawn` reste possible : chaque
  travailleur reconstruit alors ses données, comme aujourd'hui avec MPI.
- **Dépendances** : `mpi4py` et `mpich` sortent des dépendances. Si un jour un seul job doit
  couvrir plusieurs nœuds, `mpi4py.futures.MPIPoolExecutor` offre la même interface `Executor` et
  peut redevenir une option, dans un extra `.[mpi]`.

### Étapes

1. **Exécuteur** : `run/executor.py` (cœurs physiques, initialisation des travailleurs, pool), et
   un orchestrateur réécrit autour d'une seule file.
2. **Ligne de commande** : `--workers` et `--hyperthreads` ; `-P` refusé avec un message qui
   explique.
3. **Scripts `bash/`** : `--ntasks=1 --cpus-per-task`, plus de `mpiexec`. Mettre à jour la mémoire
   demandée.
4. **Tests** : les tests MPI deviennent des tests de pool (plantage forcé, reprise avec `-E`,
   golden).
5. **Nettoyage** : retirer `mpi4py`, `mpich`, et les `RANK` des préfixes de log.
