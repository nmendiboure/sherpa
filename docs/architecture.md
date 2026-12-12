# Architecture du code : arborescence, découpage, parallélisme

Note de travail du 12 décembre 2026. Elle répond à quatre questions : faut-il garder `main.py`,
comment découper les gros fichiers, la règle « une classe, un fichier » est-elle la bonne, et
faut-il garder MPI. Sont faits : la réorganisation (partie 2), le découpage de `filament.py`
(partie 4) et de `plots/simulation.py` (partie 5), et le remplacement de MPI par un pool de
processus (partie 6). La partie 3 liste ce qui reste à découper.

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
    filament.py        Filament : l'état d'une cellule et ses événements
    sites.py           SiteMap : sites k-mer libres, front de résection
    pairs.py           PairTable : paires (site, locus) de kon
    rates.py           Rates : probabilités par pas d'un jeu de paramètres
    homology.py        mur 3', queue 3', borne 5' d'un joint
    indexset.py        IndexedSet
    kinetics.py        TimeGrid, crosslinks
    simulation.py      Simu : une cellule du début à la fin
    tracker.py         Tracker, Occupancy : ce qu'une cellule enregistre
  run/               une étude
    prepare.py         paramètres, génome, kmerus, filament, donneurs avant la première cellule
    executor.py        combien de processus de travail, et leur pool
    orchestrator.py    la file des cellules, puis l'agrégation de chaque simulation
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
  plantages et reprise compris.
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
| `analysis/pipeline/stages.py` | 1258 | Un module par étape dans `stages/` : importance, fit, noisefloor, jointfit, posterior, figures. |
| `Simu._run`, `Tracker.summarize` | 268, 302 | Méthodes trop longues pour être relues d'un coup : les découper en étapes nommées. Ce n'est pas un problème de fichier. |
| `analysis/sweep/<étude>/` | — | Ces dossiers ont des tirets dans leur nom, donc on ne peut pas les importer. Ce sont des scripts de figures d'article : leur place est dans un `studies/` hors du paquet. |

## 4. `filament.py` découpé (fait)

`model/filament.py` passe de 1693 à 1105 lignes. Ce qui en sort, `Filament` le lit sans le posséder :

| Module | Lignes | Contenu |
|---|---|---|
| `model/sites.py` | 155 | `SiteMap` : le compte des entités sur chaque site k-mer, le nombre de sites libres, le front de résection. Remplace `_blocked_counts`, `_n_open`, `_block_interval`, `_release_interval`, `_get_blocked_interval`, `_resection_lock`, `update_open_sites_fill/free/on_extension`. |
| `model/pairs.py` | 119 | `PairTable` : la table des paires (site, locus) rangée par bin Hi-C, et le donneur de chaque paire. Remplace les six `_pair_*` / `_bin_*`, `_build_pair_table` et le corps de `bind_donors`. |
| `model/rates.py` | 192 | `Rates` : les validations et les tables de `bind_dataset_params` (koff1(n), koff2(L)), `set_fragment_fates`, `set_dloop_fates`, `n_triplets`, `RAD51_SIZE_NT`. Un objet par jeu de paramètres, partagé par toutes ses cellules. |
| `model/homology.py` | 145 | Fonctions pures : `set_wall` (mur 3' d'un fragment), `tail_3p`, `bound_5p` (ancien `find_5_prime_roadblock`). |

Ce qui reste dans `filament.py` : l'état d'une cellule (fragments, D-loops, carte Rdh54, loi des
bins) et ses événements (kon, élongation, koff1, kdloop, koff2, kclip, kdext, déplacement). L'API
utilisée par `Simu`, `prepare.py` et l'orchestrateur ne change pas : `bind_dataset_params` prend les
mêmes mots-clés et les passe à `Rates`, et `resection_front` reste un attribut, tenu par la `SiteMap`.

**Vérifié :**
- Les 130 tests passent dans les deux environnements, golden compris.
- 40 cellules de `one.yaml` sur le vrai génome, un processus : les 188 fichiers d'enregistrements sont
  identiques octet par octet à ceux d'avant.
- Vitesse inchangée au bruit près : 19,1 s avant, 19,2 s après (moyennes de cinq runs, écart d'un run à
  l'autre ±0,2 s). Les boucles chaudes (`kmer_sampling`, `extend_to_walls`, la boucle de `Simu._run`)
  lisent les tableaux de `SiteMap` et `PairTable` dans des variables locales, comme avant.

## 5. `plots/simulation.py` découpé (fait)

Les 1545 lignes deviennent un paquet `plots/simulation/`, une famille de figures par module. Chaque
fonction est déplacée telle quelle :

| Module | Lignes | Figures |
|---|---|---|
| `occupancy.py` | 339 | courbe DLC d'un donneur ; fraction des bp du filament dans chaque état, en linéaire et en log10 |
| `events.py` | 150 | ECDF de la première association, D-loop et extension, globale ou par donneur |
| `ratios.py` | 238 | rapport DLC ou DLE d'un donneur sur un autre (avec `_smooth_ratio`) |
| `contacts.py` | 481 | profils 4C le long des chromosomes ; heatmaps bin × temps des contacts |
| `dloops.py` | 372 | histogrammes des D-loops : durée de vie, taille, bin, bins groupés par donneur |

`__init__.py` n'importe que `plots.style` (backend Agg et police) : il ne réexporte rien. Les deux
appelants importent le module de la figure qu'ils tracent : `records/aggregate.py` les cinq,
`model/simulation.py` seulement `contacts`.

**Vérifié :**
- Les 130 tests passent dans les deux environnements.
- 40 cellules de `one.yaml`, avec un second donneur (CAN1) et `donor_ratios: CAN1/LYS2` pour que
  chaque fonction de figure soit appelée : les 59 figures et les 200 fichiers de sortie sont
  identiques octet par octet à ceux d'avant.

## 6. MPI remplacé par un pool de processus

### Pourquoi

Le rang 0 construisait le génome, le filament et le plan, puis les envoyait aux autres rangs avec
`bcast`. Deux schémas maître/ouvriers écrits à la main se partageaient ensuite le travail : `-P cells`
(les cellules d'une simulation, une simulation après l'autre) ou `-P datasets` (des simulations
entières). Les scripts de production n'utilisaient qu'**un seul nœud par job** (shards QMC et parts
factorielles en tableaux Slurm) : MPI ne servait qu'à lancer des processus sur une machine, ce que
Python fait seul.

### Ce qui est en place

`sherpa run` est un seul processus Python qui démarre un pool de processus de travail
(`concurrent.futures.ProcessPoolExecutor`) :

- **Une seule file** de tâches `(simulation, cellule)`. Le choix `-P` disparaît : une simulation de
  10 000 cellules et 4000 simulations de 300 occupent tous les cœurs de la même façon.
- **Paramètres liés à la demande** : un processus ne lie le filament aux paramètres d'une simulation
  que lorsqu'il change de simulation.
- **Agrégation dans le pool** : quand la dernière cellule d'une simulation revient, son agrégation,
  son élagage et son archivage partent dans le pool comme une tâche de plus.
- **File bornée** : 4 tâches d'avance par processus, jamais des millions de futurs.
- **Mémoire partagée** : sous Linux, les processus sont créés par fork et partagent en
  copie-sur-écriture le génome, le kmerus et le filament. Python 3.14 ne fait plus de fork par
  défaut sous Linux : `run/executor.py` le demande explicitement. Ailleurs (macOS), chaque processus
  reçoit sa copie.
- **Un thread BLAS par processus** (`threadpoolctl`, ajouté aux dépendances) : sans cela, chaque
  processus hériterait d'un pool OpenBLAS d'un thread par CPU.
- **`-w 1`** : tout tourne dans le processus principal, sans pool. C'est ce qu'utilisent `profile`
  et un débogueur.

**Options de `sherpa run` :**
- `-w N` / `--workers N` : par défaut, un processus par cœur physique utilisable. Les cœurs sont lus
  dans l'affinité du processus (`os.sched_getaffinity`, que Slurm règle sur l'allocation du job), et
  les hyperthreads d'un même cœur sont regroupés grâce à `thread_siblings_list`.
- `--hyperthreads` : un processus par CPU logique.
- `-P` est refusé avec un message qui dit quoi faire à la place.

**Erreurs :**
- **Exception dans une cellule** : seule sa simulation échoue ; les autres cellules et simulations
  continuent.
- **Processus tué** (manque de mémoire) : les simulations qu'il avait en cours échouent, le pool est
  recréé et le reste continue. Après trois pools cassés, le run s'arrête.
- **Dans tous les cas** : le code de sortie vaut 1, les uid ratés sont listés, et
  `-E completed_datasets.tsv` relance seulement ceux-là.

**Graines** : la graine d'une cellule ne dépend que de `(seed_zero, uid, cellule)`. Rien ne change pour
les shards QMC, le curseur Sobol, les parts factorielles ou `-E`.

### Mesures

Vrai génome (S288c-Lys2, 5 kb), cette machine (14 cœurs physiques, 20 threads). Code intégré, comparé
à MPI sur la même entrée :

| Cas | MPI | Pool | Mémoire réelle (PSS) MPI → pool |
|---|---|---|---|
| 9 simulations × 40 cellules, 9 processus | 43,8 s | 29,5 s | 5,5 → 3,5 Go |
| 1 simulation × 280 cellules, 14 processus | 24,3 s | 14,5 s | 4,9 → 1,5 Go |

**Sorties identiques à MPI**, octet par octet : 543 fichiers pour le balayage, y compris avec
`-C -T` puis `extract`, et 64 pour la simulation de 280 cellules. Seul l'ordre des lignes de
`completed_datasets.tsv` change, et il variait déjà d'un run MPI à l'autre.

**D'où vient le gain :**
- **Équilibrage** : une file unique répartit la charge mieux qu'une simulation entière par rang.
- **Agrégation** : elle se chevauche avec le calcul des autres cellules.
- **Attente active de MPI** : pendant que le rang 0 agrégeait, les autres rangs attendaient dans un
  `bcast` en tournant à 100 % de CPU chacun (mesuré avec `top`).
- **Mémoire** : un processus coûte 0,1 à 0,4 Go de plus que le processus principal (environ 1 Go à
  5 kb). Avec MPI, il fallait environ 1 Go par rang.

**Hyperthreading et épinglage**, mesurés sur le prototype avec 1120 cellules :

| Configuration | Temps |
|---|---|
| 14 processus, sans épinglage | 33,8 s |
| 14 processus épinglés un par cœur physique | 33,7 s |
| 20 processus (hyperthreading en plus) | 42,3 s |

L'hyperthreading **ralentit** ce code de 25 % : il fait beaucoup d'accès mémoire aléatoires dans le
kmerus, et deux threads d'un même cœur se gênent. L'épinglage n'apporte rien, le noyau répartit déjà
bien les processus. D'où le défaut : un processus par cœur physique, sans épinglage.

### Ce qui a changé autour

- **Dépendances** : `mpi4py` et `mpich` sont retirés, `threadpoolctl` est ajouté (déjà installé par
  scikit-learn). Si un jour un seul job doit couvrir plusieurs nœuds,
  `mpi4py.futures.MPIPoolExecutor` offre la même interface `Executor` et peut se brancher dans
  `run/executor.py`.
- **Scripts `bash/`** :
  - Chaque script demande `--ntasks=1 --cpus-per-task=N --hint=nomultithread` et passe
    `-w "${SLURM_CPUS_PER_TASK}"`, sans `mpiexec`. Le wrapper factoriel prend `NCPUS` au lieu de
    `NTASKS`.
  - `MPI_RUN.sh` devient `run_local.sh`.
  - Les `hello-world.sh`, qui vérifiaient que MPI démarrait, sont supprimés.
  - Les trois anciens scripts à deux nœuds demandent maintenant un nœud avec la moitié des cœurs.
  - Les `--mem`, calibrés pour MPI, sont gardés : ils sont maintenant larges et peuvent baisser.
- **Journaux** : les préfixes `RANK` deviennent `WORKER` dans les lignes d'une cellule, et ont disparu
  ailleurs. Le processus principal écrit l'avancement tous les 10 % des cellules.
- **Tests** : les tests sous `mpiexec` deviennent des tests du pool :
  - mêmes enregistrements avec 1 ou 3 processus ;
  - cellule qui lève une exception, avec 1 et 3 processus ;
  - processus tué, et arrêt après trois pools cassés ;
  - reprise avec `-E` ;
  - chaîne `python -m sherpa run -w 2 -C` → extract → merge.

  `tests/crashing_sherpa.py` n'est plus utile : les plantages sont injectés par monkeypatch, que les
  processus forkés héritent.
