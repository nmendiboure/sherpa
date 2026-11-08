# visit

What a filament does inside one Hi-C bin, as a function of theta_M and of q, the chance that a kon
lands on a donor from that bin (qmap). Run by the SHERPA classic Filament, pinned in a bin, fully
resected, empty at the start, no jump, D-loops never leaving (koff2 = kdext = 0): their births
and sizes are theta_M, what becomes of them is the fate formulas (theta_N).

```
qmap + hicmap --design--> visit_design --fill (classic Filament)--> visit/<design>/<row>__<bin>/
```

`python -m sherpa.reduced.validation.visit.design -Q QMAP -H HICMAP -o CACHES [-n 1024] [--check 32] [--seeds 4]`
-> `visit_design/<qmap key>__n<n>_c<check>x<seeds>_s<seed>/`

| column | | |
|---|---|---|
| theta_id, rep | rows | theta 0 = reference, 1..n Sobol; rep > 0 = more seeds of a check theta |
| x, u | rows x 6 | theta_M natural and in the prior cube (names in `params.theta_m`) |
| bin_label, bin, bin_q, bin_twin | bins | q targets 1e-3 .. 0.1, `donor_<name>` (largest q), `<label>_twin` |

Twin: same q (within 20 %) on another chromosome, else on the same one more than 2 bins away.
Every row runs in the main bins, the first seed of the check thetas in the twins as well.

`python -m sherpa.reduced.validation.visit.fill -d DESIGN -Q QMAP -y CONSTRUCTION.yaml -f FASTA -z NPZ -o CACHES [--part i/n]`
-> `visit/<design key>/<row>__<bin label>/`, one cache per task, skipped if built.
`--part` defaults to the SLURM array (`SLURM_ARRAY_TASK_ID`, `SLURM_ARRAY_TASK_COUNT`), the visits
of a task go to the cores of the node (`SLURM_CPUS_PER_TASK`).

| column | dtype | |
|---|---|---|
| dloop_visit, t_micro, t_creation | int32 | one row per D-loop, steps of dt |
| dloop_size, n_mm, start | int32, int16, int32 | heteroduplex length, tolerated mismatches, 5' end on the filament |
| dloop_roadblock | int8 | 5' stop: filament_0, rdh54, dloop, donor_0, resection, het_block |
| dloop_donor | int16 | donor index, -1 off-target |
| visit_kon, visit_kon_hom | int32 | kon per visit, all / on a donor |
| state_mean, state_sq | float32 | steps x `STATE`, mean and mean square over the visits |

Lys2_LY, reference theta, 2000 visits of 60 min, 20 cores: 12 s at q 0.01, 5 s in the LYS2 bin.
