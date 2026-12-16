#!/bin/bash
# What every SHERPA job shares. Sourced by run_local.sh, submit.sh and the Slurm scripts of
# bash/<cluster>/; run by srun in a job of several nodes. Nothing to edit here: the paths of a
# machine go in bash/site.sh (copy bash/site.example.sh).
#
# From the path of the yaml it takes the command and the genome:
#   config/<command>/<donors>_<filament>[__<param>...].yaml
#   -> sherpa <command> on resources/genomes/**/S288c-<donors>.fa
#
# In a Slurm job (sherpa_job), it runs one of:
#   - the whole yaml: one job;
#   - shard or part k of N: task k of a job array (SLURM_ARRAY_TASK_ID, N_JOBS);
#   - one shard or part per node: a job of N nodes, through srun (SLURM_PROCID, SLURM_NTASKS).

HIC_MAP=resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool

die() { echo "ERROR: $*" >&2; exit 1; }

is_pow2() { [ "$1" -ge 1 ] && [ $(( $1 & ($1 - 1) )) -eq 0 ]; }

# the powers of 2 around n: "4 or 8" for 6
pow2_choice() {
    local p=1
    while [ "$p" -lt "$1" ]; do p=$(( p << 1 )); done
    if [ "$p" -gt 1 ]; then echo "$(( p / 2 )) or $p"; else echo "1, 2, 4..."; fi
}

# value of KEY in the `scan:` block of the yaml (block style: "scan:" then "  points: 8192")
scan_value() {
    awk -v key="$1:" '
        /^scan:/ { inside = 1; next }
        inside && /^[^[:space:]#]/ { inside = 0 }
        inside { sub(/#.*/, ""); if ($1 == key) { print $2; exit } }' "$YAML"
}

# YAML -> SHERPA_SRC COMMAND STEM GENOME FASTA BIN KMERUS OUTDIR N_JOBS
sherpa_setup() {
    SHERPA_SRC=${SHERPA_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
    if [ -f "$SHERPA_SRC/bash/site.sh" ]; then
        # shellcheck source=/dev/null
        source "$SHERPA_SRC/bash/site.sh"
    fi
    YAML=$(readlink -f "${YAML:-$SHERPA_SRC/config/run/Lys2_LY.yaml}")
    [ -f "$YAML" ] || die "yaml not found: $YAML"
    STEM=$(basename "$YAML" .yaml)
    COMMAND=${COMMAND:-$(basename "$(dirname "$YAML")")}
    case "$COMMAND" in
        run|scan|grid) ;;
        *) die "the yaml must sit in config/run/, config/scan/ or config/grid/ (got $COMMAND/)" ;;
    esac
    GENOME=${GENOME:-S288c-${STEM%%_*}}                # the donors: what comes before the first "_"
    FASTA=${FASTA:-$(find "$SHERPA_SRC/resources/genomes" -name "$GENOME.fa" -print -quit 2>/dev/null || true)}
    [ -n "$FASTA" ] && [ -f "$FASTA" ] \
        || die "no $GENOME.fa in resources/genomes/: run bash/unpack_resources.sh, or set GENOME"
    BIN=${BIN:-5kb}
    KMERUS=${KMERUS:-$SHERPA_SRC/resources/kmerus/${GENOME}_kmerus_k8_$(( ${BIN%kb} * 1000 ))bp_raw}
    OUTDIR=${OUTDIR:-$SHERPA_SRC/outputs}
    N_JOBS=${N_JOBS:-1}
}

# Check N_JOBS against the yaml, before anything waits in a queue. Sets PLAN, and for a scan
# POINTS and BLOCK (from the yaml's `scan:` block unless set).
sherpa_check_jobs() {
    [[ "$N_JOBS" =~ ^[1-9][0-9]*$ ]] || die "the number of jobs must be >= 1 (got $N_JOBS)"
    case "$COMMAND" in
    run)
        [ "$N_JOBS" -eq 1 ] || die "config/run/ is one job: no N (got $N_JOBS)"
        PLAN="one job: the parameter sets of the yaml"
        ;;
    scan)
        POINTS=${POINTS:-$(scan_value points)}
        BLOCK=${BLOCK:-$(scan_value block)}
        BLOCK=${BLOCK:-0}
        [ -n "$POINTS" ] || die "$YAML has no 'scan: points:' block"
        is_pow2 "$POINTS" \
            || die "scan points must be a power of 2 (got $POINTS): choose $(pow2_choice "$POINTS")"
        is_pow2 "$N_JOBS" \
            || die "the number of shards must be a power of 2 (got $N_JOBS): choose $(pow2_choice "$N_JOBS")"
        [ "$N_JOBS" -le "$POINTS" ] || die "$N_JOBS shards for $POINTS points"
        local first=$(( BLOCK * POINTS ))
        PLAN="$N_JOBS shards x $(( POINTS / N_JOBS )) Sobol points = $POINTS (block $BLOCK: points $first to $(( first + POINTS - 1 )))"
        ;;
    grid)
        PLAN="$N_JOBS parts, each every $N_JOBS-th combination of the grid"
        ;;
    esac
}

sherpa_conda() {
    command -v sherpa >/dev/null 2>&1 && return
    local root=${CONDA_ROOT:-$(conda info --base 2>/dev/null || echo "$HOME/miniforge3")}
    # shellcheck source=/dev/null
    source "$root/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-sherpa_env}"
}

# One Slurm job: the yaml, or shard/part k of N.
sherpa_job() {
    set -euo pipefail
    sherpa_setup
    [ -d "$KMERUS" ] || die "no kmerus $KMERUS: build it once (docs/simulate.md)"

    local nodes=${SLURM_JOB_NUM_NODES:-1} idx=0
    if [ "$nodes" -gt 1 ] && [ -z "${SHERPA_IN_SRUN:-}" ]; then
        # several nodes, one sherpa per node: the shards or parts are the nodes
        [ "$COMMAND" != run ] || die "this job holds $nodes nodes but a run uses one: --nodes=1"
        N_JOBS=$nodes
        sherpa_check_jobs
        echo "[$(date)] $nodes nodes: $PLAN"
        export SHERPA_SRC YAML COMMAND GENOME FASTA KMERUS OUTDIR NAME POINTS BLOCK
        export SHERPA_IN_SRUN=1
        exec srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
                  --cpus-per-task="$SLURM_CPUS_PER_TASK" bash "$SHERPA_SRC/bash/common.sh"
    fi
    if [ -n "${SHERPA_IN_SRUN:-}" ]; then
        idx=$SLURM_PROCID
        N_JOBS=$SLURM_NTASKS
    elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        idx=$SLURM_ARRAY_TASK_ID
    fi
    sherpa_check_jobs
    [ "$idx" -lt "$N_JOBS" ] || die "job $idx of $N_JOBS: submit with bash/submit.sh"

    local batch args=() tmp_args=()
    case "$COMMAND" in
    run)  batch=${NAME:-${STEM}_${SLURM_JOB_ID:-0}} ;;
    scan) batch=${NAME:-$STEM}/shard_$idx
          args=(-p "$POINTS" --block "$BLOCK" --shard-id "$idx" --n-shards "$N_JOBS") ;;
    grid) batch=${NAME:-$STEM}/part_$idx
          args=(--part-id "$idx" --n-parts "$N_JOBS") ;;
    esac

    # write on the node's local disk when the cluster gives one, move <uid>.tar at the end
    if [ -n "${TMPDIR:-}" ]; then
        local node_tmp="$TMPDIR/sherpa_${SLURM_JOB_ID:-0}_$idx"
        mkdir -p "$node_tmp"
        tmp_args=(-T "$node_tmp")
    fi

    # one thread per worker: the workers already fill the cores
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
    sherpa_conda

    echo "[$(date)] $COMMAND $((idx + 1))/$N_JOBS on $(hostname), ${SLURM_CPUS_PER_TASK:-?} workers"
    echo "          yaml   $YAML"
    echo "          genome $FASTA"
    echo "          batch  $OUTDIR/$COMMAND/$batch"
    # shellcheck disable=SC2086  # EXTRA is a list of options
    if ! sherpa "$COMMAND" -f "$FASTA" -k "$KMERUS" -y "$YAML" -o "$OUTDIR/$COMMAND" -N "$batch" \
            "${args[@]}" ${SLURM_CPUS_PER_TASK:+-w $SLURM_CPUS_PER_TASK} -A -C \
            "${tmp_args[@]}" ${EXTRA:-}; then
        echo "[$(date)] FAILED"
        exit 1
    fi
    echo "[$(date)] DONE"
}

# run by srun (one task per node): run the job
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    sherpa_job
fi
