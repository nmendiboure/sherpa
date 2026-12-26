#!/bin/bash
# What the scripts of bash/ share: sourced by run_local.sh, submit.sh and the Slurm scripts of
# bash/<cluster>/. Nothing to edit here: the settings of a machine go in bash/site.sh (copy
# bash/site.example.sh).
#
# From the path of the yaml it takes the command and the genome:
#   config/<command>/<donors>_<filament>[__<param>...].yaml
#   -> sherpa <command> on resources/genomes/**/S288c-<donors>.fa
#
# In a Slurm job (sherpa_job), it runs one of:
#   - the whole yaml: one job;
#   - shard K of N (--shard K/N): task K of a job array (SLURM_ARRAY_TASK_ID, N_SHARDS).

HIC_MAP=resources/hicmap/AD265_AD266_S288c_1kb.mcool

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

# YAML -> SHERPA_SRC COMMAND STEM GENOME FASTA BIN KMERUS OUTDIR N_SHARDS
sherpa_setup() {
    SHERPA_SRC=${SHERPA_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
    if [ -f "$SHERPA_SRC/bash/site.sh" ]; then
        # shellcheck source=/dev/null
        source "$SHERPA_SRC/bash/site.sh"
    fi
    YAML=$(readlink -f "${YAML:-$SHERPA_SRC/config/run/Lys2_LY.yaml}")
    [ -f "$YAML" ] || die "yaml not found: $YAML"
    STEM=$(basename "$YAML" .yaml)
    COMMAND=$(basename "$(dirname "$YAML")")
    case "$COMMAND" in
        run|scan|grid) ;;
        *) die "the yaml must sit in config/run/, config/scan/ or config/grid/ (got $COMMAND/)" ;;
    esac
    GENOME=${GENOME:-S288c-${STEM%%_*}}                # the donors: what comes before the first "_"
    FASTA=${FASTA:-$(find "$SHERPA_SRC/resources/genomes" -name "$GENOME.fa" 2>/dev/null | head -n 1 || true)}
    [ -n "$FASTA" ] && [ -f "$FASTA" ] \
        || die "no $GENOME.fa in resources/genomes/: run bash/unpack_resources.sh, or set GENOME"
    BIN=${BIN:-5kb}
    KMERUS=${KMERUS:-$SHERPA_SRC/resources/kmerus/${GENOME}_kmerus_k8_$(( ${BIN%kb} * 1000 ))bp_raw}
    OUTDIR=${OUTDIR:-$SHERPA_SRC/outputs}
    N_SHARDS=${N_SHARDS:-1}
}

# Check N_SHARDS against the yaml, before anything waits in a queue. Sets PLAN, and for a scan
# BLOCK (from the yaml) and POINTS (from the yaml unless set).
sherpa_check_shards() {
    [[ "$N_SHARDS" =~ ^[1-9][0-9]*$ ]] || die "the number of shards must be >= 1 (got $N_SHARDS)"
    case "$COMMAND" in
    run)
        [ "$N_SHARDS" -eq 1 ] || die "config/run/ is one job: no number of shards (got $N_SHARDS)"
        PLAN="one job: the parameter sets of the yaml"
        ;;
    scan)
        POINTS=${POINTS:-$(scan_value points)}
        BLOCK=$(scan_value block)
        BLOCK=${BLOCK:-0}
        [ -n "$POINTS" ] || die "$YAML has no 'points:' line under 'scan:'"
        is_pow2 "$POINTS" \
            || die "scan points must be a power of 2 (got $POINTS): choose $(pow2_choice "$POINTS")"
        is_pow2 "$N_SHARDS" \
            || die "the number of shards of a scan must be a power of 2 (got $N_SHARDS): choose $(pow2_choice "$N_SHARDS")"
        [ "$N_SHARDS" -le "$POINTS" ] || die "$N_SHARDS shards for $POINTS points"
        local first=$(( BLOCK * POINTS ))
        PLAN="$N_SHARDS shard(s) x $(( POINTS / N_SHARDS )) sets = $POINTS (block $BLOCK: Sobol points $first to $(( first + POINTS - 1 )))"
        ;;
    grid)
        PLAN="$N_SHARDS shard(s), each 1/$N_SHARDS of the combinations"
        ;;
    esac
}

# The environment: .venv, made by `uv sync`, on every machine.
sherpa_env() {
    [ -x "$SHERPA_SRC/.venv/bin/sherpa" ] || die "no .venv in $SHERPA_SRC: run uv sync there"
    # shellcheck source=/dev/null
    source "$SHERPA_SRC/.venv/bin/activate"
}

# One Slurm job: the yaml, or shard K of N.
sherpa_job() {
    set -euo pipefail
    sherpa_setup
    [ -d "$KMERUS" ] || die "no kmerus $KMERUS: build it once (docs/simulate.md)"

    local k=${SLURM_ARRAY_TASK_ID:-1}
    sherpa_check_shards
    { [ "$k" -ge 1 ] && [ "$k" -le "$N_SHARDS" ]; } || die "shard $k of $N_SHARDS: submit with bash/submit.sh"

    local batch args=() tmp_args=()
    case "$COMMAND" in
    run)  batch=${NAME:-${STEM}_${SLURM_JOB_ID:-0}} ;;
    scan) batch=${NAME:-$STEM}; args=(-p "$POINTS" --shard "$k/$N_SHARDS") ;;
    grid) batch=${NAME:-$STEM}; args=(--shard "$k/$N_SHARDS") ;;
    esac

    # write on the node's local disk when the cluster gives one, move <uid>.tar at the end
    if [ -n "${TMPDIR:-}" ]; then
        local node_tmp="$TMPDIR/sherpa_${SLURM_JOB_ID:-0}_$k"
        mkdir -p "$node_tmp"
        tmp_args=(-T "$node_tmp")
    fi

    # one thread per worker: the workers already fill the cores
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
    sherpa_env

    echo "[$(date)] $COMMAND $k/$N_SHARDS on $(hostname), ${SLURM_CPUS_PER_TASK:-?} workers"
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
