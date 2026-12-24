#!/bin/bash
# Submit one yaml to Slurm, on the cluster chosen in bash/site.sh.
#
#   bash bash/submit.sh YAML [N_SHARDS] [pilot]
#
#   bash bash/submit.sh config/scan/Lys2_LY.yaml 8 pilot    a trial: the first of 8 shards
#   bash bash/submit.sh config/scan/Lys2_LY.yaml 8          the whole scan, on 8 nodes
#   bash bash/submit.sh config/run/Lys2_LY.yaml             a run is one job: no number
#
# A shard is one part of a scan or a grid, run by one node of the cluster. For a scan, N_SHARDS is
# a power of 2.
#
# To resume, once no job of the study is left in the queue, submit the same command again: the
# finished parameter sets are skipped. Step by step: docs/simulate.md, "Run on a cluster".
#
# Everything is checked here, before the jobs wait in the queue. Results and logs:
# OUTDIR/<command>/<NAME>/ (OUTDIR in bash/site.sh).
#
# Variables: NAME (the study, default the yaml's name), EXTRA (more options of sherpa, e.g.
# "-n 100"), CLUSTER (another Slurm script than the one of bash/site.sh).

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"

USAGE="usage: bash bash/submit.sh YAML [N_SHARDS] [pilot]
  e.g. bash bash/submit.sh config/scan/Lys2_LY.yaml 8 pilot"
case "${1:-}" in
    *.yaml) YAML=$1 ;;
    *)      die "$USAGE" ;;
esac
N_JOBS=${2:-}
PILOT=${3:-}
[ $# -le 3 ] || die "$USAGE"
[ -z "$PILOT" ] || [ "$PILOT" = pilot ] || die "unknown option: $PILOT (only: pilot)"

command -v sbatch >/dev/null 2>&1 || die "no sbatch here: submit from a login node of the cluster"

ASKED=${CLUSTER:-}                                 # given on the command line: before site.sh
sherpa_setup
CLUSTER=${ASKED:-${CLUSTER:-in2p3/run_htc.sh}}
JOB=$HERE/$CLUSTER
[ -f "$JOB" ] || die "no Slurm script bash/$CLUSTER: set CLUSTER in bash/site.sh (in2p3/run_htc.sh, ifb/run.sh...)"

if [ "$COMMAND" != run ] && [ -z "${2:-}" ]; then
    die "in how many shards? $USAGE"
fi
sherpa_check_jobs
[ -x "$SHERPA_SRC/.venv/bin/sherpa" ] || die "no .venv in $SHERPA_SRC: run uv sync there"
[ -d "$KMERUS" ] || die "no kmerus $KMERUS: build it once, from $SHERPA_SRC:
  .venv/bin/sherpa kmerize --binning $BIN -f ${FASTA#"$SHERPA_SRC"/} -m $HIC_MAP -o resources/kmerus"
[ -z "$PILOT" ] || [ "$COMMAND" != run ] || die "a run is one job: no pilot. For a quick try: NAME=quick EXTRA=\"-n 100\""

NAME=${NAME:-$STEM}
if [ "$COMMAND" = scan ] && [ "$BLOCK" -gt 0 ]; then NAME=${NAME}_block$BLOCK; fi
STUDY=$OUTDIR/$COMMAND/$NAME
LOGS=$STUDY/logs
SB=(--job-name="$NAME" --export=ALL)

if [ "$COMMAND" = run ]; then
    LOG=$LOGS/%x_%j.log
    WHAT="one job"
elif grep -q '^# sherpa: one job per node' "$JOB"; then
    # one Slurm job of N nodes: srun starts one shard per node (common.sh)
    LOG=$LOGS/%x_%j.log
    NODES=$N_JOBS
    [ -z "$PILOT" ] || NODES=1                     # one node, no srun: shard 1 of N_JOBS
    SB+=(--nodes="$NODES")
    WHAT="one job of $NODES node(s)"
else
    # a job array, one task per shard
    LOG=$LOGS/%x_%A_%a.log
    ARRAY=1-$N_JOBS
    [ -z "$PILOT" ] || ARRAY=1
    case "$CLUSTER" in
    ifb/*)     # IFB caps a user at 300 CPUs
        CPUS=$(sed -n 's/^#SBATCH --cpus-per-task=\([0-9]*\).*/\1/p' "$JOB")
        ARRAY=$ARRAY%$(( 300 / CPUS )) ;;
    esac
    SB+=(--array="$ARRAY")
    WHAT="job array $ARRAY"
fi
SB+=(--output="$LOG" --error="$LOG")
[ -z "$PILOT" ] || WHAT="$WHAT: PILOT, only shard 1 of $N_JOBS"

mkdir -p "$LOGS"
export SHERPA_SRC YAML GENOME FASTA BIN KMERUS OUTDIR NAME N_JOBS
export POINTS="${POINTS:-}"

echo "sherpa $COMMAND, $CLUSTER"
echo "  yaml    $YAML"
echo "  genome  $FASTA"
echo "  plan    $PLAN"
echo "  slurm   $WHAT"
echo "  outputs $STUDY/"
echo "  logs    $LOGS/"
sbatch "${SB[@]}" "$JOB"

if [ -n "$PILOT" ]; then
    echo "When it has ended, the whole study (the sets of the pilot are kept): the same command without pilot"
elif [ "$COMMAND" != run ]; then
    echo "When all the shards are done, put them together:"
    echo "  $SHERPA_SRC/.venv/bin/sherpa extract -b $STUDY"
    echo "  $SHERPA_SRC/.venv/bin/sherpa merge -o ${STUDY}_merged -b $STUDY"
fi
