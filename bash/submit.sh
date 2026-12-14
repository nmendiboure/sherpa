#!/bin/bash
# Submit one yaml to Slurm. The folder of the yaml decides what is submitted:
#   config/run/    one job
#   config/scan/   N shards (N a power of 2): shard k reads points/N of the yaml's Sobol points
#   config/grid/   N parts: part p runs every N-th combination of the grid
#
#   bash bash/submit.sh JOB YAML [N] [AT_ONCE]
#
#   bash bash/submit.sh in2p3/run_htc.sh config/run/Lys2_LY.yaml
#   bash bash/submit.sh in2p3/run_htc.sh config/scan/Lys2_LY.yaml 8 4    8 shards, 4 at a time
#   bash bash/submit.sh in2p3/run_htc.sh config/grid/Lys2_LY__k_on__k_off1.yaml 4
#   bash bash/submit.sh in2p3/run_hpc.sh config/scan/Lys2_LY.yaml 8      one job of 8 nodes
#
# JOB: a Slurm script of bash/<cluster>/, which holds the resources of one node. AT_ONCE: at most
# that many jobs of the array run together (default: all). Everything is checked here, before
# the jobs wait in the queue, and the plan is printed. Outputs and logs:
# OUTDIR/<command>/<NAME>/ (OUTDIR in bash/site.sh).
#
# Variables: NAME (the study, default the yaml's name), ONLY (the shards or parts to submit:
# "3", "0-1", "2,5": to rerun those that failed; the finished sets are skipped), EXTRA (more
# options of sherpa, e.g. "-n 100").

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"

USAGE="usage: bash bash/submit.sh JOB YAML [N] [AT_ONCE]   (JOB: in2p3/run_htc.sh, ifb/run.sh...)"
JOB=${1:?$USAGE}
YAML=${2:?$USAGE}
N_JOBS=${3:-1}
AT_ONCE=${4:-}

[ -f "$JOB" ] || JOB=$HERE/$JOB
[ -f "$JOB" ] || die "no Slurm script $1 (bash/in2p3/run_htc.sh, bash/ifb/run.sh...)"
JOB=$(readlink -f "$JOB")

command -v sbatch >/dev/null 2>&1 || die "no sbatch here: submit from a login node of the cluster"
sherpa_setup
[ -d "$KMERUS" ] || die "no kmerus $KMERUS: build it once, from $SHERPA_SRC:
  sherpa kmerize -b $BIN -k 8 -g ${FASTA#"$SHERPA_SRC"/} -m $HIC_MAP -o resources/kmerus"
sherpa_check_jobs
NAME=${NAME:-$STEM}
if [ "$COMMAND" = scan ] && [ "$BLOCK" -gt 0 ]; then NAME=${NAME}_block$BLOCK; fi

LOGS=$OUTDIR/$COMMAND/$NAME/logs
SB=(--job-name="$NAME" --export=ALL)

if grep -q '^# sherpa: one job, one node per shard' "$JOB"; then
    # a job of N nodes: srun starts one shard or part per node
    [ -z "${ONLY:-}" ] || die "ONLY needs a job array: rerun a shard with a one-node script"
    [ -z "$AT_ONCE" ] || echo "note: AT_ONCE ignored, the $N_JOBS nodes run together"
    SB+=(--nodes="$N_JOBS" --output="$LOGS/%x_%j.log" --error="$LOGS/%x_%j.log")
    WHAT="one job of $N_JOBS node(s)"
elif [ "$COMMAND" = run ]; then
    SB+=(--output="$LOGS/%x_%j.log" --error="$LOGS/%x_%j.log")
    WHAT="one job"
else
    AT_ONCE=${AT_ONCE:-$N_JOBS}
    [[ "$AT_ONCE" =~ ^[1-9][0-9]*$ ]] || die "AT_ONCE must be >= 1 (got $AT_ONCE)"
    case "$JOB" in
    */ifb/*)   # IFB caps a user at 300 CPUs
        CPUS=$(sed -n 's/^#SBATCH --cpus-per-task=\([0-9]*\).*/\1/p' "$JOB")
        if [ $(( AT_ONCE * CPUS )) -gt 300 ]; then
            AT_ONCE=$(( 300 / CPUS ))
            echo "note: IFB allows 300 CPUs per user: $AT_ONCE jobs of $CPUS cores at a time"
        fi ;;
    esac
    ARRAY=${ONLY:-0-$(( N_JOBS - 1 ))}
    SB+=(--array="$ARRAY%$AT_ONCE" --output="$LOGS/%x_%A_%a.log" --error="$LOGS/%x_%A_%a.log")
    WHAT="job array $ARRAY of 0-$(( N_JOBS - 1 )), $AT_ONCE at a time"
fi

mkdir -p "$LOGS"
export SHERPA_SRC YAML COMMAND GENOME FASTA BIN KMERUS OUTDIR NAME N_JOBS
export POINTS="${POINTS:-}" BLOCK="${BLOCK:-}"

echo "sherpa $COMMAND, $(basename "$JOB" .sh) ($(basename "$(dirname "$JOB")"))"
echo "  yaml    $YAML"
echo "  genome  $FASTA"
echo "  plan    $PLAN"
echo "  slurm   $WHAT"
echo "  outputs $OUTDIR/$COMMAND/$NAME/"
if [ "$COMMAND" != run ]; then
    echo "  then    sherpa extract -b $OUTDIR/$COMMAND/$NAME && sherpa merge -o $OUTDIR/$COMMAND/${NAME}_merged -b $OUTDIR/$COMMAND/$NAME"
fi
sbatch "${SB[@]}" "$JOB"
