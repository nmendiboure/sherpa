#!/bin/bash
# One yaml on this machine, every physical core. Its folder picks the command (config/run,
# config/scan, config/grid), its name the genome (Can1_LY.yaml -> S288c-Can1.fa). The kmerus is
# built the first time (a few seconds). Outputs: outputs/<command>/<yaml name>/.
#
#   bash bash/run_local.sh                                       config/run/Lys2_LY.yaml, 5 kb
#   bash bash/run_local.sh config/run/Can1_LY.yaml
#   bash bash/run_local.sh config/run/Lys2_LY65x32.yaml 10kb
#   POINTS=16 EXTRA="-n 50" bash bash/run_local.sh config/scan/Lys2_LY.yaml   a quick scan
#
# Arguments: YAML [BIN]. Variables: NAME (-N), POINTS (sets of a scan, instead of the yaml's),
# EXTRA (more options: "-n 100" for 100 cells, "-w 4" for 4 cores).
# Run bash/unpack_resources.sh once before.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"

if [ -n "${1:-}" ]; then YAML=$1; fi
BIN=${2:-5kb}
sherpa_setup
[ -f "$SHERPA_SRC/$HIC_MAP" ] || die "no Hi-C map: run bash/unpack_resources.sh first"
sherpa_conda

if [ ! -d "$KMERUS" ]; then
    sherpa kmerize --binning "$BIN" -f "$FASTA" -m "$SHERPA_SRC/$HIC_MAP" -o "$SHERPA_SRC/resources/kmerus"
fi

ARGS=()
if [ "$COMMAND" = scan ] && [ -n "${POINTS:-}" ]; then ARGS=(-p "$POINTS"); fi

echo "sherpa $COMMAND on $GENOME, $BIN: $YAML"
# ${ARGS[@]+...}: the bash of macOS refuses an empty list
# shellcheck disable=SC2086  # EXTRA is a list of options
sherpa "$COMMAND" -f "$FASTA" -k "$KMERUS" -y "$YAML" -o "$OUTDIR/$COMMAND" -N "${NAME:-$STEM}" -A \
    ${ARGS[@]+"${ARGS[@]}"} ${EXTRA:-}
