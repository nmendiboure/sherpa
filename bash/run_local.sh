#!/bin/bash
# One YAML on this machine, every physical core, inputs read in resources/, outputs in outputs/.
#
#   bash bash/run_local.sh                                         yaml/Lys2_LY.yaml on S288c-Lys2, 5 kb
#   bash bash/run_local.sh yaml/variants/Lys2_L.yaml
#   bash bash/run_local.sh yaml/variants/Can1_LY.yaml S288c-Can1
#   bash bash/run_local.sh yaml/variants/Lys2_LY65x32.yaml S288c-Lys2 10kb
#
# Arguments: YAML [GENOME [BIN]], GENOME a file name of resources/genomes/ without .fa (it must
# carry the donors of the YAML), BIN a resolution of the Hi-C map. The kmerus is built the
# first time (a few seconds). Optional variables: WORKERS (-w), NAME (-N), OUTDIR, EXTRA (more
# options of `sherpa run`: EXTRA="-n 100" for a quick try on 100 cells, EXTRA="-K" to keep the
# per-cell files).
# Run bash/unpack_resources.sh once before.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
YAML=$(readlink -f "${1:-$REPO/yaml/Lys2_LY.yaml}")
GENOME=${2:-S288c-Lys2}
BIN=${3:-5kb}

FASTA=$REPO/resources/genomes/$GENOME.fa
case "$GENOME" in S288c-Leu2-*) FASTA=$REPO/resources/genomes/lee2016/$GENOME.fa ;; esac
MCOOL=$REPO/resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool
BIN_BP=$(( ${BIN%kb} * 1000 ))
KMERUS=$REPO/resources/kmerus/${GENOME}_kmerus_k8_${BIN_BP}bp_raw
OUTDIR=${OUTDIR:-$REPO/outputs}
NAME=${NAME:-$(basename "$YAML" .yaml)}

if [ ! -f "$FASTA" ] || [ ! -f "$MCOOL" ]; then
    echo "Missing $FASTA or the Hi-C map: run bash/unpack_resources.sh first." >&2
    exit 1
fi

# sherpa_env, unless it is already the active environment
if ! command -v sherpa >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate sherpa_env
fi

if [ ! -d "$KMERUS" ]; then
    sherpa kmerize -b "$BIN" -k 8 -g "$FASTA" -m "$MCOOL" -o "$REPO/resources/kmerus"
fi

# shellcheck disable=SC2086  # WORKERS and EXTRA are lists of options
sherpa run -f "$FASTA" -k "$KMERUS" -y "$YAML" -o "$OUTDIR" -N "$NAME" -A \
    ${WORKERS:+-w $WORKERS} ${EXTRA:-}
