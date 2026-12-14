#!/bin/bash
# One YAML on this machine, every physical core, inputs read in resources/, outputs in outputs/.
#
#   bash bash/run_local.sh                                     config/run/Lys2_LY.yaml, 5 kb
#   bash bash/run_local.sh config/run/Can1_LY.yaml             genome S288c-Can1, from the name
#   bash bash/run_local.sh config/run/Lys2_LY65x32.yaml 10kb
#   POINTS=64 bash bash/run_local.sh config/scan/Lys2_LY.yaml  sherpa scan -p 64
#
# Arguments: YAML [BIN]. The folder of the YAML picks the command (config/run, config/scan,
# config/grid), its name the genome: <donors>_<filament>... runs on S288c-<donors>.fa
# (Lys2-Can1_LY.yaml on S288c-Lys2-Can1.fa). BIN is a resolution of the Hi-C map (default 5kb);
# the kmerus is built the first time (a few seconds). Optional variables: GENOME (to override
# the one of the name), POINTS (-p of a scan, default 16), WORKERS (-w), NAME (-N), OUTDIR, EXTRA
# (more options: EXTRA="-n 100" for a quick try on 100 cells, EXTRA="-K" to keep the per-cell
# files). Run bash/unpack_resources.sh once before.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
YAML=$(readlink -f "${1:-$REPO/config/run/Lys2_LY.yaml}")
BIN=${2:-5kb}

STEM=$(basename "$YAML" .yaml)
GENOME=${GENOME:-S288c-${STEM%%_*}}          # the donors: what comes before the first "_"
case "$(basename "$(dirname "$YAML")")" in
    scan) CMD=(scan -p "${POINTS:-16}") ;;
    grid) CMD=(grid) ;;
    *)    CMD=(run) ;;
esac

# the genome sits in resources/genomes/ or one of its folders (lee2016/)
FASTA=$(find "$REPO/resources/genomes" -name "$GENOME.fa" -print -quit 2>/dev/null || true)
MCOOL=$REPO/resources/hicmap/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool
BIN_BP=$(( ${BIN%kb} * 1000 ))
KMERUS=$REPO/resources/kmerus/${GENOME}_kmerus_k8_${BIN_BP}bp_raw
OUTDIR=${OUTDIR:-$REPO/outputs/${CMD[0]}}
NAME=${NAME:-$STEM}

if [ -z "$FASTA" ] || [ ! -f "$MCOOL" ]; then
    echo "Missing resources/genomes/**/$GENOME.fa or the Hi-C map: run bash/unpack_resources.sh" \
         "first, or set GENOME." >&2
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

echo "sherpa ${CMD[*]} on $GENOME, $BIN: $YAML"
# shellcheck disable=SC2086  # WORKERS and EXTRA are lists of options
sherpa "${CMD[@]}" -f "$FASTA" -k "$KMERUS" -y "$YAML" -o "$OUTDIR" -N "$NAME" -A \
    ${WORKERS:+-w $WORKERS} ${EXTRA:-}
