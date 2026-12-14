#!/bin/bash
# Rebin the raw AD265 + AD266 Hi-C pairs (graal format) at another resolution with hicstuff.
# Only needed to rebuild a Hi-C map: the .mcool of resources/hicmap/ already holds 1 to 40 kb.
#
#   bash bash/unpack_resources.sh --all          once: unpacks the raw pairs into resources/hicmap/
#   bash bash/hicstuff_rebin.sh 20kb
#
# Needs hicstuff: pip install -e ".[hic]".

set -euo pipefail

HIC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../resources/hicmap" && pwd)"
BINNING=${1:-20kb}
PAIRS=$HIC/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20.txt

if [ ! -f "$PAIRS" ]; then
    echo "Missing $PAIRS: run bash/unpack_resources.sh --all first." >&2
    exit 1
fi

hicstuff rebin "$PAIRS" "$HIC/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_${BINNING}" \
    -b "$BINNING" \
    -f "$HIC/fragments_list_S288c_chr3_DpnIIHinfI.txt" \
    -c "$HIC/info_contigs_S288c_chr3_DpnIIHinfI.txt" \
    -F
