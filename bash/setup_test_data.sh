#!/usr/bin/env bash
# Unpack the test data of the repository into one data folder, the layout every
# README example and every PyCharm configuration (.run/) expects:
#
#   $SHERPA_DATA/S288c_genomes/*.fa         genomes (+ lee2016/)
#   $SHERPA_DATA/hic/*.mcool                Hi-C map, 1-40 kb
#   $SHERPA_DATA/kmerus/                    written by `sherpa kmerize`
#   $SHERPA_DATA/outputs/                   written by `sherpa run`
#
# SHERPA_DATA defaults to ~/sherpa-data. Needs 7z (p7zip). Safe to run twice.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${SHERPA_DATA:-$HOME/sherpa-data}"

if ! command -v 7z >/dev/null 2>&1; then
    echo "7z not found. Install p7zip: sudo apt install p7zip-full  |  brew install p7zip" >&2
    exit 1
fi

mkdir -p "$DATA/hic" "$DATA/kmerus" "$DATA/outputs"
7z x -y -aos "$REPO/test_data/S288c_genomes.7z" -o"$DATA" >/dev/null
7z x -y -aos "$REPO/test_data/AD265_AD266_mcool.7z" -o"$DATA/hic" >/dev/null

echo "Test data ready in $DATA:"
ls "$DATA" "$DATA/S288c_genomes" "$DATA/hic"
