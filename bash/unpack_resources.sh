#!/usr/bin/env bash
# Unpack the archives of resources/ in place (see resources/README.md):
#
#   resources/genomes/*.fa            genomes (+ lee2016/)
#   resources/hicmap/*.mcool          Hi-C map, 1-40 kb
#   resources/kmerus/                 written by `sherpa kmerize`
#
# With --all, also the raw Hi-C contacts and the genome they were aligned on (~285 MB unpacked),
# which no command needs: they are only there to rebuild the map
# (scratch/hic_scripts/rebuild_hic.py). Needs 7z (p7zip). Safe to run twice: existing files are kept.
set -euo pipefail

RES="$(cd "$(dirname "${BASH_SOURCE[0]}")/../resources" && pwd)"

if ! command -v 7z >/dev/null 2>&1; then
    echo "7z not found. Install p7zip: sudo apt install p7zip-full  |  brew install p7zip" >&2
    exit 1
fi

# the archive holds S288c_genomes/: unpack it aside, then move its content into genomes/
TMP="$(mktemp -d "$RES/.unpack.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
7z x -y "$RES/S288c_genomes.7z" -o"$TMP" >/dev/null
(cd "$TMP/S288c_genomes" && find . -type f) | while read -r f; do
    if [ ! -e "$RES/genomes/$f" ]; then          # keep a file already there
        mkdir -p "$(dirname "$RES/genomes/$f")"
        mv "$TMP/S288c_genomes/$f" "$RES/genomes/$f"
    fi
done

7z x -y -aos "$RES/hicmap/AD265_AD266_S288c_1kb.7z" -o"$RES/hicmap" >/dev/null
if [ "${1:-}" = "--all" ]; then
    7z x -y -aos "$RES/hicmap/AD265_AD266_raw.7z" -o"$RES/hicmap" >/dev/null
    7z x -y -aos "$RES/hicmap/S288c_DSB_chr3_rDNA.7z" -o"$RES/hicmap" >/dev/null
fi
mkdir -p "$RES/kmerus"

echo "Resources ready in $RES:"
ls "$RES/genomes" "$RES/hicmap"
