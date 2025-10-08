#!/bin/bash
# parallel_smash_bros_melee.sh — simple GNU Parallel launcher for genomatch variants
# One process per dataset

set -euo pipefail

# ---------- CPU / Parallel ----------
CPU=16                  # number of concurrent jobs

# ---------- Paths ----------
DOCUMENTS=/home/adminico/Documents
INPUTS=$DOCUMENTS/projects-data/genomatch/inputs
YAML=$DOCUMENTS/projects-src/genomatch/yaml
OUTDIR=$DOCUMENTS/projects-data/genomatch/outputs/variants2
MAINPY=$DOCUMENTS/projects-src/genomatch/src/genomatch/main.py

# Create output directory if it doesn't exist
mkdir -p "$OUTDIR"


# Genomes / indices
FASTA_LYS2=$INPUTS/S288c-Lys2.fa
FASTA_LYS2_CAN1=$INPUTS/S288c-Lys2-Can1.fa
FASTA_CAN1=$INPUTS/S288c-Can1.fa
FASTA_LYS2_L200=$INPUTS/S288c-Lys2-L200.fa
FASTA_LYS2_L600=$INPUTS/S288c-Lys2-L600.fa

KMERUS_LYS2=$INPUTS/S288c-Lys2_kmerus_k8_5000bp.npz
KMERUS_LYS2_CAN1=$INPUTS/S288c-Lys2-Can1_kmerus_k8_5000bp.npz
KMERUS_CAN1=$INPUTS/S288c-Can1_kmerus_k8_5000bp.npz
KMERUS_LYS2_L200=$INPUTS/S288c-Lys2-L200_kmerus_k8_5000bp.npz
KMERUS_LYS2_L600=$INPUTS/S288c-Lys2-L600_kmerus_k8_5000bp.npz


# YAML variants (keep your naming)
YAML_LYS2__LY=$YAML/Lys2-LY.yaml
YAML_LYS2__L=$YAML/variants/Lys2-L.yaml
YAML_LYS2__L500=$YAML/variants/Lys2-L500.yaml
YAML_LYS2__LY65x32=$YAML/variants/Lys2-LY65x32.yaml
YAML_LYS2__LY130x16=$YAML/variants/Lys2-LY130x16.yaml
YAML_LYS2__LY260x8=$YAML/variants/Lys2-LY260x8.yaml
YAML_LYS2__LY520x4=$YAML/variants/Lys2-LY520x4.yaml
YAML_LYS2__LY1040x2=$YAML/variants/Lys2-LY1040x2.yaml
YAML_LYS2__TY1LTRLY=$YAML/variants/Lys2-Ty1LTR-LY.yaml

YAML_LYS2_CAN1__LY=$YAML/variants/Lys2_Can1-LY.yaml
YAML_LYS2_L200__LY=$YAML/variants/Lys2_L200-LY.yaml
YAML_LYS2_L600__LY=$YAML/variants/Lys2_L600-LY.yaml

YAML_CAN1__LY=$YAML/variants/Can1-LY.yaml


# ---------- Conda env ----------
# shellcheck disable=SC1090
source ~/miniforge3/etc/profile.d/conda.sh
conda activate genomatch_env

# ---------- Build command list (one line = one dataset run) ----------
CMDS_FILE="$(mktemp -t genomatch_cmds.XXXXXX)"
trap 'rm -f "$CMDS_FILE"' EXIT

DATESTAMP=$(date +%Y-%m-%d)
BASE_PREFIX="mpiexec --bind-to core --map-by core -np $CPU python3 $MAINPY run"
BASE_SUFFIX="-o $OUTDIR -A -K -P cells"


$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__LY        -N "$DATESTAMP-Lys2-LY"        $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__L         -N "$DATESTAMP-Lys2-L"         $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__L500      -N "$DATESTAMP-Lys2-L500"      $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__LY65x32   -N "$DATESTAMP-Lys2-LY65x32"   $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__LY130x16  -N "$DATESTAMP-Lys2-LY130x16"  $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__LY260x8   -N "$DATESTAMP-Lys2-LY260x8"   $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__LY520x4   -N "$DATESTAMP-Lys2-LY520x4"   $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__LY1040x2  -N "$DATESTAMP-Lys2-LY1040x2"  $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2       -k $KMERUS_LYS2       -y $YAML_LYS2__TY1LTRLY  -N "$DATESTAMP-Lys2-Ty1LTR-LY" $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_CAN1       -k $KMERUS_CAN1       -y $YAML_CAN1__LY        -N "$DATESTAMP-Can1-LY"        $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2_CAN1  -k $KMERUS_LYS2_CAN1  -y $YAML_LYS2_CAN1__LY   -N "$DATESTAMP-Lys2_Can1-LY"   $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2_L200  -k $KMERUS_LYS2_L200  -y $YAML_LYS2_L200__LY   -N "$DATESTAMP-Lys2_L200-LY" $BASE_SUFFIX
$BASE_PREFIX -f $FASTA_LYS2_L600  -k $KMERUS_LYS2_L600  -y $YAML_LYS2_L600__LY    -N "$DATESTAMP-Lys2_L600-LY" $BASE_SUFFIX

