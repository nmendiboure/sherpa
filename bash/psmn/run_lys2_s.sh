#!/bin/bash
#SBATCH --job-name=genomatch_job                      # Job name
#SBATCH --output=output_%j.log                        # Standard output log (%j is replaced with the jobID)
#SBATCH --error=error_%j.log                          # Standard error log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24   # was 48 MPI ranks on 2 nodes: one node now; to use more, split the study (--n-shards, --n-parts)
#SBATCH --hint=nomultithread   # one worker per physical core
#SBATCH --nodes=1
#SBATCH --mem=60G
#SBATCH --time=0-00:10:00                             # Time limit (D-HH:MM:SS, adjust as needed)
#SBATCH --partition=Cascade                              # Partition to use

# Set home directory and data directories

GM_INDIR=/home/nmendibo/Documents/sherpa-data/inputs
GM_OUTDIR=/home/nmendibo/Documents/sherpa-data/outputs
GM_SRC=/home/nmendibo/Documents/sherpa-src/sherpa

YAML=$GM_SRC/yaml/Lys2-LY-X.yaml
FASTA=$GM_INDIR//S288c-Lys2.fa
KMERUS=$GM_INDIR/S288c-Lys2_kmerus_k8_5000bp_raw

export NUMEXPR_MAX_THREADS=64

module load conda
CONDA_ROOT=/scratch/Cascade/nmendibo/miniforge3/
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate genomatch_env

# Log some useful information
echo "Job started on $(hostname) at $(date)"
echo "Running ${SLURM_CPUS_PER_TASK} workers"

# Run the script
python3 -m sherpa run \
  -f $FASTA \
  -k $KMERUS \
  -y $YAML \
  -o $GM_OUTDIR \
  -A \
  -w "${SLURM_CPUS_PER_TASK}" \
  -C


# Verify the exit status of the sherpa command
if [ $? -ne 0 ]; then
    echo "genomatch run command failed. Exiting."
    exit 1
fi

echo "Run script of homology search complete."
