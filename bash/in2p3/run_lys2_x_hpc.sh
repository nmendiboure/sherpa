#!/bin/bash
#SBATCH --job-name=genomatch_optim
#SBATCH --output=output_%j.log
#SBATCH --error=error_%j.log
#SBATCH --nodes=2
#SBATCH --ntasks=40
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:10:00
#SBATCH --partition=hpc

set -euo pipefail

# --- 1. PATH CONFIGURATION ---

# Input files on /sps
YAML=/sps/lbmc/nmendibo/genomatch-src/yaml/Lys2-X-lite.yaml
FASTA=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2.fa
KMERUS=/sps/lbmc/nmendibo/genomatch-data/inputs/S288c-Lys2_kmerus_k8_5000bp.npz
MAINPY=/sps/lbmc/nmendibo/genomatch-src/src/genomatch/main.py

EXISTING_PARAMS_LIST=(
    "/sps/lbmc/nmendibo/genomatch-data/inputs/parameters-space-merged-150925.tsv"
)

# Directory for FINAL and PERMANENT results on /sps
FINAL_OUTDIR="/sps/lbmc/nmendibo/genomatch-data/outputs"
JOBID="${SLURM_JOB_ID:-manual_$$}"
JOB_OUTDIR="${FINAL_OUTDIR}/job_${JOBID}"
mkdir -p "${JOB_OUTDIR}"

# --- FAST LOCAL STORAGE STRATEGY ---
# Prioriser les stockages les plus rapides disponibles
STORAGE_OPTIONS=(
    "${TMPDIR}"           # Premier choix : TMPDIR du job
    "/dev/shm"           # Deuxième choix : RAM disk (si disponible)
    "/tmp"               # Troisième choix : disque local
    "/scratch"           # Quatrième choix : scratch local
)

TMPBASE=""
for storage in "${STORAGE_OPTIONS[@]}"; do
    if [[ -n "${storage}" && -d "${storage}" && -w "${storage}" ]]; then
        # Vérifier l'espace disponible (au moins 1GB)
        available_kb=$(df --output=avail "${storage}" | tail -n1)
        if [[ ${available_kb} -gt 1048576 ]]; then  # 1GB en KB
            TMPBASE="${storage}"
            break
        fi
    fi
done

if [[ -z "${TMPBASE}" ]]; then
    echo "ERROR: No suitable fast storage found"
    exit 1
fi

echo "Using fast storage: ${TMPBASE} ($(df -h "${TMPBASE}" | tail -n1 | awk '{print $4}') available)"
NODE_SCRATCH_WORKDIR="$(mktemp -d "${TMPBASE}/genomatch_${USER}_${JOBID}_XXXX" 2>/dev/null || true)"

if [[ -z "${NODE_SCRATCH_WORKDIR}" || ! -d "${NODE_SCRATCH_WORKDIR}" ]]; then
  echo "ERROR: cannot create local scratch in ${TMPBASE}."
  exit 1
fi

# Répertoire pour la collecte finale (sur stockage partagé)
COLLECTION_DIR="${FINAL_OUTDIR}/temp_collection_${JOBID}"
mkdir -p "${COLLECTION_DIR}"

# Créer un sous-répertoire unique par processus MPI pour éviter les conflits
MPI_RANK="${SLURM_PROCID:-0}"
MPI_LOCAL_RANK="${SLURM_LOCALID:-0}"
HOSTNAME=$(hostname -s)

# Répertoire de travail unique pour ce processus MPI
PROCESS_WORKDIR="${NODE_SCRATCH_WORKDIR}/rank_${MPI_RANK}_local_${MPI_LOCAL_RANK}"
mkdir -p "${PROCESS_WORKDIR}"

echo "Node ${HOSTNAME}, MPI rank ${MPI_RANK} using: ${PROCESS_WORKDIR}"

# Fichier de statut pour ce processus
STATUS_FILE="${COLLECTION_DIR}/status_${HOSTNAME}_rank_${MPI_RANK}.txt"
echo "STARTED" > "${STATUS_FILE}"
echo "hostname: ${HOSTNAME}" >> "${STATUS_FILE}"
echo "MPI_rank: ${MPI_RANK}" >> "${STATUS_FILE}"
echo "local_rank: ${MPI_LOCAL_RANK}" >> "${STATUS_FILE}"
echo "workdir: ${PROCESS_WORKDIR}" >> "${STATUS_FILE}"
echo "start_time: $(date -Is)" >> "${STATUS_FILE}"

# Fonction de collecte des résultats par processus
collect_results() {
    local exit_code=$1

    if [[ -d "${PROCESS_WORKDIR}" && -n "$(ls -A "${PROCESS_WORKDIR}" 2>/dev/null || true)" ]]; then
        echo "Rank ${MPI_RANK} on ${HOSTNAME}: Collecting results..."

        # Créer un répertoire unique pour ce processus dans la collection
        PROCESS_COLLECTION_DIR="${COLLECTION_DIR}/results_${HOSTNAME}_rank_${MPI_RANK}"
        mkdir -p "${PROCESS_COLLECTION_DIR}"

        # Copie rapide vers le stockage partagé
        rsync -avh --no-g --no-p "${PROCESS_WORKDIR}/" "${PROCESS_COLLECTION_DIR}/" || {
            echo "WARNING: Failed to collect results from rank ${MPI_RANK}"
            echo "COLLECT_FAILED" >> "${STATUS_FILE}"
            return 1
        }

        echo "COLLECTED" >> "${STATUS_FILE}"
        echo "collection_time: $(date -Is)" >> "${STATUS_FILE}"
    else
        echo "Rank ${MPI_RANK}: No results to collect"
        echo "NO_RESULTS" >> "${STATUS_FILE}"
    fi

    # Nettoyer le stockage local rapide immédiatement après collecte
    if [[ ${exit_code} -eq 0 ]]; then
        echo "Rank ${MPI_RANK}: Cleaning up fast local storage"
        rm -rf -- "${PROCESS_WORKDIR}" 2>/dev/null || true
        echo "CLEANED" >> "${STATUS_FILE}"
    else
        echo "Rank ${MPI_RANK}: Preserving local storage for debugging: ${PROCESS_WORKDIR}"
        echo "PRESERVED" >> "${STATUS_FILE}"
    fi

    echo "end_time: $(date -Is)" >> "${STATUS_FILE}"
    echo "exit_code: ${exit_code}" >> "${STATUS_FILE}"
}

# Activate Conda env
CONDA_ROOT="/pbs/home/n/nmendiboure/miniforge3"
if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
    conda activate genomatch_env
else
    echo "WARNING: conda.sh not found at ${CONDA_ROOT}; continuing without activation"
fi

# --- EXECUTE THE COMPUTATION WITH LOCAL FAST STORAGE ---
echo "Starting genomatch simulation - MPI rank ${MPI_RANK} on node ${HOSTNAME}..."

# Build the -E arguments
E_ARGS=()
for param_file in "${EXISTING_PARAMS_LIST[@]}"; do
    E_ARGS+=("-E" "${param_file}")
done

# Exécution avec stockage local ultra-rapide pour les IOPS
echo "COMPUTING" >> "${STATUS_FILE}"
mpiexec --bind-to core --map-by core -n "${SLURM_NTASKS}" python3 $MAINPY run \
        -f $FASTA \
        -k $KMERUS \
        -y $YAML \
        -o "${PROCESS_WORKDIR}" \
        -A \
        -P datasets \
        -C \
        --combinatorial \
        "${E_ARGS[@]}"

computation_status=$?

# Collecter immédiatement les résultats de ce processus
collect_results ${computation_status}

if [[ ${computation_status} -ne 0 ]]; then
    echo "Python script failed with exit code ${computation_status} on rank ${MPI_RANK}"
    exit "${computation_status}"
fi

# --- CONSOLIDATION FINALE (uniquement par le processus maître) ---
if [[ "${MPI_RANK}" == "0" ]]; then
    echo "Master process (rank 0) starting final consolidation..."

    # Attendre que tous les processus MPI terminent et collectent leurs résultats
    echo "Waiting for all MPI processes to complete collection..."

    # Surveillance active des statuts
    max_wait=300  # 5 minutes maximum
    wait_count=0
    all_done=false

    while [[ ${wait_count} -lt ${max_wait} && "${all_done}" == "false" ]]; do
        sleep 5
        wait_count=$((wait_count + 5))

        # Compter les processus qui ont terminé
        completed_count=$(find "${COLLECTION_DIR}" -name "status_*.txt" -exec grep -l "COLLECTED\|NO_RESULTS\|COLLECT_FAILED" {} \; 2>/dev/null | wc -l)
        expected_count=${SLURM_NTASKS}

        echo "Progress: ${completed_count}/${expected_count} processes completed collection"

        if [[ ${completed_count} -ge ${expected_count} ]]; then
            all_done=true
        fi
    done

    if [[ "${all_done}" == "false" ]]; then
        echo "WARNING: Timeout waiting for all processes to complete. Proceeding with available results."
    fi

    echo "Consolidating all collected results into final location..."

    # Parcourir tous les répertoires de résultats collectés
    result_count=0
    for result_dir in "${COLLECTION_DIR}"/results_*; do
        if [[ -d "${result_dir}" ]]; then
            echo "Consolidating: $(basename "${result_dir}")"
            rsync -avh --no-g --no-p "${result_dir}/" "${JOB_OUTDIR}/" || {
                echo "WARNING: Failed to consolidate $(basename "${result_dir}")"
            }
            result_count=$((result_count + 1))
        fi
    done

    echo "Consolidated results from ${result_count} processes"

    # Nettoyage du répertoire de collecte temporaire
    echo "Cleaning up temporary collection directory..."
    rm -rf "${COLLECTION_DIR}"

    # Créer un résumé final
    echo "=== JOB SUMMARY ===" > "${JOB_OUTDIR}/job_summary_${JOBID}.txt"
    echo "Job ID: ${JOBID}" >> "${JOB_OUTDIR}/job_summary_${JOBID}.txt"
    echo "Total MPI tasks: ${SLURM_NTASKS}" >> "${JOB_OUTDIR}/job_summary_${JOBID}.txt"
    echo "Nodes used: ${SLURM_NNODES:-2}" >> "${JOB_OUTDIR}/job_summary_${JOBID}.txt"
    echo "Results consolidated from: ${result_count} processes" >> "${JOB_OUTDIR}/job_summary_${JOBID}.txt"
    echo "Completion time: $(date -Is)" >> "${JOB_OUTDIR}/job_summary_${JOBID}.txt"

    echo "Job finished successfully. Final results are in ${JOB_OUTDIR}"
    echo "Summary: ${JOB_OUTDIR}/job_summary_${JOBID}.txt"
fi

exit 0