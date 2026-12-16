#!/bin/bash
#SBATCH --account=core-nrad-liebig
#SBATCH --job-name=inim-preproc
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
# Preprocessing of the anatomical images of one subject into a new BIDS dataset
# (N4, ECLARE for 2D images, rigid MNI registration, HD-BET, HACA3+, QC report):
#   sbatch hpc/preproc.sbatch SUBJECT [preproc_bids.py options]
#   sbatch --array=1-N%K hpc/preproc.sbatch --subjects-file FILE [options]
# Needs BIDS_DIR (input), PREPROC_OUT (output BIDS directory), MNI_T1_TEMPLATE and HACA3_TARGETS
# (or --skip-harmonization); see hpc/config.example.sh. Finished sessions are skipped on rerun.
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source hpc/config.local.sh
source hpc/subject.sh
: "${BIDS_DIR:?Set BIDS_DIR}" "${PREPROC_OUT:?Set PREPROC_OUT}" "${MNI_T1_TEMPLATE:?Set MNI_T1_TEMPLATE}"
resolve_subject "$@"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$SLURM_CPUS_PER_TASK"
pixi run --locked preproc --bids-dir "$BIDS_DIR" --out-dir "$PREPROC_OUT" --subjects "$SUBJECT" \
    --template "$MNI_T1_TEMPLATE" ${MNI_TEMPLATE_MASK:+--template-mask "$MNI_TEMPLATE_MASK"} \
    ${HACA3_TARGETS:+--haca3-targets "$HACA3_TARGETS"} \
    ${ARTIFACT_THRESHOLD:+--artifact-threshold "$ARTIFACT_THRESHOLD"} \
    --run-id "${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}" "${PIPELINE_ARGS[@]}"
