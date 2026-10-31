#!/bin/bash
#SBATCH --account=core-nrad-liebig
#SBATCH --job-name=inim-tract
#SBATCH --partition=jobs-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
# Lesion-tract overlap in MNI space (CPU only, no container). Run after LST-AI succeeded:
#   sbatch hpc/tract_overlap.sbatch SUBJECT [lesion_tract_overlap.py options]
#   sbatch --array=1-N hpc/tract_overlap.sbatch --subjects-file FILE [options]
# Processes every session of the subject that has an LST-AI lesion mask.
# Needs MNI_T1_TEMPLATE, TRACT_DIR and optionally MNI_TEMPLATE_MASK (see hpc/config.example.sh).
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source hpc/config.local.sh
source hpc/subject.sh
: "${BIDS_DIR:?Set BIDS_DIR}" "${MNI_T1_TEMPLATE:?Set MNI_T1_TEMPLATE}" "${TRACT_DIR:?Set TRACT_DIR}"
resolve_subject "$@"
sub="${SUBJECT#sub-}"
lst_dir="${LST_DIR:-$BIDS_DIR/derivatives/lst-ai-v1.2.0_docker}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$SLURM_CPUS_PER_TASK"
found=0
for ses_dir in "$lst_dir/sub-$sub"/ses-*; do
    [[ -d "$ses_dir" ]] || continue
    ses="${ses_dir##*/ses-}"
    [[ -f "$ses_dir/anat/sub-${sub}_ses-${ses}_space-FLAIR_label-lesion_mask.nii.gz" ]] || continue
    found=1
    out="$BIDS_DIR/derivatives/tract_overlap/sub-$sub/ses-$ses"
    # The QC figure is written last, so a session without it is (re)computed.
    [[ -f "$out/sub-${sub}_ses-${ses}_qc.png" ]] && { echo "ses-$ses done, skipping"; continue; }
    pixi run --locked tract-overlap --bids-dir "$BIDS_DIR" --lst-dir "$lst_dir" --sub "$sub" --ses "$ses" \
        --template "$MNI_T1_TEMPLATE" ${MNI_TEMPLATE_MASK:+--template-mask "$MNI_TEMPLATE_MASK"} --tract-dir "$TRACT_DIR" --out-dir "$out" ${RESAMPLE_TRACTS:+--resample-tracts} "${PIPELINE_ARGS[@]}"
done
[[ "$found" -eq 1 ]] || { echo "No LST-AI lesion mask found for sub-$sub in $lst_dir" >&2; exit 1; }
