# Copy to hpc/config.local.sh and edit. Paths must be visible on compute nodes.
export CONTAINER_RUNTIME=singularity
export PIXI_CACHE_DIR=/data/core-nrad-liebig/chemingw/INIM_NIPipeline
export CONTAINER_DIR=/data/core-nrad-liebig/chemingw/INIM_NIPipeline/containers
export SINGULARITY_CACHEDIR=/data/core-nrad-liebig/chemingw/INIM_NIPipeline/singularity-cache
# Default dataset; a BIDS_DIR set in the environment (e.g. for a test run) takes precedence.
export BIDS_DIR="${BIDS_DIR:-/replace/with/BIDS}"
export FS_LICENSE_DIR=/replace/with/freesurfer-license-directory
# LIT uses code/weights from its image. Unset an earlier external override.
unset LIT_REPO
# Optional only for an external compatible LIT checkout WITH model weights:
# export LIT_REPO=/project/software/LIT
# Lesion-tract overlap (hpc/tract_overlap.sbatch): T1w template in the space of the tract
# atlas, its brain mask, and a directory of probabilistic tract maps on that template's grid.
# export MNI_T1_TEMPLATE=/data/core-nrad-liebig/chemingw/INIM_NIPipeline/atlas/template_T1w.nii.gz
# export MNI_TEMPLATE_MASK=/data/core-nrad-liebig/chemingw/INIM_NIPipeline/atlas/template_brainmask.nii.gz
# export TRACT_DIR=/data/core-nrad-liebig/chemingw/INIM_NIPipeline/atlas/tract_probmaps
# export RESAMPLE_TRACTS=1   # needed for the 0.5 mm HCP1065 maps on a 1 mm template
# Preprocessing into a new BIDS dataset (hpc/preproc.sbatch; also uses MNI_T1_TEMPLATE and
# MNI_TEMPLATE_MASK above). Output BIDS directory; set in the environment by hpc/preproc_driver.py.
export PREPROC_OUT="${PREPROC_OUT:-/replace/with/BIDS_preproc}"
# HACA3+ targets: a directory with preprocessed <contrast>.nii.gz images (T1w, T2w, FLAIR, PDw) or a
# JSON file {"T1w": [theta1, theta2], ...}. Not needed with --skip-harmonization.
# export HACA3_TARGETS=/data/core-nrad-liebig/chemingw/INIM_NIPipeline/haca3_targets
# Flag images above this artifact score in the subject reports (no published cut-off; choose after a pilot).
# export ARTIFACT_THRESHOLD=
# Container built by pixi run prepare-preproc-image (default: $CONTAINER_DIR/inim-preproc-1.0.0.sif).
# export PREPROC_SIF=/path/to/inim-preproc-1.0.0.sif
