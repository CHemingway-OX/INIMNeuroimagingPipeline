# INIM Neuroimaging Pipeline

BIDS structural MRI processing: FastSurfer, LST-AI, FS-LIT inpainting, metrics and
HTML QC. Inputs follow `sub-*/ses-*/anat/`; derivatives stay below the BIDS root.
The pipeline supports Docker, SingularityCE and Apptainer. The supplied HPC
configuration targets SingularityCE 4.2 and the core-nrad-liebig Slurm partitions.

## Python environment

Linux x86-64, Python **3.11**, with the exact dependency builds in `pixi.lock`.
The manifest declares NumPy >=1.26,<2, SciPy >=1.11,<1.16, pandas >=2.1,<3,
nibabel >=5.2,<6, matplotlib-base >=3.8,<4, scikit-image >=0.22,<0.26 and
antspyx ==0.6.3 (imported as `ants`). Pixi resolves their native and Python
dependencies. GPU application libraries are supplied by the containers.

```bash
export PIXI_CACHE_DIR=/data/core-nrad-liebig/chemingw/INIM_NIPipeline
pixi install --locked
pixi run --locked check
pixi run --locked test
```

Commit the manifest and lockfile, not `.pixi/`. No dependency changes are needed
for the Singularity backend. A lockfile-format warning from newer Pixi is harmless.

## HPC setup (no GPU allocation needed)

From the updated repository on the HPC:

```bash
cp hpc/config.example.sh hpc/config.local.sh
# Edit BIDS_DIR and FS_LICENSE_DIR in hpc/config.local.sh.
# FS_LICENSE_DIR must contain your FreeSurfer license.txt.
source hpc/config.local.sh
mkdir -p "$PIXI_CACHE_DIR" "$SINGULARITY_CACHEDIR" "$CONTAINER_DIR" logs
pixi install --locked
pixi run --locked check
pixi run --locked test
pixi run --locked prepare-images
```

Image preparation downloads large images; run on a network-enabled node where
site policy allows container pulls. It does not request a GPU or submit a job.
Allow ample disk space for both the conversion cache and final images. If the
site requires conversion temporary files on project/scratch storage, set
`SINGULARITY_TMPDIR` to an existing writable directory with sufficient space.

The image preparation task pulls these versions by verified registry digest:

| Tool | Version | Default SIF filename |
| --- | --- | --- |
| FastSurfer | cuda-v2.4.2 | fastsurfer-2.4.2.sif |
| LST-AI | v1.2.0 | lst-ai-1.2.0.sif |
| FS-LIT | 0.5.0 | lit-0.5.0.sif |

Digests are recorded in `utils/container_runtime.py`. Preparation writes a JSON
source record and SHA-256 checksum beside each SIF and refuses to reuse an image
with a mismatched source record. Use `FASTSURFER_SIF`, `LST_SIF` or `LIT_SIF` to
use existing local images. `*_DOCKER_IMAGE` variables override registry sources
for preparation and Docker execution; prefer digests for reproducibility.

## Submit one subject when ready

No GPU diagnostic job is required before submission. From the repository root:

```bash
mkdir -p logs
sbatch hpc/struct.sbatch 001
# Longitudinal alternative: all available sessions of this subject together.
# sbatch hpc/struct.sbatch 001 --long
```

The processing template requests `jobs-gpu`, one full A100, eight CPUs,
32 GiB RAM and 2 hours. These are pilot resource requests, not measured needs.
Longitudinal FastSurfer alone took about 1:45 h for two sessions, so a full run
usually needs a longer `--time` (jobs-gpu allows 8 hours, `jobs-gpu-long` seven
days). Pass `--time` on submission after a pilot. Add
`--account=...` or other site-required submission options if necessary.
The default `testing` partition has only 15 minutes, so templates explicitly
choose a partition. No jobs are submitted by installation, image preparation,
environment checks or tests.

## Submit a cohort (GPU/CPU split)

`hpc/submit_cohort.sh` submits per subject a short GPU job and a CPU job, then
one dataset-wide report job:

```bash
hpc/submit_cohort.sh --subjects-file cohort.txt -- --long
hpc/submit_cohort.sh --subjects 394,395 --cpu-time 06:00:00 -- --long
hpc/submit_cohort.sh --all --dry-run          # preview; every sub-* in BIDS_DIR
```

| Stage (`struct_bids.sh --stage`) | Template | Work |
| --- | --- | --- |
| `gpu` | `hpc/struct.sbatch` (jobs-gpu, 1 A100) | FastSurfer segmentation, LST-AI segmentation, FS-LIT |
| `cpu` | `hpc/struct_cpu.sbatch` (jobs-cpu, 8 CPUs) | FastSurfer surfaces, LST-AI annotation |

Surface reconstruction takes most of the FastSurfer time but never uses the GPU
(for sub-394 with two sessions: about 8 min segmentation versus 1:40 h
surfaces), so the split frees the A100 after the segmentation. The LST-AI
annotation needs `aparc.DKTatlas+aseg.mapped.mgz`, which FastSurfer creates
with the surfaces, so it runs in the CPU job. Longitudinal processing runs the
steps of FastSurfer's `long_fastsurfer.sh` in the same order through
`Pipeline/fastsurfer_long_phase.sh`, because `long_fastsurfer.sh` itself cannot
be split. `--stage all` (the default) keeps the single-job behaviour; use
`--no-split` in `submit_cohort.sh` for that.

CPU task N starts only after GPU task N succeeded (`aftercorr`); CPU tasks whose
GPU task failed are cancelled. The report job starts after all CPU tasks ended
(`afterany`), so it covers the subjects that succeeded.

The subject list (one ID per line, `001` or `sub-001`, `#` comments allowed) is
validated against `BIDS_DIR` and frozen to `logs/cohort_<timestamp>.txt`, because
array task N reads line N. `--max-parallel` throttles concurrent GPU tasks; the
jobs-gpu QoS allows at most 4 A100 per user and the cluster has 8 in total, so
keep the default of 2 while others are queued. `--max-parallel-cpu` (default 8,
64 CPUs) throttles CPU tasks. List failed tasks with
`sacct -j <gpu id>,<cpu id> --state=FAILED,TIMEOUT,OUT_OF_MEMORY,CANCELLED -X`
and resubmit only those subjects; finished stages are skipped on rerun.

### Slowly expanding lesions (SEL)

Add `--SEL` to a longitudinal run (`-- --long --SEL`) for the deformation-based
SEL analysis ported from TWIN_MRI. It runs in the CPU job and needs scan dates in
`sub-<ID>/sub-<ID>_sessions.tsv` (`session_id`, `acq_time`). Method, inputs,
limitations and the standalone chronic lesion volumetry are described in
`Pipeline/longitudinal_lesion_research.md`. It is a research adaptation without
calibration: two visits yield candidates only.

## Process a cohort that lives on a workstation

`hpc/cohort_driver.py` runs on the workstation that holds the BIDS cohort (for
example WSL2) and streams it through the HPC, so HPC storage holds only a few
subjects at a time. The HPC never needs to reach the workstation. Per subject
it uploads T1w/FLAIR images, their JSON sidecars and `sub-<ID>_sessions.tsv`,
submits GPU job -> CPU job -> per-subject report, fetches the derivatives when the
report succeeded, verifies every file by SHA-256 and only then deletes the
subject from the HPC. SEL deformation fields (`syn_*Warp.nii.gz`) are not
fetched.

The workstation needs Python 3.8+, ssh with a key for `core-mgm` and a copy of
the script (for example this repository). Start it in `tmux` or `screen`:

```bash
python3 hpc/cohort_driver.py \
  --local-bids /mnt/e/COHORT/BIDS --local-out /mnt/e/COHORT/hpc_results \
  --remote-bids /data2/core-nrad-liebig/chemingw/INIM_NIPipeline/staging/COHORT \
  --all -- --long --SEL
python3 hpc/cohort_driver.py ... --status          # progress, job ids, failures
python3 hpc/cohort_driver.py ... --retry-failed    # queue failed subjects again
```

* `--remote-bids` must be a dedicated staging directory: the driver marks it
  and refuses a non-empty directory it did not create, because it deletes
  subjects there after fetching.
* `--local-out` receives `derivatives/...` as on the HPC plus
  `derivatives/structural_pipeline/metrics/cohort_structural_metrics.csv`
  (merged per-subject metrics) and per-subject QC in `qc/sub-<ID>/`. Driver state,
  log and Slurm logs are in `--local-out/.cohort_driver/`.
* `--max-gpu` (default 2) bounds subjects waiting for or using a GPU,
  `--max-on-hpc` (default 6) subjects with data on the HPC. Failed subjects keep
  their HPC data for inspection; after `--max-failed` (default 3) failures no
  new subjects start.
* Defaults `--gpu-time 08:00:00` (the jobs-gpu maximum) and `--cpu-time 06:00:00`.
  FS-LIT took 12-79 min per session in the pilot, depending on the image grid;
  LST-AI about 3-4 min per session.
* Sessions in which LST-AI finds no lesions are skipped by FS-LIT with a warning in the
  log; they have no inpainted image, and the QC report shows it as missing.
* FS-LIT runs on 1 mm isotropic inputs: finer T1w images are resampled first,
  because FS-LIT otherwise conforms to the smallest voxel size isotropically
  (0.31 mm in-plane T1w images exceeded 40 GB of GPU memory and the 8 h limit).
  `LIT_VOX_SIZE` in `hpc/config.local.sh` changes it (`native` keeps the input
  grid); `*_inpainting_input.json` records the sizes per session.
* `--reset sub-001,sub-005` processes finished or failed subjects again from
  scratch, e.g. after correcting scan dates: their HPC data is removed and the
  fetched results are moved to `.cohort_driver/reset_backup/<time>/`. Subjects
  with active jobs are refused (`scancel` first). Add `--status` to only reset.
* Scan dates for SEL: `hpc/make_sessions_tsv.py` writes every
  `sub-<ID>/sub-<ID>_sessions.tsv` from an Excel table with an ID column
  (`study-id`, values like `sub-1`) and `ses_1`, `ses_2`, ... date columns. IDs
  match the BIDS directories by number (`sub-1` -> `sub-001`). It is a dry run
  unless `--write` is given, keeps other columns of existing files and refuses
  implausible or unordered dates. It needs no extra Python packages:
  `python3 hpc/make_sessions_tsv.py --excel Sessions.xlsx --bids /mnt/e/COHORT/BIDS [--write]`
* `--exclude-sessions sub-072_ses-2` leaves unusable sessions out of future
  uploads (stored in the state, shown by `--status`, undone with
  `--include-sessions`); add `--reset` for subjects already processed.
* Head-first scans registered as feet first (`PatientPosition` `FFS` in the
  sidecar; images upside down): `hpc/fix_patient_position.py --bids ... --session
  sub-072_ses-2 [--write]` rotates the NIfTI header back, keeps a backup outside
  the BIDS tree and notes the correction in the sidecar. Check left/right against
  another session before processing, then use `--reset` for that subject.
* Before uploading, every `.nii.gz` is decompressed completely; subjects with a
  truncated image are `skipped` with the file named in `--status`.
* `--hold sub-072` leaves a subject out for now (status `held`, ignored by
  `--retry-failed`) until `--release sub-072`. Driver options belong before
  `--`; everything after it goes to `struct_bids.sh`.
* Stopping and restarting is safe: submitted subjects are picked up again, and
  unreachable ssh (VPN) is retried at the next poll.

Jobs inherit the cluster GPU allocation: the runtime forwards
`CUDA_VISIBLE_DEVICES` through Singularity's clean environment and uses `--nv`
only for GPU stages. Do not hard-code GPU indices. The pipeline runs in the
foreground under Slurm, and logs/status filenames include job identifiers.
Each container call is independent, so there are no fixed Docker instance names.

The processing job skips shared dataset-wide reports. After processing succeeds,
submit a CPU reporting job, replacing 12345 with the processing job ID:

```bash
sbatch --dependency=afterok:12345 hpc/report.sbatch --subjects 001
# Add --long here too if processing used --long.
```

For a completed cohort, omit `--subjects` to generate dataset-wide reports.
Run only one report job at a time because the summary CSV and HTML index are
shared. The report job uses FreeSurfer's `asegstats2table` inside the FastSurfer
image, so a separate host FreeSurfer install is unnecessary for Singularity.
An explicit `ASEGSTATS2TABLE` setting can still select a host executable.

## Local execution and runtime choices

```bash
source hpc/config.local.sh
pixi run --locked struct --bids-dir "$BIDS_DIR" \
  --fs-license-dir "$FS_LICENSE_DIR" --subjects 001 --threads 8
```

Run processing only inside an allocation on the HPC. The above is an invocation
example, not an instruction to process images on the login node.
`CONTAINER_RUNTIME` can be `singularity`, `apptainer`, or `docker` (the default
outside the HPC config). `--container-runtime singularity` also selects it.
FastSurfer and LST-AI support CPU mode; use `--cpu --skip-lit` because FS-LIT is
GPU-enabled in this pipeline. The longitudinal surface default is one parallel
job; budget its thread count against the Slurm allocation.

FS-LIT now uses code and weights packaged in its image; a separate checkout is
not required by default. Explicit `LIT_REPO` overrides must contain `run_lit.sh`,
`lit/inpaint_image.py`, and all three model weights under `weights/`. Such an
override replaces `/inpainting` and must match the selected image. The earlier
`LIT_IMAGE` variable is superseded by `LIT_DOCKER_IMAGE` / `LIT_SIF`.

Historical derivative folder names retain `_docker` for compatibility with
existing QC and metrics paths, even when processing uses Singularity.
Existing FastSurfer outputs will be reused: do not mix prior `latest` image
results with this pinned version without deciding how to handle that version
change. Use a fresh BIDS derivative location/cohort copy for the first pilot.

## Lesion-tract overlap in MNI space

`Pipeline/lesion_tract_overlap.py` registers a session's FLAIR to its T1w (rigid) and the
T1w to a T1w template in the space of the tract atlas (ANTs SyN), warps the LST-AI lesion mask with the same
transforms and intersects it with probabilistic tract maps. The template and the tract
atlas are not part of this repository; the tract maps (one NIfTI per tract) must lie on
the template grid.

Atlas and template preparation (internet node; the HCP1065 zip `hcp1065_avg_tracts_nifti.zip`
from the [atlas releases](https://github.com/data-others/atlas/releases) must be on the HPC):

```bash
pixi run --locked prepare-atlas --dest "$PIXI_CACHE_DIR/atlas" --tract-zip /path/to/hcp1065_avg_tracts_nifti.zip
```

This fetches the TemplateFlow `MNI152NLin2009aAsym` T1w template and brain mask, unpacks
the tract maps and prints the `config.local.sh` lines. The HCP1065 maps are binary masks
at 0.5 mm, so they need `--resample-tracts` (`RESAMPLE_TRACTS=1` on the HPC). That the
atlas and template share one space is assumed from the headers, so check an overlay.

```bash
pixi run --locked tract-overlap --bids-dir "$BIDS_DIR" --sub 001 --ses 01 \
  --template /path/to/template_T1w.nii.gz --template-mask /path/to/template_brainmask.nii.gz --tract-dir /path/to/tract_probmaps \
  --out-dir "$BIDS_DIR/derivatives/tract_overlap/sub-001/ses-01"
```

On the HPC use the CPU template (no GPU, no container). Set `MNI_T1_TEMPLATE`, `TRACT_DIR` and
optionally `MNI_TEMPLATE_MASK` in `hpc/config.local.sh`; it processes all sessions of a subject that have an
LST-AI mask and skips finished ones:

```bash
sbatch hpc/tract_overlap.sbatch 001
sbatch --dependency=afterok:12345 hpc/tract_overlap.sbatch 001   # after the CPU stage job
sbatch --array=1-20 hpc/tract_overlap.sbatch --subjects-file cohort.txt
```

Output per session: `*_tract_lesion_overlap.csv` (per tract: overlap volume, fraction of the
tract lesioned, fraction of the lesion inside the tract, number of touched lesion clusters;
probability-weighted columns and mean/max tract probability are added only for non-binary
tract maps), the MNI-space FLAIR, T1w and lesion mask, a JSON with native versus MNI lesion
and brain volume, and `*_qc.png` (registered T1w against the template with lesion and the
tract of largest overlap). The QC figure is written last; `tract_overlap.sbatch` skips a
session only when it exists. Run registrations inside an allocation (`--fast` uses the quick
ANTs preset). Check the QC figure before using the numbers. In the pilot the lesion volume
was about 1.7 times larger in MNI than natively, so compare volumes only within MNI space
until the brain-volume ratio in the JSON explains this.

### Tract overlap for a cohort that lives on a workstation

`hpc/tract_driver.py` is the companion of `cohort_driver.py` (same directory; copy both to the
workstation). It reads the LST-AI results that `cohort_driver.py` fetched into its `--local-out`,
uploads only the lesion mask and the skull-stripped T1w and FLAIR of each session to a
dedicated staging directory (use another one than for `cohort_driver.py`), runs
`hpc/tract_overlap.sbatch`, fetches `derivatives/tract_overlap/<sub>` into the same
`--local-out`, verifies every file by SHA-256 and deletes the subject from the HPC. Atlas and
template come from the HPC configuration (`hpc/config.local.sh`), so nothing else is uploaded.

```bash
python3 hpc/tract_driver.py --local-out /mnt/e/COHORT/hpc_results \
    --remote-bids /data2/core-nrad-liebig/chemingw/INIM_NIPipeline/staging/COHORT_tracts --all
python3 hpc/tract_driver.py ... --status      # progress and failures
python3 hpc/tract_driver.py ... --retry-failed
python3 hpc/tract_driver.py ... --reset 394   # recompute; old results go to .tract_driver/reset_backup/
python3 hpc/tract_driver.py ... -- --fast     # options for lesion_tract_overlap.py after "--"
```

Subjects whose sessions lack a lesion mask or the skull-stripped images in `temp/` are
skipped with the reason in the state (`<local-out>/.tract_driver/state.json`). Up to
`--max-on-hpc` subjects (default 10) are on the HPC at a time. A subject counts as finished
only if the job wrote a `*_qc.png`. Tests: `tests/test_tract_driver.py`.

## Preprocessing into a harmonized BIDS dataset

`Pipeline/preproc_bids.py` runs before the segmentation pipeline. It writes a **new** BIDS dataset
(never inside the input dataset) that can then be the input of `struct_bids.sh` / `cohort_driver.py`.
Only T1w, T2w, FLAIR and PDw images are processed (the contrasts HACA3+ supports); other modalities
and contrast-enhanced T1w (`ce-` entity or "gadolinium" in the name) are not carried over.

| Step | Tool | Where |
| --- | --- | --- |
| Artifact severity score of the raw image | [artifact_scoring](https://github.com/shays15/artifact_scoring) | container, GPU |
| N4 bias field correction | ANTs (antspyx) | pixi environment |
| Super-resolution, only 2D images with anisotropic voxels | [ECLARE](https://github.com/sremedios/eclare) | container, GPU |
| Rigid registration to MNI152NLin2009aAsym, 1 mm 192×224×192 | ANTs | pixi environment |
| Brain mask for QC (images are not skull-stripped) | [HD-BET](https://github.com/MIC-DKFZ/HD-BET) | container, GPU |
| Contrast harmonization of the head images, all images of a session as sources | [HACA3+](https://github.com/shays15/haca3-plus) | container, GPU |

* **Super-resolution** runs when the image is not declared `MRAcquisitionType: 3D` in its sidecar, the
  slice spacing is at least `--sr-min-slice` (1.5 mm) and slice/in-plane spacing is at least
  `--sr-min-ratio` (1.5). In-plane spacing finer than `--sr-inplane-res` (1 mm) is resampled to it
  first, because ECLARE upsamples to the in-plane resolution and the result goes to 1 mm anyway.
  ECLARE trains a network per image (self-supervised); budget GPU time per 2D image.
* **Registration**: every image is registered to the session's reference image (T1w if available,
  else the finest image), the reference to the template; both transforms are applied in one
  resampling onto the 192×224×192 grid that HACA3+ expects, centred on the template.
* **Harmonization** needs a target per contrast (`HACA3_TARGETS`): either a directory with
  preprocessed target images `T1w.nii.gz`, `T2w.nii.gz`, `FLAIR.nii.gz`, `PDw.nii.gz`, or a JSON file
  `{"T1w": [θ1, θ2], ...}` (optional `"eta"`, `"norm"`). To build image targets from a reference
  session (e.g. a good scan from the main scanner), run that subject with `--skip-harmonization` and
  copy its `derivatives/inim_preproc/.../*_space-MNI152NLin2009aAsym_desc-registered_<contrast>.nii.gz`
  into the target directory under the contrast name. Changing the targets later recomputes only the
  harmonization.
* **No skull stripping before HACA3+**: HACA3+ was trained on head images (it removes only the
  background outside the head itself). Skull-stripped input, as in version 1.0.0, gave patchy,
  implausible contrast even when an image was harmonized to itself, and θ values that barely separate
  the contrasts. Since 1.1.0 HACA3+ gets the registered head images and the outputs keep the skull;
  the HD-BET mask is kept in the derivatives for QC (brain volume, overlap with the template mask) and
  for downstream use. Sessions of 1.0.0 are recomputed on the next run (in an output directory that
  still holds their derivatives, N4, ECLARE and registration are reused; the workstation driver
  uploads only raw data, so there everything runs again: `--reset` the subjects). Image targets must
  be the registered head images (`desc-registered`; those of 1.0.0 are unchanged and can be used); θ
  targets must be rebuilt from 1.1.0 results.
* **θ in the reports** is the median over the non-background axial slices of HACA3+'s per-slice table
  (`haca3-*/*_sources.txt`, kept beside the harmonized images); empty slices all get the same code and
  are left out. Target θ (image mode) is HACA3+'s own code for the target image, from its target
  encoding; source and target codes are not interchangeable (see θ targets below). Results
  whose θ still included the empty slices (θ₁ identical for every image) are corrected without
  rerunning HACA3+: `pixi run --locked preproc-qc --out-dir OUT --bids-dir BIDS --template TEMPLATE
  --refresh-theta` (rewrites theta.json, the session records, sidecars and all reports).
* **Image targets are the supported way to harmonize.** A θ JSON works only with the θ and η that
  HACA3+ computes for a target image (`haca3-*/*_targets.txt`). The per-slice source codes
  (`*_sources.txt`, the θ in the reports) are encoded differently: in a self-harmonization test no
  summary of them (median, central slab, any 20-slice window) reproduced the target η, and cohort
  medians put T1w and FLAIR so close that harmonized T1w images got FLAIR contrast. Do not build θ
  targets from report values; JSON files from the first version of `make_haca3_theta_targets.py`
  (medians over a reference group) are wrong, and the pipeline warns about any θ JSON that lacks the
  provenance entry written by the current script.
* **θ JSON from image targets**: after a run with image targets, `python
  scripts/make_haca3_theta_targets.py --out-dir OUT --target-dir LOCAL_COPY_OF_TARGETS --output
  haca3_targets.json` writes HACA3+'s target codes of those images (median over the sessions, spread
  printed) and the targets' 95th percentile as `norm`. It gives the same harmonization as the image
  targets; the target directory must be byte-identical to the one on the HPC (checked by digest).
* **Output**: `sub-*/ses-*/anat/<input file name>.nii.gz` (harmonized head image, not skull-stripped, MNI grid) with
  the input sidecar plus `SkullStripped`, `Sources`, `SpatialReference` and `InimPreprocessing`
  (steps, super-resolution decision, θ, artifact score, container versions). `dataset_description.json`,
  `participants.tsv` and `sub-*_sessions.tsv` are copied. Intermediate images (N4, bias field, ECLARE,
  registered, brain mask), transforms and θ tables are under `derivatives/inim_preproc/sub-*/`.
* **QC**: `derivatives/inim_preproc/qc/sub-*/sub-*_preproc_qc.html` per subject (all sessions and
  contrasts, a single file): θ of every image in the HACA3+ contrast space as in Zuo et al. 2023
  ([doi:10.1016/j.compmedimag.2023.102285](https://doi.org/10.1016/j.compmedimag.2023.102285)), with
  the harmonization targets; artifact scores; per image raw, bias field, ECLARE, registration with the
  template brain outline, HD-BET mask, output and intensity histograms. Images above
  `ARTIFACT_THRESHOLD` are framed red and listed at the top, as are brain masks with implausible
  volume (outside 800–2200 ml) or Dice < 0.85 against the template brain mask. The artifact score has
  no published cut-off, so choose `ARTIFACT_THRESHOLD` after a pilot. The cohort report
  `derivatives/inim_preproc/qc/index.html` (θ scatter of all images, subject links) flags scores above
  median + 3·MAD of the same contrast in addition (`python3 hpc/preproc_common.py --preproc-dir ...`).

Setup on the HPC (internet node). The container is built from `hpc/singularity/inim-preproc.def`,
because HD-BET, ECLARE and HACA3+ publish no ready image; it needs `singularity build --fakeroot`
(otherwise build it elsewhere and set `PREPROC_SIF`). The template comes from `prepare-atlas`.

```bash
pixi run --locked prepare-preproc-image
# Pin the commits it records in containers/inim-preproc-1.0.0.json for later builds:
# pixi run --locked prepare-preproc-image --build-arg HACA3_PLUS_REF=<commit> --build-arg ARTIFACT_SCORING_REF=<commit>
# hpc/config.local.sh: MNI_T1_TEMPLATE, MNI_TEMPLATE_MASK, HACA3_TARGETS, optionally ARTIFACT_THRESHOLD
BIDS_DIR=/path/BIDS PREPROC_OUT=/path/BIDS_preproc sbatch hpc/preproc.sbatch 001
```

The job (`jobs-gpu`, one A100, 8 CPUs, 48 GiB, 8 h) processes all sessions of a subject and skips
complete sessions on rerun; a failed session does not stop the others, but the job then fails.
Resource requests are untested estimates; ECLARE dominates for subjects with 2D images.

### Preprocessing a cohort that lives on a workstation

`hpc/preproc_driver.py` works like `cohort_driver.py` (copy `hpc/` to the workstation; Python 3.8+,
no packages). Per subject it uploads only the T1w/T2w/FLAIR/PDw images and sidecars to
`<remote-bids>/rawdata`, runs `hpc/preproc.sbatch` with the output `<remote-bids>/preproc`, fetches
 the subject's results into `--local-out`, verifies them by SHA-256, removes the subject from the
HPC and rebuilds the cohort report.

```bash
python3 hpc/preproc_driver.py --local-bids /mnt/e/COHORT/BIDS --local-out /mnt/e/COHORT/BIDS_preproc \
    --remote-bids /data2/core-nrad-liebig/chemingw/INIM_NIPipeline/staging/COHORT_preproc --all
python3 hpc/preproc_driver.py ... --status
python3 hpc/preproc_driver.py ... --retry-failed
python3 hpc/preproc_driver.py ... --reset 394                 # results go to .preproc_driver/reset_backup/
python3 hpc/preproc_driver.py ... --exclude-sessions sub-072_ses-2
python3 hpc/preproc_driver.py ... -- --skip-harmonization      # options for preproc_bids.py after "--"
```

`--max-on-hpc` (default 4) bounds the subjects on the HPC, and so the GPUs requested at a time.
`--local-out` must not lie inside `--local-bids`. The state is in `<local-out>/.preproc_driver/`.
Tests: `tests/test_preproc.py` (fake container and fake ANTs steps; no imaging results are checked).

Caveats, verified only from the tools' source code, not on data: HACA3+ writes its result as
`<prefix>_harmonized_fusion.nii.gz` and θ only with `--save-intermediate` (per slice; the pipeline
averages slices with brain, assuming the third axis is axial). HACA3+ itself has no artifact output;
the artifact score comes from the separate artifact_scoring model of the same group. The container
build, GPU runs and scientific outputs still need a pilot on the HPC.


## Validation and provenance

`pixi run check` imports dependencies and checks entry-point help and Bash syntax.
`pixi run test` uses fake container executables to exercise GPU environment
handling, mounts, failure propagation, cross-sectional and longitudinal
orchestration, restart behavior, FS-LIT invocation and container-based metrics.
These tests require neither Singularity nor a GPU and never submit Slurm jobs.

Real SIF conversion, the site's GPU/driver integration and scientific outputs
still require validation on the HPC. A passing local test is not an end-to-end
imaging validation. Full container processing has not been run as part of this
conversion.

`SOURCE_PROVENANCE.json` records the original TWIN_MRI working-tree hashes and
Git HEAD before the extraction and subsequent portability edits. No datasets,
licenses or model weights are stored in this repository. The original TWIN_MRI
repository is unchanged.

References: [SingularityCE 4.2](https://docs.sylabs.io/guides/4.2/user-guide/),
[FastSurfer](https://github.com/Deep-MI/FastSurfer),
[Slurm GPU resources](https://slurm.schedmd.com/gres.html).
