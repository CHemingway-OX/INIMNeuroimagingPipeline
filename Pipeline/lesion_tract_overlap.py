"""Overlap of an LST-AI lesion mask with probabilistic white-matter tracts in MNI space.

Registration chain: FLAIR -> T1w of the same session (rigid, mutual information), then
T1w -> MNI T1w template (rigid + affine + SyN). The lesion mask is carried through both
steps and intersected with every probabilistic tract map found in --tract-dir (one NIfTI
per tract, values in [0, 1] or 0-100). The template must be the space the tract atlas
lives in, and the tract maps must be on the template grid.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ants
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage


def first_existing(*paths: Path) -> Path:
    return next((path for path in paths if path.is_file()), paths[0])


def session_paths(bids_dir: Path, lst_dir: Path, sub: str, ses: str) -> dict[str, Path]:
    prefix = f"sub-{sub}_ses-{ses}"
    lst_ses = lst_dir / f"sub-{sub}" / f"ses-{ses}"
    raw = bids_dir / f"sub-{sub}" / f"ses-{ses}" / "anat"
    temp = lst_ses / "temp"
    return {
        "flair": raw / f"{prefix}_FLAIR.nii.gz",
        "t1": raw / f"{prefix}_T1w.nii.gz",
        "flair_stripped": first_existing(temp / f"{prefix}_space-flair_desc-stripped_FLAIR.nii.gz",
                                         temp / f"{prefix}_space-FLAIR_desc-stripped_FLAIR.nii.gz"),
        "t1_stripped": temp / f"{prefix}_space-t1w_desc-stripped_T1w.nii.gz",
        "lesion": lst_ses / "anat" / f"{prefix}_space-FLAIR_label-lesion_mask.nii.gz",
    }


def register_to_template(flair: ants.ANTsImage, t1: ants.ANTsImage, template: ants.ANTsImage,
                         out_prefix: Path, fast: bool) -> tuple[list[str], dict]:
    """Return the transform list FLAIR -> template (ANTs order) and both registration results."""
    flair_to_t1 = ants.registration(fixed=t1, moving=flair, type_of_transform="Rigid",
                                    aff_metric="mattes", outprefix=f"{out_prefix}flair2t1_", verbose=False)
    t1_to_mni = ants.registration(fixed=template, moving=t1,
                                  type_of_transform="antsRegistrationSyNQuick[s]" if fast else "SyN",
                                  outprefix=f"{out_prefix}t12mni_", verbose=False)
    transforms = t1_to_mni["fwdtransforms"] + flair_to_t1["fwdtransforms"]
    return transforms, {"flair_to_t1": flair_to_t1, "t1_to_mni": t1_to_mni}


def load_tract(path: Path, template_img: nib.Nifti1Image, resample: bool) -> np.ndarray:
    img = nib.load(str(path))
    if img.shape != template_img.shape or not np.allclose(img.affine, template_img.affine, atol=1e-3):
        if not resample:
            raise ValueError(f"{path.name} is not on the template grid; use --resample-tracts")
        # World-coordinate resampling; trilinear interpolation turns binary masks into partial-volume fractions.
        img = resample_from_to(img, (template_img.shape, template_img.affine), order=1)
    prob = np.asarray(img.dataobj, dtype=np.float32)
    if prob.max() > 1.0:
        prob = prob / 100.0
    return np.clip(prob, 0.0, 1.0)


def tract_overlap(lesion: np.ndarray, tract_files: list[Path], template_img: nib.Nifti1Image,
                  threshold: float, resample: bool) -> tuple[pd.DataFrame, bool]:
    """Per-tract overlap table and whether all tract maps are binary (then no probability columns)."""
    voxel_mm3 = float(np.prod(template_img.header.get_zooms()[:3]))
    lesion_bool = lesion > 0
    n_lesion = int(lesion_bool.sum())
    clusters, _ = ndimage.label(lesion_bool)
    binary_only = True
    rows = []
    for path in tract_files:
        prob = load_tract(path, template_img, resample)
        binary_only &= bool(np.all((prob == 0) | (prob == 1)))
        binary = prob >= threshold

        tract_vol = float(prob.sum()) * voxel_mm3
        overlap_vol = float(prob[lesion_bool].sum()) * voxel_mm3
        n_bin = int(binary.sum())
        n_both = int((binary & lesion_bool).sum())
        rows.append({
            "group": path.parent.name,
            "tract": path.name.removesuffix(".nii.gz").removesuffix(".nii"),
            "tract_volume_prob_mm3": tract_vol,
            "overlap_volume_prob_mm3": overlap_vol,
            "fraction_tract_lesioned_prob": overlap_vol / tract_vol if tract_vol else np.nan,
            "tract_volume_mm3": n_bin * voxel_mm3,
            "overlap_volume_mm3": n_both * voxel_mm3,
            "fraction_tract_lesioned": n_both / n_bin if n_bin else np.nan,
            "fraction_lesion_in_tract": n_both / n_lesion if n_lesion else np.nan,
            "mean_prob_in_lesion": float(prob[lesion_bool].mean()) if n_lesion else np.nan,
            "max_prob_in_lesion": float(prob[lesion_bool].max()) if n_lesion else np.nan,
            "n_lesion_clusters_touching": int(np.count_nonzero(np.unique(clusters[binary & lesion_bool]))),
            "_path": str(path),
        })
    table = pd.DataFrame(rows)
    if binary_only:
        # The probability columns would repeat the thresholded ones.
        table = table.drop(columns=[c for c in table if c.endswith("_prob_mm3") or c.endswith("_prob")
                                    or c == "fraction_tract_lesioned_prob" or c in ("mean_prob_in_lesion", "max_prob_in_lesion")])
    return table.sort_values("overlap_volume_mm3", ascending=False), binary_only


def write_qc_figure(out_path: Path, subject_t1: np.ndarray, template: np.ndarray, brain_mask: np.ndarray,
                    lesion: np.ndarray, tract: np.ndarray | None, tract_name: str, title: str) -> None:
    """Axial slices through the lesion: registered T1w (top) against the template (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lesion_bool = lesion > 0
    if lesion_bool.any():
        z_lesion = np.nonzero(lesion_bool)[2]
        slices = [int(z_lesion.min() + (z_lesion.max() - z_lesion.min()) * f) for f in (0.3, 0.5, 0.7)]
    else:
        centre = template.shape[2] // 2
        slices = [centre - 15, centre, centre + 15]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for col, z in enumerate(slices):
        for row, (image, name) in enumerate(((subject_t1, "Subject T1w in MNI"), (template, "Template T1w"))):
            ax = axes[row, col]
            ax.imshow(np.rot90(image[:, :, z]), cmap="gray", vmax=np.percentile(image[brain_mask > 0], 99))
            ax.contour(np.rot90(brain_mask[:, :, z] > 0), [0.5], colors="c", linewidths=0.6)
            if tract is not None:
                ax.contour(np.rot90(tract[:, :, z] >= 0.5), [0.5], colors="y", linewidths=0.8)
            if row == 0 and lesion_bool[:, :, z].any():
                ax.contour(np.rot90(lesion_bool[:, :, z]), [0.5], colors="r", linewidths=1.0)
            ax.set_title(f"{name}, z={z}")
            ax.axis("off")
    fig.suptitle(f"{title}\ncyan: template brain mask, red: lesion, yellow: {tract_name} (largest overlap)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bids-dir", type=Path, help="BIDS root; with --sub and --ses locates FLAIR, T1w and lesion mask")
    parser.add_argument("--lst-dir", type=Path, help="LST-AI derivatives folder (default: <bids-dir>/derivatives/lst-ai-v1.2.0_docker)")
    parser.add_argument("--sub")
    parser.add_argument("--ses")
    parser.add_argument("--flair", type=Path, help="FLAIR volume (overrides BIDS lookup)")
    parser.add_argument("--t1", type=Path, help="T1w volume (overrides BIDS lookup)")
    parser.add_argument("--lesion", type=Path, help="Lesion mask in FLAIR space (overrides BIDS lookup)")
    parser.add_argument("--template", type=Path, required=True, help="T1w template in the space of the tract atlas")
    parser.add_argument("--template-mask", type=Path,
                        help="Brain mask of the template; applied to it because the LST-AI skull-stripped images are registered")
    parser.add_argument("--tract-dir", type=Path, required=True,
                        help="Directory with one probabilistic tract NIfTI per tract, on the template grid")
    parser.add_argument("--resample-tracts", action="store_true",
                        help="Resample tract maps that are not on the template grid (needs matching world coordinates)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tract-threshold", type=float, default=0.5,
                        help="Probability threshold for the binary overlap columns. Default: 0.5")
    parser.add_argument("--fast", action="store_true", help="Use antsRegistrationSyNQuick (fewer iterations)")
    parser.add_argument("--keep-transforms", action="store_true", help="Keep ANTs transform files in the output folder")
    args = parser.parse_args()

    if args.bids_dir and args.sub and args.ses:
        lst_dir = args.lst_dir or args.bids_dir / "derivatives" / "lst-ai-v1.2.0_docker"
        paths = session_paths(args.bids_dir, lst_dir, args.sub, args.ses)
        label = f"sub-{args.sub}_ses-{args.ses}"
        # Registration uses the skull-stripped LST-AI images when they exist.
        flair_path = args.flair or first_existing(paths["flair_stripped"], paths["flair"])
        t1_path = args.t1 or first_existing(paths["t1_stripped"], paths["t1"])
        lesion_path = args.lesion or paths["lesion"]
    elif args.flair and args.t1 and args.lesion:
        flair_path, t1_path, lesion_path = args.flair, args.t1, args.lesion
        label = flair_path.name.removesuffix(".nii.gz")
    else:
        parser.error("give --bids-dir with --sub and --ses, or --flair, --t1 and --lesion")
    for path in (flair_path, t1_path, lesion_path, args.template):
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")
    tract_files = sorted([*args.tract_dir.rglob("*.nii.gz"), *args.tract_dir.rglob("*.nii")])
    if not tract_files:
        raise SystemExit(f"No tract NIfTI files in {args.tract_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    flair = ants.image_read(str(flair_path))
    t1 = ants.image_read(str(t1_path))
    lesion = ants.image_read(str(lesion_path))
    template = ants.image_read(str(args.template))
    template_reg = template * ants.image_read(str(args.template_mask)) if args.template_mask else template

    transforms, regs = register_to_template(flair, t1, template_reg, args.out_dir / f"{label}_", args.fast)
    lesion_mni = ants.apply_transforms(fixed=template, moving=lesion, transformlist=transforms, interpolator="linear")
    lesion_mni = ants.threshold_image(lesion_mni, 0.5, 1e9, 1, 0)
    flair_mni = ants.apply_transforms(fixed=template, moving=flair, transformlist=transforms, interpolator="linear")

    ants.image_write(flair_mni, str(args.out_dir / f"{label}_space-MNI_FLAIR.nii.gz"))
    ants.image_write(regs["t1_to_mni"]["warpedmovout"], str(args.out_dir / f"{label}_space-MNI_T1w.nii.gz"))
    ants.image_write(lesion_mni, str(args.out_dir / f"{label}_space-MNI_label-lesion_mask.nii.gz"))

    template_img = nib.load(str(args.template))
    table, binary_only = tract_overlap(lesion_mni.numpy(), tract_files, template_img, args.tract_threshold,
                                       args.resample_tracts)
    top = table.iloc[0]
    top_path = Path(top["_path"])
    table = table.drop(columns="_path")
    csv_path = args.out_dir / f"{label}_tract_lesion_overlap.csv"
    table.to_csv(csv_path, index=False)

    t1_mni = regs["t1_to_mni"]["warpedmovout"]
    native_mm3 = float(lesion.numpy().astype(bool).sum() * np.prod(lesion.spacing))
    mni_mm3 = float(lesion_mni.numpy().sum() * np.prod(template.spacing))
    # Brain volume of the registration images shows how much the T1w was scaled to the template.
    brain_native_mm3 = float((t1.numpy() > 0).sum() * np.prod(t1.spacing))
    brain_mni_mm3 = float((t1_mni.numpy() > 0).sum() * np.prod(template.spacing))
    (args.out_dir / f"{label}_tract_lesion_overlap.json").write_text(json.dumps({
        "flair": str(flair_path), "t1": str(t1_path), "lesion": str(lesion_path), "template": str(args.template),
        "tract_dir": str(args.tract_dir), "tract_threshold": args.tract_threshold, "tracts_binary": binary_only,
        "lesion_volume_native_mm3": native_mm3, "lesion_volume_mni_mm3": mni_mm3,
        "lesion_volume_ratio_mni_to_native": mni_mm3 / native_mm3 if native_mm3 else None,
        "brain_volume_native_mm3": brain_native_mm3, "brain_volume_mni_mm3": brain_mni_mm3,
        "brain_volume_ratio_mni_to_native": brain_mni_mm3 / brain_native_mm3 if brain_native_mm3 else None,
    }, indent=2))

    brain_mask = nib.load(str(args.template_mask)).get_fdata() if args.template_mask else (template.numpy() > 0)
    # Written last: hpc/tract_overlap.sbatch treats this file as the marker of a finished session.
    write_qc_figure(args.out_dir / f"{label}_qc.png", t1_mni.numpy(), template.numpy(), brain_mask,
                    lesion_mni.numpy(), load_tract(top_path, template_img, args.resample_tracts),
                    str(top["tract"]), label)

    if not args.keep_transforms:
        for name in transforms:
            Path(name).unlink(missing_ok=True)
        for reg in regs.values():
            for name in reg["invtransforms"]:
                Path(name).unlink(missing_ok=True)
    print(f"Lesion volume native {native_mm3:.0f} mm3, in MNI {mni_mm3:.0f} mm3; "
          f"brain volume native {brain_native_mm3:.0f} mm3, in MNI {brain_mni_mm3:.0f} mm3")
    print(table.head(10).to_string(index=False))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
