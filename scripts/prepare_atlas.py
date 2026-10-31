"""Fetch the MNI152NLin2009aAsym T1w template and brain mask and unpack the HCP1065 tract maps.

Run on a node with internet access. The tract zip (hcp1065_avg_tracts_nifti.zip, Yeh 2022)
is supplied locally; download it from https://github.com/data-others/atlas/releases.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

TEMPLATE_URL = "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009aAsym/"
TEMPLATE_FILES = {
    "template_T1w.nii.gz": "tpl-MNI152NLin2009aAsym_res-1_T1w.nii.gz",
    "template_brainmask.nii.gz": "tpl-MNI152NLin2009aAsym_res-1_desc-brain_mask.nii.gz",
}

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def unpack(zip_path, target):
    """Extract only .nii.gz members and refuse paths that would leave the target directory."""
    root = target.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.endswith(".nii.gz") or "__MACOSX" in member.filename:
                continue
            out = (target / member.filename).resolve()
            if root not in out.parents:
                raise SystemExit(f"Unsafe path in zip: {member.filename}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, out.open("wb") as dst:
                dst.write(src.read())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="Atlas directory, e.g. $PIXI_CACHE_DIR/atlas")
    parser.add_argument("--tract-zip", type=Path, required=True, help="hcp1065_avg_tracts_nifti.zip")
    args = parser.parse_args()
    if not args.tract_zip.is_file():
        raise SystemExit(f"Tract zip not found: {args.tract_zip}")
    args.dest.mkdir(parents=True, exist_ok=True)
    record = {"template_source": TEMPLATE_URL, "tract_zip": str(args.tract_zip), "tract_zip_sha256": sha256(args.tract_zip)}
    for name, remote in TEMPLATE_FILES.items():
        target = args.dest / name
        if target.exists():
            print(f"Keeping {target}", flush=True)
        else:
            urllib.request.urlretrieve(TEMPLATE_URL + remote, target)
            print(f"Downloaded {target}", flush=True)
        record[name + "_sha256"] = sha256(target)
    tract_dir = args.dest / "tract_probmaps"
    if tract_dir.exists():
        print(f"Keeping {tract_dir}", flush=True)
    else:
        unpack(args.tract_zip, tract_dir)
        print(f"Unpacked tracts to {tract_dir}", flush=True)
    (args.dest / "atlas_source.json").write_text(json.dumps(record, indent=2) + "\n")
    print("\nAdd to hpc/config.local.sh:")
    print(f"export MNI_T1_TEMPLATE={args.dest / 'template_T1w.nii.gz'}")
    print(f"export MNI_TEMPLATE_MASK={args.dest / 'template_brainmask.nii.gz'}")
    print(f"export TRACT_DIR={tract_dir}")
    print("export RESAMPLE_TRACTS=1")

if __name__ == "__main__":
    main()
