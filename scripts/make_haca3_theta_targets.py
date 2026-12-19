#!/usr/bin/env python3
"""HACA3+ theta targets (HACA3_TARGETS JSON) from HACA3+'s own encoding of image targets.

In theta mode haca3-test passes --target-theta, --target-eta and --norm-val straight to the decoder.
Values that work there are only those HACA3+ computes for a target image (written to
haca3-*/<first output>_targets.txt during an image-mode run). The per-slice codes of the source images
(*_sources.txt, the theta shown in the reports) are NOT interchangeable: in a self-harmonization test
no summary of them (median, central slab, any 20-slice window) reproduced the target eta, and the
medians of a Prisma cohort put T1w and FLAIR so close that harmonized T1w images got FLAIR contrast.
The first version of this script built targets that way; do not use its JSON files.

This script therefore reproduces an image target as a JSON file, for every contrast:
  theta, eta  median over the finished sessions that were harmonized with the image targets in
              --target-dir (matched by the pipeline's target digest) of the target row HACA3+ wrote
              for that contrast (identical up to GPU noise; the spread is printed), and
  norm        the 95th percentile of the target image, which haca3-test uses as norm_val in image mode.
The JSON gives the same harmonization as the image targets without needing the images on the HPC.

  python scripts/make_haca3_theta_targets.py --out-dir BIDS_preproc --target-dir ~/haca3_targets \\
      --output haca3_targets_from_images.json
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'hpc'))
sys.path.insert(0, str(ROOT / 'Pipeline'))
import preproc_common as pc  # noqa: E402
import preproc_bids as pb  # noqa: E402

DEFAULT_CONTRASTS = 'T1w,T2w,FLAIR'
METHOD = 'haca3-test target codes of image targets (scripts/make_haca3_theta_targets.py)'


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def p95(path):
    """95th percentile over the whole volume, background included, as in haca3-test (obtain_single_image)."""
    return float(np.percentile(np.asanyarray(nib.load(str(path)).dataobj, dtype=np.float32), 95))


def target_codes(targets_txt):
    """[[theta0, theta1, eta0, eta1] or None per target index] from a haca3-test *_targets.txt."""
    found = {}
    with Path(targets_txt).open(newline='') as stream:
        for position, row in enumerate(csv.DictReader(stream)):
            row = {k.strip(): (v or '').strip() for k, v in row.items() if k}
            name = row.get('img', '')
            index = int(name[6:]) if name.startswith('target') and name[6:].isdigit() else position
            try:
                found[index] = [float(row[k]) for k in ('theta0', 'theta1', 'eta0', 'eta1')]
            except (KeyError, ValueError):
                continue
    return [found.get(i) for i in range(max(found) + 1)] if found else []


def collect(out_root, digest, contrasts):
    """({contrast: [code, ...]}, sessions used): target codes of sessions harmonized with this digest."""
    out_root = Path(out_root)
    codes, sessions = {c: [] for c in contrasts}, []
    for marker in sorted((out_root / pc.DERIV).glob('sub-*/**/anat/*_preproc.json')):
        record = read_json(marker)
        harmonization = record.get('settings', {}).get('harmonization') or {}
        if record.get('status') != 'complete' or harmonization.get('mode') != 'image':
            continue
        if harmonization.get('digest') != digest:
            continue
        scans = [s for s in record.get('scans', []) if s.get('files', {}).get('harmonized')]
        if not scans:
            continue
        files = sorted((out_root / Path(scans[0]['files']['harmonized']).parent).glob('*_targets.txt'))
        if not files:
            continue
        rows = target_codes(files[0])
        for i, scan in enumerate(scans):  # target rows follow the --out-path order, i.e. the scans
            if scan.get('contrast') in codes and i < len(rows) and rows[i]:
                codes[scan['contrast']].append(rows[i])
        sessions.append(marker.name.replace('_preproc.json', ''))
    return codes, sessions


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, required=True,
                   help='Output BIDS directory of a preprocessing run with image targets.')
    p.add_argument('--target-dir', type=Path, required=True,
                   help='Local copy of the image-target directory (HACA3_TARGETS) that run used: '
                        '<contrast>.nii.gz, byte-identical (checked through the pipeline digest).')
    p.add_argument('--output', type=Path, required=True, help='JSON file to write (use as HACA3_TARGETS).')
    p.add_argument('--contrasts', default=DEFAULT_CONTRASTS, help=f'Default: {DEFAULT_CONTRASTS}')
    p.add_argument('--force', action='store_true', help='Overwrite an existing --output.')
    args = p.parse_args(argv)
    contrasts = [c.strip() for c in args.contrasts.split(',') if c.strip()]
    unknown = [c for c in contrasts if c not in pc.CONTRASTS]
    if unknown:
        p.error(f'unknown contrast(s) {", ".join(unknown)}; use {", ".join(pc.CONTRASTS)}')
    if args.output.exists() and not args.force:
        p.error(f'{args.output} exists; use --force to overwrite (changing targets re-runs the harmonization)')
    if not args.target_dir.is_dir():
        p.error(f'{args.target_dir} is not a directory of image targets')
    image_targets = pb.load_haca3_targets(args.target_dir)
    missing = [c for c in contrasts if c not in image_targets['targets']]
    if missing:
        p.error(f'no target image for {", ".join(missing)} in {args.target_dir}')
    codes, sessions = collect(args.out_dir, image_targets['digest'], contrasts)
    empty = [c for c in contrasts if not codes[c]]
    if empty:
        raise SystemExit(f'No HACA3+ target codes for {", ".join(empty)}: no finished session in {args.out_dir} '
                         f'was harmonized with these image targets (digest {image_targets["digest"]}). Run '
                         f'the pipeline with HACA3_TARGETS={args.target_dir} first, or check that the files '
                         f'are byte-identical to those on the HPC.')
    result = {'_provenance': {'method': METHOD, 'target_digest': image_targets['digest'],
                              'target_dir': str(args.target_dir.resolve()), 'sessions': len(sessions)}}
    print(f'{"contrast":8} {"n":>4}  theta / eta / norm   (max spread over sessions)')
    for contrast in contrasts:
        values = np.array(codes[contrast])
        median = np.median(values, axis=0)
        result[contrast] = {'theta': median[:2].round(6).tolist(), 'eta': median[2:].round(6).tolist(),
                            'norm': round(p95(image_targets['targets'][contrast]), 3)}
        spread = float(np.abs(values - median).max())
        print(f'{contrast:8} {len(values):4d}  {result[contrast]["theta"]} / {result[contrast]["eta"]} / '
              f'{result[contrast]["norm"]}   ({spread:.4f})')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'\nWrote {args.output} from {len(sessions)} session(s)')


if __name__ == '__main__':
    main()
