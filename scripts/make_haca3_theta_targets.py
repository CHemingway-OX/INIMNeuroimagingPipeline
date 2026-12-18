#!/usr/bin/env python3
"""HACA3+ theta targets (HACA3_TARGETS JSON) from a reference group of preprocessed images.

For every contrast, the target is the median over the reference images of
  theta, eta  as recorded per image by Pipeline/preproc_bids.py (theta.json / session records; run
              `preproc-qc --refresh-theta` first on results without eta), and
  norm        the 95th intensity percentile of the registered head image that HACA3+ received
              (desc-registered_<contrast>), computed like haca3-test does for a target image, so
              harmonized images keep the intensity scale of the reference group.

Use results of pipeline version 1.1.0 or later: earlier versions gave HACA3+ skull-stripped images,
whose theta values do not separate the contrasts.

The reference group is chosen with filters on the output sidecars and session records, e.g. one
scanner model and protocol; images flagged by the artifact score are left out unless
--include-flagged is given. Besides the JSON, <output stem>_images.tsv lists every image used, and the
contrast summary is printed (n, median, MAD), so the choice can be reported and repeated.

  python scripts/make_haca3_theta_targets.py --out-dir BIDS_preproc --model Prisma \\
      --output haca3_targets_prisma.json
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hpc'))
import preproc_common as pc  # noqa: E402

DEFAULT_CONTRASTS = 'T1w,T2w,FLAIR'


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def split(value):
    return [v.strip() for v in value.split(',') if v.strip()] if value else []


def version_tuple(value):
    try:
        return tuple(int(v) for v in str(value).split('.')[:3])
    except ValueError:
        return (0,)


def p95(path):
    """95th percentile over the whole volume, background included, as in haca3-test (obtain_single_image)."""
    return float(np.percentile(np.asanyarray(nib.load(str(path)).dataobj, dtype=np.float32), 95))


def collect(out_root, contrasts, model=None, subjects=(), sessions=(), exclude=(), include_flagged=False):
    """(used, skipped): one dict per image of the reference group; skipped as (scan, reason)."""
    out_root = Path(out_root)
    used, skipped = [], []
    for marker in sorted((out_root / pc.DERIV).glob('sub-*/**/anat/*_preproc.json')):
        record = read_json(marker)
        if record.get('status') != 'complete':
            continue
        for scan in record.get('scans', []):
            sub, ses, key = scan.get('sub'), scan.get('session') or '', scan.get('key', '')
            if scan.get('contrast') not in contrasts:
                continue
            if subjects and sub not in subjects:
                continue
            if sessions and ses not in sessions and f'{sub}_{ses}' not in sessions:
                continue
            if key in exclude or f'{sub}_{ses}' in exclude or sub in exclude:
                skipped.append((key, 'excluded'))
                continue
            final = scan.get('files', {}).get('final')
            sidecar = read_json(out_root / Path(final).with_name(pc.strip_nii(Path(final).name) + '.json')) if final else {}
            scanner = ' '.join(str(sidecar.get(k, '')) for k in ('Manufacturer', 'ManufacturersModelName')).strip()
            if model and model.lower() not in scanner.lower():
                continue
            if scan.get('artifact_flag') and not include_flagged:
                skipped.append((key, 'flagged by the artifact score'))
                continue
            if not scan.get('theta') or not scan.get('eta'):
                skipped.append((key, 'no theta/eta (harmonization skipped, or run preproc-qc --refresh-theta)'))
                continue
            if version_tuple(record.get('settings', {}).get('version')) < (1, 1, 0):
                skipped.append((key, 'pipeline version < 1.1.0 (skull-stripped HACA3+ input); rerun it'))
                continue
            registered = scan.get('files', {}).get('registered')
            if not registered or not (out_root / registered).exists():
                skipped.append((key, 'registered image missing'))
                continue
            used.append({'key': key, 'subject': sub, 'session': ses, 'contrast': scan['contrast'],
                         'scanner': scanner, 'acquisition': scan.get('acquisition', ''),
                         'theta': [float(v) for v in scan['theta']], 'eta': [float(v) for v in scan['eta']],
                         'norm': round(p95(out_root / registered), 3), 'artifact_score': scan.get('artifact_score')})
    return used, skipped


def targets(used, contrasts, min_n=1):
    """({contrast: {'theta', 'eta', 'norm'}}, {contrast: summary}); raises SystemExit if a contrast has < min_n."""
    result, summary, missing = {}, {}, []
    for contrast in contrasts:
        rows = [r for r in used if r['contrast'] == contrast]
        if len(rows) < min_n:
            missing.append(f'{contrast} ({len(rows)} image(s))')
            continue
        theta = np.array([r['theta'] for r in rows])
        eta = np.array([r['eta'] for r in rows])
        norm = np.array([r['norm'] for r in rows])
        result[contrast] = {'theta': np.median(theta, axis=0).round(6).tolist(),
                            'eta': np.median(eta, axis=0).round(6).tolist(),
                            'norm': round(float(np.median(norm)), 3)}
        summary[contrast] = {'n': len(rows), 'subjects': len({r['subject'] for r in rows}),
                             'theta_mad': np.median(np.abs(theta - np.median(theta, axis=0)), axis=0).round(4).tolist(),
                             'eta_mad': np.median(np.abs(eta - np.median(eta, axis=0)), axis=0).round(4).tolist(),
                             'norm_mad': round(float(np.median(np.abs(norm - np.median(norm)))), 3)}
    if missing:
        raise SystemExit(f'Too few reference images (minimum {min_n}) for: {", ".join(missing)}')
    return result, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, required=True, help='Output BIDS directory of the preprocessing.')
    p.add_argument('--output', type=Path, required=True, help='JSON file to write (use as HACA3_TARGETS).')
    p.add_argument('--contrasts', default=DEFAULT_CONTRASTS, help=f'Default: {DEFAULT_CONTRASTS}')
    p.add_argument('--model', help='Keep images whose sidecar Manufacturer/ManufacturersModelName contains this '
                                   '(case-insensitive), e.g. Prisma.')
    p.add_argument('--subjects', help='Comma-separated subjects (sub-001,...) to restrict the reference group.')
    p.add_argument('--sessions', help='Comma-separated sessions, as ses-2 (all subjects) or sub-001_ses-2.')
    p.add_argument('--exclude', help='Comma-separated subjects, sub_ses labels or image keys to leave out.')
    p.add_argument('--include-flagged', action='store_true', help='Keep images flagged by the artifact score.')
    p.add_argument('--min-n', type=int, default=5, help='Minimum images per contrast. Default: 5')
    p.add_argument('--force', action='store_true', help='Overwrite an existing --output.')
    args = p.parse_args(argv)
    contrasts = split(args.contrasts)
    unknown = [c for c in contrasts if c not in pc.CONTRASTS]
    if unknown:
        p.error(f'unknown contrast(s) {", ".join(unknown)}; use {", ".join(pc.CONTRASTS)}')
    if args.output.exists() and not args.force:
        p.error(f'{args.output} exists; use --force to overwrite (changing targets re-runs the harmonization)')
    subjects = {s if s.startswith('sub-') else 'sub-' + s for s in split(args.subjects)}
    used, skipped = collect(args.out_dir, contrasts, args.model, subjects, set(split(args.sessions)),
                            set(split(args.exclude)), args.include_flagged)
    for key, reason in skipped:
        print(f'left out {key}: {reason}')
    result, summary = targets(used, contrasts, args.min_n)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    images = args.output.with_name(args.output.stem + '_images.tsv')
    with images.open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['key', 'subject', 'session', 'contrast', 'scanner', 'acquisition', 'theta0', 'theta1',
                         'eta0', 'eta1', 'norm_p95', 'artifact_score'])
        for r in used:
            writer.writerow([r['key'], r['subject'], r['session'], r['contrast'], r['scanner'], r['acquisition'],
                             *r['theta'], *r['eta'], r['norm'], r['artifact_score']])
    print(f'\n{"contrast":8} {"n":>4} {"subj":>5}  theta (MAD)                      eta (MAD)                    norm (MAD)')
    for contrast, target in result.items():
        s = summary[contrast]
        print(f'{contrast:8} {s["n"]:4d} {s["subjects"]:5d}  {target["theta"]} ({s["theta_mad"]})  '
              f'{target["eta"]} ({s["eta_mad"]})  {target["norm"]} ({s["norm_mad"]})')
    print(f'\nWrote {args.output} and {images}')


if __name__ == '__main__':
    main()
