"""Standard-library parts of the preprocessing pipeline shared by the HPC and the workstation.

Input selection (which anatomical images are processed), the per-subject summary table and the
cohort report. Pipeline/preproc_bids.py uses this on the HPC; hpc/preproc_driver.py uses it on the
workstation, which needs no third-party packages.

  python3 hpc/preproc_common.py --preproc-dir /mnt/e/COHORT/BIDS_preproc   # rebuild the cohort report
"""
import argparse
import csv
import html
from pathlib import Path
import re
import statistics

# Contrasts supported by HACA3+; every other image is left out of the new dataset.
CONTRASTS = ('T1w', 'T2w', 'FLAIR', 'PDw')
PIPELINE = 'inim_preproc'
DERIV = f'derivatives/{PIPELINE}'
QC = f'{DERIV}/qc'
LOGS = f'{DERIV}/logs'
WORK = f'{DERIV}/work'
SPACE = 'MNI152NLin2009aAsym'
# Same colours in the matplotlib figures (subject report) and the SVG (cohort report).
COLORS = {'T1w': '#2563eb', 'T2w': '#16a34a', 'FLAIR': '#9333ea', 'PDw': '#ea580c'}
FLAG_COLOR = '#dc2626'
SUMMARY_FIELDS = ['subject', 'session', 'contrast', 'scan', 'acquisition', 'voxel_size_mm', 'super_resolution',
                  'reference', 'theta0', 'theta1', 'target_theta0', 'target_theta1', 'artifact_score',
                  'artifact_flag', 'brain_volume_ml', 'mask_dice', 'harmonized', 'warnings', 'output']

_NAME = re.compile(r'^(sub-[A-Za-z0-9]+)(_ses-[A-Za-z0-9]+)?((?:_[a-zA-Z]+-[A-Za-z0-9]+)*)_'
                   r'(' + '|'.join(CONTRASTS) + r')\.nii(\.gz)?$')


def scan_info(name):
    """{'sub', 'ses', 'prefix', 'contrast', 'key'} for a supported image file name, else None."""
    match = _NAME.match(name)
    if not match:
        return None
    sub, ses, entities, contrast = match.group(1), (match.group(2) or '')[1:] or None, match.group(3), match.group(4)
    prefix = sub + (f'_{ses}' if ses else '') + entities
    return {'sub': sub, 'ses': ses, 'prefix': prefix, 'contrast': contrast, 'key': f'{prefix}_{contrast}'}


def exclusion_reason(name):
    """Why a supported-contrast image is still left out (contrast-enhanced T1w), else None."""
    if '_ce-' in name or 'gadolinium' in name.lower():
        return 'contrast-enhanced (HACA3+ was trained on non-enhanced images)'
    return None


def strip_nii(name):
    return name[:-7] if name.endswith('.nii.gz') else name[:-4] if name.endswith('.nii') else name


def find_scans(bids, sub, excluded_sessions=()):
    """(images, skipped) of one subject: supported images and [(path, reason)] for left-out NIfTIs.

    Handles sub-*/ses-*/anat and sessionless sub-*/anat. Of a .nii/.nii.gz pair the .nii.gz is used.
    """
    sub_dir = Path(bids) / sub
    anat_dirs = sorted(sub_dir.glob('ses-*/anat'))
    if (sub_dir / 'anat').is_dir():
        anat_dirs.append(sub_dir / 'anat')
    images, skipped = [], []
    for anat in anat_dirs:
        if anat.parent.name in excluded_sessions:
            continue
        names = sorted(p.name for p in anat.iterdir() if p.name.endswith(('.nii', '.nii.gz')))
        for name in names:
            path = anat / name
            if name.endswith('.nii') and name + '.gz' in names:
                continue
            if scan_info(name) is None:
                skipped.append((path, 'contrast not supported by HACA3+'))
            elif exclusion_reason(name):
                skipped.append((path, exclusion_reason(name)))
            else:
                images.append(path)
    return images, skipped


def sidecar(path):
    return Path(path).with_name(strip_nii(Path(path).name) + '.json')


def upload_rels(bids, sub, excluded_sessions=()):
    """Supported images and their JSON sidecars, relative to the BIDS root."""
    bids = Path(bids)
    rels = []
    for image in find_scans(bids, sub, excluded_sessions)[0]:
        rels.append(image.relative_to(bids).as_posix())
        if sidecar(image).is_file():
            rels.append(sidecar(image).relative_to(bids).as_posix())
    return rels


def subject_files(sub):
    """Paths of one subject's results relative to the output BIDS root (what the driver fetches)."""
    return [sub, f'{DERIV}/{sub}', f'{QC}/{sub}', f'{LOGS}/preproc_*_{sub}.log']


# --- Summary tables ---

def write_tsv(path, rows, fields=SUMMARY_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.tmp_' + path.name)
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '' if row.get(k) is None else row.get(k) for k in fields})
    tmp.replace(path)
    return path


def read_summaries(preproc_root):
    rows = []
    for path in sorted(Path(preproc_root).glob(f'{DERIV}/sub-*/sub-*_preproc_summary.tsv')):
        with path.open(newline='') as stream:
            rows += list(csv.DictReader(stream, delimiter='\t'))
    return rows


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def artifact_outliers(rows, mad_k=3.0, threshold=None, min_n=5):
    """{row index: reason} for images with a conspicuously high artifact score.

    Per contrast, a score above median + mad_k * 1.4826 * MAD is an outlier (needs min_n scores of
    that contrast); with threshold, any score above it is flagged as well. Higher means worse.
    """
    flagged = {}
    by_contrast = {}
    for i, row in enumerate(rows):
        score = as_float(row.get('artifact_score'))
        if score is not None:
            by_contrast.setdefault(row.get('contrast'), []).append((i, score))
            if threshold is not None and score > threshold:
                flagged[i] = f'score {score:.3g} > threshold {threshold:g}'
    for contrast, items in by_contrast.items():
        if len(items) < min_n:
            continue
        values = [s for _, s in items]
        median = statistics.median(values)
        mad = 1.4826 * statistics.median(abs(v - median) for v in values)
        if mad <= 0:
            continue
        for i, score in items:
            z = (score - median) / mad
            if z > mad_k:
                reason = f'robust z {z:.1f} within {contrast} (median {median:.3g})'
                flagged[i] = flagged[i] + '; ' + reason if i in flagged else reason
    return flagged


# --- Cohort report ---

def _ticks(lo, hi, n=5):
    step = (hi - lo) / (n - 1)
    return [lo + k * step for k in range(n)]


def theta_svg(rows, flagged=(), width=640, height=480):
    """Scatter plot of theta (one point per image, coloured by contrast) as an inline SVG."""
    points = [(i, as_float(r.get('theta0')), as_float(r.get('theta1'))) for i, r in enumerate(rows)]
    points = [(i, x, y) for i, x, y in points if x is not None and y is not None]
    if not points:
        return '<p>No theta values available.</p>'
    left, right, top, bottom = 60, 130, 20, 50
    xs, ys = [p[1] for p in points], [p[2] for p in points]
    pad_x, pad_y = (max(xs) - min(xs)) * 0.08 or 0.5, (max(ys) - min(ys)) * 0.08 or 0.5
    x0, x1, y0, y1 = min(xs) - pad_x, max(xs) + pad_x, min(ys) - pad_y, max(ys) + pad_y

    def sx(x):
        return left + (x - x0) / (x1 - x0) * (width - left - right)

    def sy(y):
        return height - bottom - (y - y0) / (y1 - y0) * (height - top - bottom)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="11">',
           f'<rect x="{left}" y="{top}" width="{width - left - right}" height="{height - top - bottom}" '
           'fill="white" stroke="#94a3b8"/>']
    for x in _ticks(x0, x1):
        out.append(f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{top}" y2="{height - bottom}" stroke="#e2e8f0"/>'
                   f'<text x="{sx(x):.1f}" y="{height - bottom + 15}" text-anchor="middle">{x:.2f}</text>')
    for y in _ticks(y0, y1):
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#e2e8f0"/>'
                   f'<text x="{left - 6}" y="{sy(y) + 4:.1f}" text-anchor="end">{y:.2f}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 12}" text-anchor="middle" font-size="13">'
               'θ₁</text><text x="16" y="{0}" text-anchor="middle" font-size="13" '
               'transform="rotate(-90 16 {0})">θ₂</text>'.format((top + height - bottom) / 2))
    # Flagged points last so their red ring stays visible.
    for i, x, y in sorted(points, key=lambda p: p[0] in flagged):
        row = rows[i]
        color = COLORS.get(row.get('contrast'), '#64748b')
        ring = f' stroke="{FLAG_COLOR}" stroke-width="2.5"' if i in flagged else ' stroke="white" stroke-width="0.8"'
        label = html.escape(f'{row.get("scan")}  θ=({x:.3f}, {y:.3f})  artifact={row.get("artifact_score") or "-"}'
                            + (f'  FLAGGED: {flagged[i]}' if i in flagged else ''))
        out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.5" fill="{color}" fill-opacity="0.8"{ring}>'
                   f'<title>{label}</title></circle>')
    for k, contrast in enumerate(CONTRASTS):
        y = top + 12 + k * 18
        out.append(f'<circle cx="{width - right + 18}" cy="{y}" r="5" fill="{COLORS[contrast]}"/>'
                   f'<text x="{width - right + 28}" y="{y + 4}">{contrast}</text>')
    y = top + 12 + len(CONTRASTS) * 18
    out.append(f'<circle cx="{width - right + 18}" cy="{y}" r="5" fill="white" stroke="{FLAG_COLOR}" '
               f'stroke-width="2.5"/><text x="{width - right + 28}" y="{y + 4}">flagged</text></svg>')
    return '\n'.join(out)


STYLE = """
    body { font-family: Helvetica, Arial, sans-serif; margin: 24px; color: #1e293b; background: #f8fafc; }
    h1, h2 { color: #0f172a; }
    table { border-collapse: collapse; margin: 12px 0 24px; background: white; }
    th, td { border: 1px solid #cbd5e1; padding: 6px 9px; text-align: left; vertical-align: top; }
    th { background: #e2e8f0; }
    tr.flagged td { background: #fee2e2; }
    .panel { background: white; border: 1px solid #cbd5e1; padding: 16px; margin: 0 0 20px; }
    .note { color: #475569; }
    a { color: #0369a1; }
"""


def write_cohort_report(preproc_root, mad_k=3.0, threshold=None):
    """Write the cohort summary TSV and qc/index.html from all subject summaries; returns the HTML path."""
    root = Path(preproc_root)
    rows = read_summaries(root)
    write_tsv(root / DERIV / 'cohort_preproc_summary.tsv', rows)
    flagged = artifact_outliers(rows, mad_k, threshold)
    for i, row in enumerate(rows):
        if row.get('artifact_flag') and row['artifact_flag'] not in ('', '0', 'False'):
            flagged[i] = flagged.get(i, 'flagged in the subject report (threshold)')
    subjects = {}
    for i, row in enumerate(rows):
        entry = subjects.setdefault(row['subject'], {'images': 0, 'flagged': 0, 'warnings': 0, 'sessions': set()})
        entry['images'] += 1
        entry['sessions'].add(row.get('session') or '-')
        entry['flagged'] += i in flagged
        entry['warnings'] += bool(row.get('warnings'))
    subject_rows = '\n'.join(
        f'<tr class="{"flagged" if e["flagged"] else ""}"><td><a href="{html.escape(s)}/{html.escape(s)}_preproc_qc.html">'
        f'{html.escape(s)}</a></td><td>{len(e["sessions"])}</td><td>{e["images"]}</td><td>{e["flagged"]}</td>'
        f'<td>{e["warnings"]}</td></tr>' for s, e in sorted(subjects.items()))
    flag_rows = '\n'.join(
        f'<tr class="flagged"><td><a href="{html.escape(rows[i]["subject"])}/{html.escape(rows[i]["subject"])}_preproc_qc.html">'
        f'{html.escape(rows[i]["scan"])}</a></td><td>{html.escape(rows[i]["contrast"])}</td>'
        f'<td>{html.escape(rows[i].get("artifact_score") or "")}</td><td>{html.escape(reason)}</td></tr>'
        for i, reason in sorted(flagged.items(), key=lambda kv: -(as_float(rows[kv[0]].get('artifact_score')) or 0)))
    rule = f'median + {mad_k:g}·1.4826·MAD per contrast (at least 5 images)' + (
        f', or score above {threshold:g}' if threshold is not None else '')
    text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Preprocessing QC: cohort</title>
  <style>{STYLE}</style>
</head>
<body>
  <h1>Preprocessing QC: cohort ({len(subjects)} subjects, {len(rows)} images)</h1>
  <section class="panel">
    <h2>HACA3+ contrast space θ</h2>
    <p class="note">One point per image, as in Zuo et al. 2023 (HACA3). Images of one contrast should form a
    cluster; the spread within a cluster reflects scanner and protocol differences before harmonization.
    Isolated points are worth a look in the subject report. Hover for the image name.</p>
    {theta_svg(rows, flagged)}
  </section>
  <section class="panel">
    <h2>Images with conspicuous artifact scores ({len(flagged)})</h2>
    <p class="note">Score of the raw image by the artifact severity encoder (Hays et al., MIDL 2025); higher is
    worse, the scale has no published cut-off. Rule: {html.escape(rule)}.</p>
    <table><thead><tr><th>Image</th><th>Contrast</th><th>Score</th><th>Reason</th></tr></thead>
    <tbody>{flag_rows or '<tr><td colspan="4">None</td></tr>'}</tbody></table>
  </section>
  <section class="panel">
    <h2>Subjects</h2>
    <table><thead><tr><th>Subject</th><th>Sessions</th><th>Images</th><th>Flagged</th><th>With warnings</th></tr></thead>
    <tbody>{subject_rows or '<tr><td colspan="5">No subjects yet</td></tr>'}</tbody></table>
  </section>
</body>
</html>
"""
    target = root / QC / 'index.html'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--preproc-dir', type=Path, required=True, help='Output BIDS directory of the preprocessing.')
    p.add_argument('--artifact-mad', type=float, default=3.0, help='Robust z cut-off per contrast. Default: 3')
    p.add_argument('--artifact-threshold', type=float, help='Also flag scores above this value.')
    args = p.parse_args(argv)
    print(write_cohort_report(args.preproc_dir, args.artifact_mad, args.artifact_threshold))


if __name__ == '__main__':
    main()
