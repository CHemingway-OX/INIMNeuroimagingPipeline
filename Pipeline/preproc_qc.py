#!/usr/bin/env python3
"""HTML QC report of the preprocessing pipeline: one page per subject, all sessions and contrasts.

Reads the session records (derivatives/inim_preproc/sub-*/[ses-*/]anat/*_preproc.json) written by
Pipeline/preproc_bids.py and writes
  derivatives/inim_preproc/qc/sub-*/sub-*_preproc_qc.html   (figures embedded, a single file)
  derivatives/inim_preproc/sub-*/sub-*_preproc_summary.tsv  (one row per image)

The page shows the HACA3+ theta values of all images of the subject (as in Zuo et al. 2023,
doi:10.1016/j.compmedimag.2023.102285), the artifact severity scores with flagged images
highlighted, and per image the raw image, the bias field, the super-resolved image (2D
acquisitions), the registration, the brain mask (QC only) and the harmonized result.

  pixi run --locked preproc-qc --out-dir OUT --bids-dir BIDS --subjects 001 --template TEMPLATE

With --refresh-theta, theta and eta are first recomputed from the kept HACA3+ tables
(haca3-*/*_sources.txt) with the current method, without rerunning HACA3+; the subject reports and
the cohort report are then rewritten. Use it for results of version 1.0.0, whose theta included
empty slices.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='mplcfg_'))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'hpc'))
import preproc_common as pc  # noqa: E402

MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h']
GRID_SHAPE = (192, 224, 192)  # output grid of Pipeline/preproc_bids.py


def png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=90, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def canonical(path: Path):
    image = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asanyarray(image.dataobj).astype(np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    return data, image.header.get_zooms()[:3]


def centre(data):
    """Voxel at the centre of mass of the bright part of the image (slice selection)."""
    positive = data[data > 0]
    if positive.size == 0:
        return [s // 2 for s in data.shape]
    weights = data > 0.1 * np.percentile(positive, 99)
    return [int(round(c)) for c in np.argwhere(weights).mean(axis=0)]


def planes(data, zooms, at):
    """[(slice, aspect), ...] sagittal, coronal, axial of a RAS volume, ready for imshow(origin='lower')."""
    i, j, k = at
    return [(data[i, :, :].T, zooms[2] / zooms[1]), (data[:, j, :].T, zooms[2] / zooms[0]),
            (data[:, :, k].T, zooms[1] / zooms[0])]


def window(data):
    positive = data[data > 0]
    return (0, float(np.percentile(positive, 99.5))) if positive.size else (0, 1)


def scan_figure(rec, out_root: Path, bids: Path | None, template_mask):
    """Rows of three planes per processing step; returns base64 PNG."""
    files = {k: out_root / v for k, v in rec['files'].items()}
    rows = []
    if bids and (bids / rec['source']).exists():
        rows.append(('raw', bids / rec['source'], None, 'gray'))
    rows.append(('N4 corrected', files.get('n4'), None, 'gray'))
    rows.append(('N4 bias field', files.get('biasfield'), None, 'magma'))
    if rec.get('super_resolution'):
        rows.append(('ECLARE super-resolution', files.get('eclare'), None, 'gray'))
    rows.append((f'registered ({pc.SPACE}), template brain outline', files.get('registered'), 'template', 'gray'))
    rows.append(('HD-BET brain mask', files.get('registered'), 'mask', 'gray'))
    rows.append(('harmonized (output)' if rec.get('theta') is not None or 'harmonized' in files else 'output',
                 files.get('final'), None, 'gray'))
    rows = [r for r in rows if r[1] is not None and Path(r[1]).exists()]
    mask = None
    if files.get('mask') and files['mask'].exists():
        mask, _ = canonical(files['mask'])
    fig, axes = plt.subplots(len(rows) + 1, 3, figsize=(10, 2.9 * (len(rows) + 1)),
                             gridspec_kw={'height_ratios': [1] * len(rows) + [0.9]})
    mni_at = centre(mask.astype(np.float32)) if mask is not None else None
    for row, (title, path, overlay, cmap) in enumerate(rows):
        data, zooms = canonical(path)
        on_grid = data.shape == GRID_SHAPE
        at = mni_at if on_grid and mni_at is not None else centre(data)
        vmin, vmax = window(data) if cmap == 'gray' else (float(data.min()), float(data.max()))
        contour = mask if overlay == 'mask' else template_mask if overlay == 'template' else None
        contour_planes = planes(contour.astype(np.float32), zooms, at) if contour is not None and on_grid else None
        for col, (image, aspect) in enumerate(planes(data, zooms, at)):
            ax = axes[row, col]
            ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower', aspect=aspect, interpolation='nearest')
            if contour_planes is not None:
                ax.contour(contour_planes[col][0], levels=[0.5], colors=['#ef4444'], linewidths=0.8)
            ax.set_axis_off()
        axes[row, 0].set_title(title, loc='left', fontsize=10)
    # Intensity distributions in the brain before and after harmonization (each scaled to its 95th percentile).
    ax = axes[-1, 0]
    for label, key, color in (('registered (input)', 'registered', '#64748b'), ('output', 'final', pc.COLORS[rec['contrast']])):
        if key in files and files[key].exists() and mask is not None:
            data, _ = canonical(files[key])
            values = data[(mask > 0) & (data > 0)] if data.shape == mask.shape else data[data > 0]
            if values.size:
                ax.hist(values / np.percentile(values, 95), bins=120, range=(0, 2), histtype='step',
                        color=color, label=label, density=True)
    ax.set_title('brain intensities (/ 95th percentile)', loc='left', fontsize=10)
    ax.legend(fontsize=8)
    psf = files.get('espreso_psf')
    if psf is not None and psf.exists():
        axes[-1, 1].imshow(plt.imread(str(psf)))
        axes[-1, 1].set_title('ESPRESO slice profile', loc='left', fontsize=10)
    for ax in axes[-1, 1:]:
        ax.set_axis_off()
    fig.tight_layout()
    return png(fig)


def theta_figure(scans, flagged_keys):
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    sessions = sorted({s.get('session') or '-' for s in scans})
    shown_targets = set()
    plotted = 0
    for scan in scans:
        theta = scan.get('theta')
        if not theta or len(theta) < 2:
            continue
        ses = scan.get('session') or '-'
        flagged = scan['key'] in flagged_keys
        ax.scatter(theta[0], theta[1], s=90, marker=MARKERS[sessions.index(ses) % len(MARKERS)],
                   color=pc.COLORS[scan['contrast']], edgecolors=pc.FLAG_COLOR if flagged else 'white',
                   linewidths=2.5 if flagged else 0.8, zorder=3)
        ax.annotate(ses, (theta[0], theta[1]), textcoords='offset points', xytext=(6, 4), fontsize=7)
        plotted += 1
        target = scan.get('target_theta')
        if target and len(target) >= 2 and scan['contrast'] not in shown_targets:
            shown_targets.add(scan['contrast'])
            ax.scatter(target[0], target[1], s=320, marker='*', color=pc.COLORS[scan['contrast']],
                       edgecolors='black', linewidths=0.8, zorder=4)
    if not plotted:
        plt.close(fig)
        return None
    handles = [plt.Line2D([], [], marker='o', ls='', color=pc.COLORS[c], label=c) for c in pc.CONTRASTS]
    handles += [plt.Line2D([], [], marker=MARKERS[i % len(MARKERS)], ls='', color='#475569', label=s)
                for i, s in enumerate(sessions)]
    handles += [plt.Line2D([], [], marker='*', ls='', color='#475569', markeredgecolor='black', markersize=13,
                           label='harmonization target'),
                plt.Line2D([], [], marker='o', ls='', color='white', markeredgecolor=pc.FLAG_COLOR,
                           markeredgewidth=2.5, label='flagged')]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    ax.set_xlabel(r'$\theta_1$')
    ax.set_ylabel(r'$\theta_2$')
    ax.grid(alpha=0.3)
    ax.set_title(r'HACA3+ contrast space $\theta$ (source images before harmonization)', fontsize=10)
    return png(fig)


def artifact_figure(scans, threshold, flagged_keys):
    items = [s for s in scans if s.get('artifact_score') is not None]
    if not items:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(items) + 1.2))
    labels = [Path(s['source']).name for s in items]
    values = [s['artifact_score'] for s in items]
    bars = ax.barh(range(len(items)), values, color=[pc.COLORS[s['contrast']] for s in items])
    for bar, scan in zip(bars, items):
        if scan['key'] in flagged_keys:
            bar.set_edgecolor(pc.FLAG_COLOR)
            bar.set_linewidth(2.5)
    if threshold is not None:
        ax.axvline(threshold, color=pc.FLAG_COLOR, ls='--', lw=1, label=f'threshold {threshold:g}')
        ax.legend(fontsize=8)
    ax.set_yticks(range(len(items)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel('artifact severity score of the raw image (higher = worse)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    return png(fig)


def summary_row(sub, scan, out_root):
    theta = scan.get('theta') or [None, None]
    target = scan.get('target_theta') or [None, None]
    return {'subject': sub, 'session': scan.get('session') or '', 'contrast': scan['contrast'],
            'scan': Path(scan['source']).name, 'acquisition': scan.get('acquisition'),
            'voxel_size_mm': 'x'.join(f'{z:g}' for z in scan.get('zooms', [])),
            'super_resolution': int(bool(scan.get('super_resolution'))), 'reference': scan.get('reference'),
            'theta0': theta[0], 'theta1': theta[1], 'target_theta0': target[0], 'target_theta1': target[1],
            'artifact_score': scan.get('artifact_score'), 'artifact_flag': int(bool(scan.get('artifact_flag'))),
            'brain_volume_ml': scan.get('brain_volume_ml'), 'mask_dice': scan.get('mask_dice'),
            'harmonized': int(scan.get('theta') is not None or 'harmonized' in scan.get('files', {})),
            'warnings': '; '.join(scan.get('warnings', [])), 'output': scan.get('files', {}).get('final', '')}


STYLE = pc.STYLE + """
    .scan { background: white; border: 1px solid #cbd5e1; padding: 14px; margin: 0 0 18px; }
    .scan.flagged { border: 3px solid #dc2626; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 12px; color: white; }
    .banner { background: #fee2e2; border: 2px solid #dc2626; padding: 12px 16px; margin: 0 0 20px; }
    .warn { background: #fef9c3; border: 1px solid #ca8a04; padding: 8px 12px; margin: 8px 0; }
    img { max-width: 100%; }
    details summary { cursor: pointer; font-weight: bold; }
"""


def fmt(value, spec):
    return '' if value is None else format(value, spec)


def write_subject_report(out_root, sub, template=None, artifact_threshold=None, bids=None, template_mask=None):
    """Write the subject's HTML report and summary TSV; returns the HTML path."""
    out_root = Path(out_root)
    deriv = out_root / pc.DERIV / sub
    records = []
    for path in sorted(deriv.glob('**/anat/*_preproc.json')):
        records.append(json.loads(path.read_text()))
    scans = [s for r in records for s in r.get('scans', [])]
    for scan in scans:
        scan['artifact_flag'] = bool(artifact_threshold is not None and scan.get('artifact_score') is not None
                                     and scan['artifact_score'] > artifact_threshold)
    flagged = {s['key'] for s in scans if s['artifact_flag']}
    rows = [summary_row(sub, s, out_root) for s in scans]
    pc.write_tsv(deriv / f'{sub}_preproc_summary.tsv', rows)

    outline = None
    if template is not None and template_mask is not None and scans:
        # Outline of the template's brain on the output grid (as displayed: RAS), for the registration rows.
        from preproc_bids import reference_grid
        from nibabel.processing import resample_from_to
        grid = reference_grid(Path(template))
        on_grid = resample_from_to(nib.load(str(template_mask)), (GRID_SHAPE, grid.affine), order=0)
        outline = np.asanyarray(nib.as_closest_canonical(on_grid).dataobj) > 0

    theta_png = theta_figure(scans, flagged)
    artifact_png = artifact_figure(scans, artifact_threshold, flagged)
    problems = [(s, 'artifact score above threshold') for s in scans if s['key'] in flagged]
    problems += [(s, w) for s in scans for w in s.get('warnings', [])]
    banner = ''
    if problems:
        items = ''.join(f'<li><a href="#{html.escape(s["key"])}">{html.escape(Path(s["source"]).name)}</a>: '
                        f'{html.escape(w)}</li>' for s, w in problems)
        banner = f'<div class="banner"><strong>Check {len({s["key"] for s, _ in problems})} image(s):</strong><ul>{items}</ul></div>'

    table = '\n'.join(
        f'<tr class="{"flagged" if s["key"] in flagged else ""}"><td><a href="#{html.escape(s["key"])}">'
        f'{html.escape(r["scan"])}</a></td><td>{html.escape(r["session"])}</td><td>{r["contrast"]}</td>'
        f'<td>{html.escape(str(r["acquisition"]))}</td><td>{r["voxel_size_mm"]}</td>'
        f'<td>{"yes" if r["super_resolution"] else "no"}</td>'
        f'<td>{fmt(r["theta0"], ".3f")}{", " + fmt(r["theta1"], ".3f") if r["theta0"] is not None else ""}</td>'
        f'<td>{fmt(r["artifact_score"], ".3f")}</td><td>{fmt(r["brain_volume_ml"], ".0f")}</td>'
        f'<td>{fmt(r["mask_dice"], "")}</td><td>{html.escape(r["warnings"])}</td></tr>'
        for s, r in zip(scans, rows))

    bids = Path(bids) if bids else None
    sections = []
    for record in records:
        ses = record.get('session') or 'no session'
        panels = []
        for contrast in pc.CONTRASTS:
            for scan in [s for s in record['scans'] if s['contrast'] == contrast]:
                is_flagged = scan['key'] in flagged
                warnings = ''.join(f'<div class="warn">{html.escape(w)}</div>' for w in scan.get('warnings', []))
                details = (f'{html.escape(scan["source"])} · {html.escape(str(scan.get("acquisition")))} · '
                           f'{html.escape(scan.get("sr_reason", ""))} · reference {html.escape(str(scan.get("reference")))}'
                           + (f' · target {html.escape(str(scan.get("harmonization_target")))}'
                              if scan.get('harmonization_target') else ''))
                score = scan.get('artifact_score')
                badge = (f'<span class="badge" style="background:{pc.FLAG_COLOR if is_flagged else "#64748b"}">'
                         f'artifact {score:.3f}{" FLAGGED" if is_flagged else ""}</span>' if score is not None else '')
                try:
                    figure = f'<img src="data:image/png;base64,{scan_figure(scan, out_root, bids, outline)}">'
                except Exception as error:  # a broken image must not prevent the rest of the report
                    figure = f'<div class="warn">Figure failed: {html.escape(str(error))}</div>'
                panels.append(f'<div class="scan{" flagged" if is_flagged else ""}" id="{html.escape(scan["key"])}">'
                              f'<h3><span class="badge" style="background:{pc.COLORS[contrast]}">{contrast}</span> '
                              f'{html.escape(Path(scan["source"]).name)} {badge}</h3><p class="note">{details}</p>'
                              f'{warnings}{figure}</div>')
        sections.append(f'<section class="panel"><details open><summary>{html.escape(sub)} · {html.escape(ses)} '
                        f'({len(record["scans"])} images)</summary>{"".join(panels)}</details></section>')

    threshold_note = (f'Images with a score above {artifact_threshold:g} are flagged.' if artifact_threshold is not None
                      else 'No threshold set (--artifact-threshold): no image is flagged here; the cohort report '
                           'flags outliers relative to all images of the same contrast.')
    text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Preprocessing QC {html.escape(sub)}</title>
  <style>{STYLE}</style>
</head>
<body>
  <h1>Preprocessing QC: {html.escape(sub)}</h1>
  <p><a href="../index.html">Cohort report</a> · {len(records)} session(s), {len(scans)} image(s)</p>
  {banner}
  <section class="panel">
    <h2>HACA3+ contrast space θ</h2>
    <p class="note">θ encodes the contrast of each source image (Zuo et al. 2023, Fig. of the θ space). Images
    of one contrast should lie close together; stars mark the harmonization target of each contrast. An image far
    from the others of its contrast deserves a look.</p>
    {f'<img src="data:image/png;base64,{theta_png}">' if theta_png else '<p>No θ values (harmonization skipped or failed).</p>'}
  </section>
  <section class="panel">
    <h2>Artifact severity</h2>
    <p class="note">Score of the raw image (Hays et al., MIDL 2025). {html.escape(threshold_note)}</p>
    {f'<img src="data:image/png;base64,{artifact_png}">' if artifact_png else '<p>No artifact scores.</p>'}
  </section>
  <section class="panel">
    <h2>Images</h2>
    <table><thead><tr><th>Image</th><th>Session</th><th>Contrast</th><th>Acquisition</th><th>Voxels (mm)</th>
    <th>Super-res.</th><th>θ</th><th>Artifact</th><th>Brain (ml)</th><th>Mask Dice</th><th>Warnings</th></tr></thead>
    <tbody>{table or '<tr><td colspan="11">No completed session</td></tr>'}</tbody></table>
  </section>
  {''.join(sections)}
</body>
</html>
"""
    target = out_root / pc.QC / sub / f'{sub}_preproc_qc.html'
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name('.tmp_' + target.name)
    tmp.write_text(text)
    tmp.replace(target)
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, required=True, help='Output BIDS directory of the preprocessing.')
    p.add_argument('--bids-dir', type=Path, help='Input BIDS directory (for the raw-image rows).')
    p.add_argument('--subjects', help='Comma-separated IDs. Default: all processed subjects.')
    p.add_argument('--template', type=Path, help='Template used for the registration.')
    p.add_argument('--template-mask', type=Path, help='Brain mask of the template (outline in the figures).')
    p.add_argument('--artifact-threshold', type=float)
    p.add_argument('--artifact-mad', type=float, default=3.0, help='Outlier rule of the cohort report. Default: 3')
    p.add_argument('--refresh-theta', action='store_true',
                   help='Recompute theta/eta from the kept HACA3+ tables first, then rewrite the cohort report too.')
    args = p.parse_args(argv)
    subjects = ([s if s.startswith('sub-') else 'sub-' + s for s in args.subjects.split(',')] if args.subjects
                else sorted(p.name for p in (args.out_dir / pc.DERIV).glob('sub-*') if p.is_dir()))
    if args.refresh_theta:
        import logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
        sys.path.insert(0, str(ROOT / 'Pipeline'))
        from preproc_bids import refresh_thetas
        changed = refresh_thetas(args.out_dir, set(subjects))
        print(f'theta recomputed for {len(changed)} subject(s)')
    for sub in subjects:
        print(write_subject_report(args.out_dir, sub, args.template, args.artifact_threshold, args.bids_dir,
                                   args.template_mask))
    if args.refresh_theta:
        print(pc.write_cohort_report(args.out_dir, args.artifact_mad, args.artifact_threshold))


if __name__ == '__main__':
    main()
