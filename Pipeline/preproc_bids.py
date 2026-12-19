#!/usr/bin/env python3
"""Preprocess the anatomical images of a BIDS dataset into a new, harmonized BIDS dataset.

Per image of a supported contrast (T1w, T2w, FLAIR, PDw; contrast-enhanced T1w is left out):
  1. N4 bias field correction (ANTs)
  2. ECLARE super-resolution, only for 2D acquisitions with anisotropic voxels
  3. rigid registration to MNI152NLin2009aAsym (ANTs), resampled to the 1 mm 192x224x192 grid
     HACA3+ expects; every image goes to the session's reference image (T1w if available),
     the reference image to the template, and both transforms are applied in one resampling
  4. brain mask (HD-BET), for QC (brain volume, overlap with the template mask) only; the images
     are not skull-stripped: HACA3+ was trained on head images and produces patchy, implausible
     contrast on skull-stripped input
  5. contrast harmonization (HACA3+) of the registered head images, all images of a session as
     sources; HACA3+ removes the background outside the head itself
plus the artifact severity score of the raw image (artifact_scoring) and the HACA3+ contrast
code theta of every image for the QC report.

Output (--out-dir, a new BIDS dataset, never inside the input dataset):
  sub-*/[ses-*/]anat/<input name>.nii.gz + .json      harmonized head images, same names as the input
  derivatives/inim_preproc/sub-*/...                   intermediate images, transforms, tables
  derivatives/inim_preproc/qc/sub-*/*_preproc_qc.html  report per subject, all sessions and contrasts

GPU steps (2, 4, 5, artifact score) run in the inim-preproc container
(pixi run prepare-preproc-image); the ANTs steps run in this Python environment.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='mplcfg_'))

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'hpc'))
import preproc_common as pc  # noqa: E402  (standard library only, shared with the workstation driver)

VERSION = '1.1.0'  # 1.1.0: HACA3+ on head images, outputs not skull-stripped
GRID_SHAPE = (192, 224, 192)
HACA3_MODEL = '/opt/haca3-plus/harmonization.pt'
HACA3_FUSION = '/opt/haca3-plus/fusion.pt'
DEFAULT_ETA = (0.3, 0.5)  # haca3-test defaults when a target theta is given
DEFAULT_NORM = 1000.0
# QC warnings (not failures)
BRAIN_VOLUME_ML = (800.0, 2200.0)
MIN_MASK_DICE = 0.85

log = logging.getLogger('preproc')


class DataProblem(Exception):
    """The input cannot be processed as it is (the session is skipped, the run fails at the end)."""


# --- small helpers ---

def tmp_for(path: Path) -> Path:
    return path.with_name('.tmp_' + path.name)


def save_nifti(data, affine, path: Path, header=None, dtype=np.float32):
    """Write atomically, so an interrupted run never leaves a truncated output that is later reused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine, header)
    image.set_data_dtype(dtype)
    tmp = tmp_for(path)
    nib.save(image, str(tmp))
    os.replace(tmp, path)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_for(path)
    tmp.write_text(json.dumps(data, indent=2, default=str) + '\n')
    os.replace(tmp, path)


def read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text()) if path and Path(path).is_file() else {}
    except (OSError, ValueError):
        return {}


def load_3d(path: Path):
    """A readable 3D image (a 4D image with one volume is squeezed), else DataProblem."""
    try:
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)  # reads all voxels: detects truncated files
    except Exception as error:  # nibabel raises several types for broken files
        raise DataProblem(f'unreadable image {path.name}: {error}') from error
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3 or min(data.shape) < 2:
        raise DataProblem(f'{path.name}: expected a 3D image, got shape {data.shape}')
    if not np.isfinite(data).all():
        data = np.nan_to_num(data)
    return nib.Nifti1Image(data.astype(np.float32), image.affine, image.header)


def super_resolution_decision(zooms, acquisition, min_slice=1.5, min_ratio=1.5):
    """(apply, reason): ECLARE for anisotropic images that are not declared 3D acquisitions."""
    zooms = [float(z) for z in zooms]
    axis = int(np.argmax(zooms))
    through = zooms[axis]
    inplane = [z for i, z in enumerate(zooms) if i != axis]
    ratio = through / max(inplane)
    geometry = f'voxels {"x".join(f"{z:.2f}" for z in zooms)} mm, slice/in-plane ratio {ratio:.1f}'
    anisotropic = through >= min_slice and ratio >= min_ratio
    if str(acquisition).upper() == '3D':
        note = ' (anisotropic, but declared 3D: no super-resolution)' if anisotropic else ''
        return False, f'3D acquisition, {geometry}{note}'
    if anisotropic:
        return True, f'{acquisition or "unknown"} acquisition, {geometry}'
    return False, f'{acquisition or "unknown"} acquisition, {geometry}: not anisotropic enough'


def parse_artifact_score(text: str) -> float:
    """Score from artifact_scoring's '<path>, avg_score, <value>' line."""
    for line in reversed(text.strip().splitlines()):
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3 and parts[-2] == 'avg_score':
            return float(parts[-1])
    raise ValueError(f'no avg_score in {text[:200]!r}')


def _clean_keys(row):
    return {(k or '').strip(): (v or '').strip() for k, v in row.items()}


def parse_haca3_thetas(sources_txt: Path, n_sources: int, min_background_rows=3):
    """{'theta': [t1, t2], 'eta': [e1, e2], 'slices': n} per source image (or None) from haca3-test's
    per-slice <prefix>_sources.txt (axial slices of the 224-padded volume).

    Empty slices all receive the same code; a (theta, eta) row that occurs at least
    min_background_rows times in the file is taken as background and left out. The median over the
    remaining slices is robust to the extreme codes of slices with little brain. (haca3-test itself
    averages a fixed central slab of 20 slices for target images; haca3-encode averages slices with
    at least 1 % foreground.)
    """
    rows = []
    with Path(sources_txt).open(newline='') as stream:
        for row in map(_clean_keys, csv.DictReader(stream)):
            name = row.get('img', '')
            if not name.startswith('source'):
                continue
            theta = tuple(row[k] for k in sorted(row) if k.lower().startswith('theta') and row[k] != '')
            eta = tuple(row[k] for k in sorted(row) if k.lower().startswith('eta') and row[k] != '')
            if theta:
                rows.append((int(name[len('source'):]), theta, eta))
    counts = {}
    for _, theta, eta in rows:
        counts[theta + eta] = counts.get(theta + eta, 0) + 1
    background = {key for key, n in counts.items() if n >= min_background_rows}
    per_source = {i: [] for i in range(n_sources)}
    for index, theta, eta in rows:
        if index in per_source and theta + eta not in background:
            per_source[index].append((theta, eta))
    result = []
    for i in range(n_sources):
        if not per_source[i]:
            result.append(None)
            continue
        thetas = np.array([[float(v) for v in theta] for theta, _ in per_source[i]])
        etas = [[float(v) for v in eta] for _, eta in per_source[i] if eta]
        result.append({'theta': np.median(thetas, axis=0).round(6).tolist(),
                       'eta': np.median(np.array(etas), axis=0).round(6).tolist() if etas else None,
                       'slices': len(per_source[i])})
    return result


THETA_METHOD = 'median over non-background axial slices of haca3-test sources.txt'


def theta_entry(parsed):
    return ({'theta': None, 'eta': None} if parsed is None else
            {'theta': parsed['theta'], 'eta': parsed['eta'], 'theta_method': THETA_METHOD})


def refresh_thetas(out_root: Path, subjects=None):
    """Recompute theta/eta of finished sessions from the kept *_sources.txt tables (no HACA3+ rerun) and
    update theta.json, the session record and the output sidecars. Returns the subjects changed."""
    out_root = Path(out_root)
    deriv = out_root / pc.DERIV
    changed = set()
    for marker in sorted(deriv.glob('sub-*/**/anat/*_preproc.json')):
        sub = marker.relative_to(deriv).parts[0]
        if subjects and sub not in subjects:
            continue
        record = read_json(marker)
        scans = record.get('scans', [])
        harmonized = [s['files'].get('harmonized') for s in scans]
        if not scans or not all(harmonized):
            continue
        out_dir = out_root / Path(harmonized[0]).parent
        sources = sorted(out_dir.glob('*_sources.txt'))
        if not sources:
            log.warning('%s: no *_sources.txt in %s', marker.name, out_dir)
            continue
        thetas_file = out_dir / 'theta.json'
        thetas = read_json(thetas_file)
        image_targets = (image_target_thetas(out_dir, len(scans))
                         if record.get('settings', {}).get('harmonization', {}) and
                         record['settings']['harmonization'].get('mode') == 'image' else [None] * len(scans))
        for scan, parsed, target in zip(scans, parse_haca3_thetas(sources[0], len(scans)), image_targets):
            entry = theta_entry(parsed)
            if target is not None:
                entry['target_theta'] = target
                scan['target_theta'] = target
            thetas.setdefault(scan['key'], {}).update(entry)
            scan['theta'], scan['eta'] = entry['theta'], entry['eta']
            final = scan['files'].get('final')
            sidecar_path = out_root / Path(final).with_name(pc.strip_nii(Path(final).name) + '.json') if final else None
            if sidecar_path and sidecar_path.exists():
                sidecar = read_json(sidecar_path)
                sidecar.setdefault('InimPreprocessing', {}).update(
                    {'Theta': entry['theta'], 'Eta': entry['eta'], 'ThetaMethod': THETA_METHOD})
                write_json(sidecar_path, sidecar)
        write_json(thetas_file, thetas)
        write_json(marker, record)
        changed.add(sub)
        log.info('%s: theta recomputed from %s', marker.name, sources[0].name)
    return sorted(changed)


def image_target_thetas(directory: Path, n_images: int):
    """Target theta per image (in --out-path order) from the single <first output>_targets.txt that
    haca3-test writes for all targets of a call (rows target0, target1, ...); None where missing."""
    files = sorted(Path(directory).glob('*_targets.txt'))
    parsed = parse_haca3_targets(files[0]) if files else []
    return [parsed[i] if i < len(parsed) else None for i in range(n_images)]


def parse_haca3_targets(targets_txt: Path):
    """[theta of target0, ...] from <prefix>_targets.txt (header img,theta0,theta1,eta0,eta1)."""
    found = {}
    with Path(targets_txt).open(newline='') as stream:
        for position, row in enumerate(map(_clean_keys, csv.DictReader(stream))):
            name = row.get('img', '')
            index = int(name[len('target'):]) if name.startswith('target') and name[6:].isdigit() else position
            found[index] = [float(v) for k, v in row.items() if k.lower().startswith('theta') and v != '']
    return [found.get(i) for i in range(max(found) + 1)] if found else []


def load_haca3_targets(path):
    """{'mode': 'image'|'theta', 'targets': {contrast: ...}, 'digest': str} from HACA3_TARGETS.

    A directory holds preprocessed target images named <contrast>.nii.gz (e.g. FLAIR.nii.gz);
    a JSON file maps contrasts to {"theta": [t1, t2], "eta": [e1, e2], "norm": 1000} or [t1, t2].
    """
    path = Path(path)
    targets = {}
    if path.is_dir():
        for contrast in pc.CONTRASTS:
            image = path / f'{contrast}.nii.gz'
            if image.is_file():
                targets[contrast] = str(image.resolve())
        mode = 'image'
        digest_source = b''.join(Path(targets[c]).read_bytes() for c in sorted(targets))
    elif path.is_file():
        raw = json.loads(path.read_text())
        provenance = raw.pop('_provenance', None)
        if not (isinstance(provenance, dict) and str(provenance.get('method', '')).startswith('haca3-test target')):
            log.warning('%s: theta targets without HACA3+ target-code provenance. Only theta/eta that haca3-test '
                        'computed for a target image give the intended contrast; values taken from the source '
                        'codes (*_sources.txt, report theta, the first make_haca3_theta_targets.py) gave T1w '
                        'images FLAIR contrast. Prefer image targets or scripts/make_haca3_theta_targets.py.',
                        path)
        for contrast, value in raw.items():
            if contrast not in pc.CONTRASTS:
                raise SystemExit(f'{path}: unknown contrast {contrast!r}; use {", ".join(pc.CONTRASTS)}')
            value = {'theta': value} if isinstance(value, list) else dict(value)
            if len(value.get('theta', [])) != 2:
                raise SystemExit(f'{path}: {contrast} needs "theta": [t1, t2]')
            value.setdefault('eta', list(DEFAULT_ETA))
            value.setdefault('norm', DEFAULT_NORM)
            targets[contrast] = value
        mode = 'theta'
        digest_source = json.dumps(targets, sort_keys=True).encode()
    else:
        raise SystemExit(f'HACA3+ targets not found: {path}')
    if not targets:
        raise SystemExit(f'No HACA3+ targets in {path} (expected <contrast>.nii.gz or a JSON file)')
    return {'mode': mode, 'targets': targets, 'digest': hashlib.sha256(digest_source).hexdigest()[:12],
            'source': str(path)}


def reference_grid(template: Path, shape=GRID_SHAPE) -> nib.Nifti1Image:
    """1 mm grid of the given shape centred on the template, with the template's axis directions."""
    tpl = nib.load(str(template))
    directions = tpl.affine[:3, :3] / np.linalg.norm(tpl.affine[:3, :3], axis=0)
    centre = tpl.affine @ np.append((np.array(tpl.shape[:3]) - 1) / 2, 1)
    affine = np.eye(4)
    affine[:3, :3] = directions
    affine[:3, 3] = centre[:3] - directions @ ((np.array(shape) - 1) / 2)
    return nib.Nifti1Image(np.zeros(shape, np.uint8), affine)


def dice(a, b):
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    total = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / total) if total else float('nan')


# --- the pipeline ---

class Preprocessor:
    def __init__(self, args):
        self.args = args
        self.bids = args.bids_dir.resolve()
        self.out = args.out_dir.resolve()
        self.deriv = self.out / pc.DERIV
        self.targets = None if args.skip_harmonization else load_haca3_targets(args.haca3_targets)
        self.template = args.template.resolve()
        self.template_mask = args.template_mask.resolve() if args.template_mask else None
        self.image_record = read_json(self._sif_record())

    def _sif_record(self):
        from utils.container_runtime import image_path
        try:
            return image_path('preproc').with_suffix('.json')
        except Exception:
            return None

    # Container calls. Paths are bound at the same location inside the container.
    def container(self, args, binds, workdir: Path):
        from utils.container_runtime import run_container
        binds = sorted({str(Path(b).resolve()) for b in binds} | {str(workdir.resolve())})
        workdir.mkdir(parents=True, exist_ok=True)
        run_container('preproc', [str(a) for a in args], binds=[f'{b}:{b}' for b in binds], gpu=True,
                      workdir=str(workdir.resolve()), home=str(workdir.resolve()))

    def settings(self):
        return {'version': VERSION, 'template': str(self.template),
                'harmonization': None if self.targets is None else
                {k: self.targets[k] for k in ('mode', 'digest', 'source')},
                'sr_min_slice_mm': self.args.sr_min_slice, 'sr_min_ratio': self.args.sr_min_ratio,
                'sr_inplane_mm': self.args.sr_inplane_res, 'eclare_n_patches': self.args.eclare_n_patches}

    def write_dataset_files(self):
        self.out.mkdir(parents=True, exist_ok=True)
        description = self.out / 'dataset_description.json'
        if not description.exists():
            source = read_json(self.bids / 'dataset_description.json')
            write_json(description, {
                'Name': f'{source.get("Name", self.bids.name)} (INIM preprocessed)',
                'BIDSVersion': source.get('BIDSVersion', '1.9.0'),
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': pc.PIPELINE, 'Version': VERSION,
                                 'Description': 'N4 (ANTs), ECLARE super-resolution of 2D acquisitions, rigid '
                                                f'registration to {pc.SPACE} 1 mm 192x224x192 (ANTs), HD-BET, '
                                                'HACA3+ harmonization'}],
                'SourceDatasets': [{'Name': source.get('Name', self.bids.name)}],
            })
        for name in ('participants.tsv', 'participants.json'):
            if (self.bids / name).is_file() and not (self.out / name).exists():
                shutil.copy2(self.bids / name, self.out / name)

    # --- per image ---

    def n4(self, rec, src: Path, d: Path):
        out, field_path = d / f'{rec["prefix"]}_desc-n4_{rec["contrast"]}.nii.gz', \
            d / f'{rec["prefix"]}_desc-biasfield_{rec["contrast"]}.nii.gz'
        rec['files'].update(n4=out, biasfield=field_path)
        if out.exists() and field_path.exists():
            return out
        import ants
        image = load_3d(src)
        data = np.clip(image.get_fdata(dtype=np.float32), 0, None)
        work = self.work / rec['key']
        work.mkdir(parents=True, exist_ok=True)
        save_nifti(data, image.affine, work / 'n4_input.nii.gz')
        img = ants.image_read(str(work / 'n4_input.nii.gz'))
        field = ants.n4_bias_field_correction(img, mask=ants.get_mask(img), shrink_factor=4,
                                              return_bias_field=True)
        corrected = img.numpy() / np.maximum(field.numpy(), 1e-6)
        ants.image_write(img.new_image_like(corrected.astype(np.float32)), str(tmp_for(out)))
        ants.image_write(field, str(tmp_for(field_path)))
        os.replace(tmp_for(out), out)
        os.replace(tmp_for(field_path), field_path)
        return out

    def super_resolution(self, rec, src: Path, d: Path):
        if not rec['super_resolution']:
            return src
        out = d / f'{rec["prefix"]}_desc-eclare_{rec["contrast"]}.nii.gz'
        psf = d / f'{rec["prefix"]}_desc-espreso_{rec["contrast"]}psf.png'
        rec['files']['eclare'] = out
        if psf.exists():
            rec['files']['espreso_psf'] = psf
        if out.exists():
            return out
        work = self.work / rec['key'] / 'eclare'
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        spacing = [float(z) for z in nib.load(str(src)).header.get_zooms()[:3]]
        axis = int(np.argmax(spacing))
        # ECLARE upsamples to the in-plane resolution; coarsen very fine in-plane grids first, because
        # the result is resampled to 1 mm anyway and the slice ratio sets ECLARE's scale factor.
        target = [s if i == axis else max(s, self.args.sr_inplane_res) for i, s in enumerate(spacing)]
        if np.allclose(target, spacing):
            shutil.copy2(src, work / 'input.nii.gz')
        else:
            import ants  # keeps the voxel axes and direction, unlike an axis-aligned resampling
            img = ants.resample_image(ants.image_read(str(src)), target, use_voxels=False, interp_type=4)
            ants.image_write(img.new_image_like(np.clip(img.numpy(), 0, None)), str(work / 'input.nii.gz'))
            rec['eclare_input_spacing'] = [round(s, 3) for s in target]
        self.container(['run-eclare', '--in-fpath', work / 'input.nii.gz', '--out-dir', work / 'out',
                        '--gpu-id', '0', '--n-patches', self.args.eclare_n_patches], [work], work)
        found = sorted((work / 'out').glob('*_eclare.nii*'))
        if len(found) != 1:
            raise RuntimeError(f'{rec["key"]}: ECLARE wrote {len(found)} outputs: {found}')
        result = nib.load(str(found[0]))
        save_nifti(np.clip(result.get_fdata(dtype=np.float32), 0, None), result.affine, out)
        plots = sorted((work / 'out').glob('*_espreso_psf_plot.png'))
        if plots:
            shutil.copy2(plots[0], psf)
            rec['files']['espreso_psf'] = psf
        shutil.rmtree(work, ignore_errors=True)
        return out

    def artifact_score(self, rec, src: Path, d: Path):
        out = d / f'{rec["prefix"]}_desc-artifact_{rec["contrast"]}.json'
        rec['files']['artifact'] = out
        if not out.exists():
            work = self.work / rec['key'] / 'artifact'
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            # The scorer takes slices along the third voxel axis: reorient to RAS so that these are axial.
            nib.save(nib.as_closest_canonical(load_3d(src)), str(work / 'image.nii.gz'))
            self.container(['bash', '-c', 'ln -sf /opt/artifact_scoring/*.pth . && '
                            'python /opt/artifact_scoring/test.py --nifti-path "$1" --gpu 0',
                            'artifact', work / 'image.nii.gz'], [work], work)
            results = sorted((work / 'outputs').glob('*_artifact_score.txt'))
            if not results:
                raise RuntimeError(f'{rec["key"]}: artifact_scoring wrote no score')
            score = parse_artifact_score(results[0].read_text())
            write_json(out, {'artifact_score': score, 'method': 'artifact_scoring (Hays et al., MIDL 2025)',
                             'input': 'raw image reoriented to RAS, axial slices of the central 60 %',
                             'interpretation': 'higher means more severe artifacts; no published cut-off'})
            shutil.rmtree(work, ignore_errors=True)
        rec['artifact_score'] = read_json(out).get('artifact_score')

    # --- per session ---

    def register(self, records, inputs, d: Path, grid_path: Path):
        import ants
        ref = min(records, key=lambda r: (r['contrast'] != 'T1w', max(r['registration_zooms']),
                                          pc.CONTRASTS.index(r['contrast'])))
        ref_xfm = d / f'{ref["prefix"]}_from-{ref["contrast"]}_to-{pc.SPACE}_mode-image_xfm.mat'
        fixed = ants.image_read(str(self.template))
        grid = ants.image_read(str(grid_path))
        ref_img = ants.image_read(str(inputs[ref['key']]))
        work = self.work / 'registration'
        work.mkdir(parents=True, exist_ok=True)
        if not ref_xfm.exists():
            log.info('%s: rigid registration to %s', ref['key'], pc.SPACE)
            reg = ants.registration(fixed=fixed, moving=ref_img, type_of_transform='Rigid',
                                    outprefix=str(work / f'{ref["key"]}_'))
            shutil.copy2(reg['fwdtransforms'][0], tmp_for(ref_xfm))
            os.replace(tmp_for(ref_xfm), ref_xfm)
        for rec in records:
            transforms = [ref_xfm]
            if rec is not ref:
                xfm = d / f'{rec["prefix"]}_from-{rec["contrast"]}_to-{ref["contrast"]}ref_mode-image_xfm.mat'
                if not xfm.exists():
                    log.info('%s: rigid registration to %s', rec['key'], ref['key'])
                    reg = ants.registration(fixed=ref_img, moving=ants.image_read(str(inputs[rec['key']])),
                                            type_of_transform='Rigid', outprefix=str(work / f'{rec["key"]}_'))
                    shutil.copy2(reg['fwdtransforms'][0], tmp_for(xfm))
                    os.replace(tmp_for(xfm), xfm)
                transforms.append(xfm)  # ANTs applies the list last-first: image -> reference -> MNI
            out = d / f'{rec["prefix"]}_space-{pc.SPACE}_desc-registered_{rec["contrast"]}.nii.gz'
            rec['reference'] = ref['key']
            rec['transforms'] = [str(t.relative_to(self.out)) for t in transforms]
            rec['files']['registered'] = out
            if not out.exists():
                warped = ants.apply_transforms(fixed=grid, moving=ants.image_read(str(inputs[rec['key']])),
                                               transformlist=[str(t) for t in transforms], interpolator='bSpline')
                warped = warped.new_image_like(np.clip(warped.numpy(), 0, None).astype(np.float32))
                ants.image_write(warped, str(tmp_for(out)))
                os.replace(tmp_for(out), out)

    def brain_extraction(self, records, d: Path):
        for rec in records:
            rec['files']['mask'] = d / f'{rec["prefix"]}_space-{pc.SPACE}_desc-{rec["contrast"]}brain_mask.nii.gz'
            # Skull-stripped images of version 1.0.0 are no longer used.
            (d / f'{rec["prefix"]}_space-{pc.SPACE}_desc-brain_{rec["contrast"]}.nii.gz').unlink(missing_ok=True)
        todo = [r for r in records if not r['files']['mask'].exists()]
        if not todo:
            return
        work = self.work / 'hdbet'
        shutil.rmtree(work, ignore_errors=True)
        (work / 'in').mkdir(parents=True)
        for rec in todo:
            shutil.copy2(rec['files']['registered'], work / 'in' / f'{rec["key"]}.nii.gz')
        log.info('HD-BET for %d images', len(todo))
        self.container(['hd-bet', '-i', work / 'in', '-o', work / 'out', '-device', 'cuda', '--save_bet_mask'],
                       [work], work)
        for rec in todo:
            mask_img = nib.load(str(work / 'out' / f'{rec["key"]}_bet.nii.gz'))
            save_nifti(np.asanyarray(mask_img.dataobj) > 0, mask_img.affine, rec['files']['mask'], dtype=np.uint8)
        shutil.rmtree(work, ignore_errors=True)

    def harmonize(self, records, d: Path):
        mode, targets = self.targets['mode'], self.targets['targets']
        missing = sorted({r['contrast'] for r in records} - set(targets))
        if missing:
            raise DataProblem(f'no HACA3+ target for {", ".join(missing)} in {self.targets["source"]}')
        out_dir = d / f'haca3-head-{self.targets["digest"]}'  # 'head': input not skull-stripped (1.1.0)
        for rec in records:
            rec['files']['harmonized'] = out_dir / f'{rec["key"]}_harmonized_fusion.nii.gz'
        thetas_file = out_dir / 'theta.json'
        if not (thetas_file.exists() and all(r['files']['harmonized'].exists() for r in records)):
            work = self.work / 'haca3'
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)
            out_dir.mkdir(parents=True)
            cmd, binds = ['haca3-test'], [out_dir, work, d]
            for rec in records:
                cmd += ['--in-path', rec['files']['registered']]
            for rec in records:
                target = targets[rec['contrast']]
                if mode == 'image':
                    cmd += ['--target-image', target]
                    binds.append(Path(target).parent)
                else:
                    cmd += ['--target-theta', *target['theta'], '--target-eta', *target['eta'],
                            '--norm-val', target['norm']]
                cmd += ['--out-path', out_dir / f'{rec["key"]}.nii.gz']
            cmd += ['--harmonization-model', HACA3_MODEL, '--fusion-model', HACA3_FUSION, '--save-intermediate',
                    '--intermediate-out-dir', work / 'intermediate', '--gpu-id', '0']
            log.info('HACA3+ for %d images (%s targets)', len(records), mode)
            self.container(cmd, binds, work)
            for rec in records:
                if not rec['files']['harmonized'].exists():
                    raise RuntimeError(f'HACA3+ wrote no {rec["files"]["harmonized"].name}')
            write_json(thetas_file, self.read_thetas(records, work / 'intermediate', out_dir))
            for stale in d.glob('haca3-*'):  # results of version 1.0.0 (skull-stripped input)
                if stale.is_dir() and not stale.name.startswith('haca3-head-'):
                    shutil.rmtree(stale, ignore_errors=True)
            # Keep the theta tables; the 224^3 intermediate volumes are large and only needed here.
            for name in (out_dir.glob('*_harmonized_axial.nii.gz'), out_dir.glob('*_harmonized_coronal.nii.gz'),
                         out_dir.glob('*_harmonized_sagittal.nii.gz')):
                for path in name:
                    path.unlink()
            shutil.rmtree(work, ignore_errors=True)
        thetas = read_json(thetas_file)
        for rec in records:
            entry = thetas.get(rec['key'], {})
            rec['theta'], rec['eta'] = entry.get('theta'), entry.get('eta')
            rec['target_theta'] = entry.get('target_theta')
            rec['harmonization_target'] = (Path(targets[rec['contrast']]).name if mode == 'image'
                                           else f'theta {targets[rec["contrast"]]["theta"]}')

    def read_thetas(self, records, intermediate: Path, out_dir: Path):
        result = {r['key']: {} for r in records}
        sources = sorted(intermediate.glob('*_sources.txt'))
        if sources:
            for rec, parsed in zip(records, parse_haca3_thetas(sources[0], len(records))):
                result[rec['key']].update(theta_entry(parsed))
            for path in sources + sorted(intermediate.glob('*_targets.txt')):
                shutil.copy2(path, out_dir / path.name)
        else:
            log.warning('HACA3+ wrote no *_sources.txt; theta values are unavailable')
        for rec in records:
            if self.targets['mode'] == 'theta':
                result[rec['key']]['target_theta'] = self.targets['targets'][rec['contrast']]['theta']
        if self.targets['mode'] == 'image':
            for rec, theta in zip(records, image_target_thetas(intermediate, len(records))):
                result[rec['key']]['target_theta'] = theta
        return result

    def finalize(self, records, grid: nib.Nifti1Image, template_mask, anat_out: Path):
        for rec in records:
            source = (rec['files'].get('harmonized') if self.targets else None) or rec['files']['registered']
            image = nib.load(str(source))
            data = image.get_fdata(dtype=np.float32)
            if data.shape != GRID_SHAPE:
                raise RuntimeError(f'{source.name}: shape {data.shape}, expected {GRID_SHAPE}')
            mask = np.asanyarray(nib.load(str(rec['files']['mask'])).dataobj) > 0  # QC only, not applied
            data = np.clip(data, 0, None)
            header = nib.Nifti1Header()
            header.set_xyzt_units('mm')
            final = anat_out / (pc.strip_nii(Path(rec['source']).name) + '.nii.gz')
            out_image = nib.Nifti1Image(data.astype(np.float32), grid.affine, header)
            out_image.set_sform(grid.affine, code=4)
            out_image.set_qform(grid.affine, code=4)
            final.parent.mkdir(parents=True, exist_ok=True)
            nib.save(out_image, str(tmp_for(final)))
            os.replace(tmp_for(final), final)
            rec['files']['final'] = final
            rec['brain_volume_ml'] = round(float(mask.sum()) / 1000, 1)  # 1 mm³ voxels
            rec['mask_dice'] = None if template_mask is None else round(dice(mask, template_mask), 3)
            warnings = rec.setdefault('warnings', [])
            if not BRAIN_VOLUME_ML[0] <= rec['brain_volume_ml'] <= BRAIN_VOLUME_ML[1]:
                warnings.append(f'brain mask volume {rec["brain_volume_ml"]:.0f} ml (check brain extraction)')
            if rec['mask_dice'] is not None and rec['mask_dice'] < MIN_MASK_DICE:
                warnings.append(f'brain mask overlaps the template brain mask with Dice {rec["mask_dice"]:.2f} '
                                '(check registration)')
            threshold = self.args.artifact_threshold
            rec['artifact_flag'] = bool(threshold is not None and rec.get('artifact_score') is not None
                                        and rec['artifact_score'] > threshold)
            sidecar = read_json(pc.sidecar(self.bids / rec['source']))
            sidecar.update({
                'SkullStripped': False,
                'Sources': [f'bids:raw:{rec["source"]}'],
                'SpatialReference': {'Space': pc.SPACE, 'Resolution': '1 mm isotropic, 192x224x192',
                                     'Template': self.template.name},
                'InimPreprocessing': {
                    'Version': VERSION,
                    'Steps': ['N4BiasFieldCorrection (ANTs)']
                    + (['ECLARE super-resolution'] if rec['super_resolution'] else [])
                    + ['rigid registration (ANTs)', 'HD-BET brain mask (QC only, not applied)']
                    + (['HACA3+ (head image input)'] if self.targets else []),
                    'SuperResolution': rec['super_resolution'], 'SuperResolutionDecision': rec['sr_reason'],
                    'RegistrationReference': rec['reference'], 'Harmonized': bool(self.targets),
                    'HarmonizationTarget': rec.get('harmonization_target'), 'Theta': rec.get('theta'),
                    'Eta': rec.get('eta'), 'ThetaMethod': THETA_METHOD,
                    'ArtifactScore': rec.get('artifact_score'), 'Container': self.image_record.get('versions'),
                },
            })
            write_json(final.with_name(pc.strip_nii(final.name) + '.json'), sidecar)

    def process_session(self, sub, ses, images):
        label = f'{sub}_{ses}' if ses else sub
        d = self.deriv / sub / (ses or '') / 'anat'
        anat_out = self.out / sub / (ses or '') / 'anat'
        marker = d / f'{label}_preproc.json'
        done = read_json(marker)
        if done.get('settings') == self.settings() and done.get('status') == 'complete' and all(
                (self.out / s['files']['final']).exists() for s in done.get('scans', [])):
            log.info('%s: complete, skipping', label)
            return
        self.work = self.out / pc.WORK / sub / (ses or 'nosession')
        records = []
        for path in images:
            info = pc.scan_info(path.name)
            meta = read_json(pc.sidecar(path))
            header = nib.load(str(path)).header
            zooms = [round(float(z), 4) for z in header.get_zooms()[:3]]
            apply, reason = super_resolution_decision(zooms, meta.get('MRAcquisitionType', ''),
                                                      self.args.sr_min_slice, self.args.sr_min_ratio)
            inplane_min = min(z for i, z in enumerate(zooms) if i != int(np.argmax(zooms)))
            records.append({**info, 'session': ses, 'source': str(path.relative_to(self.bids)),
                            'acquisition': meta.get('MRAcquisitionType', 'unknown'), 'zooms': zooms,
                            'shape': list(header.get_data_shape()[:3]), 'super_resolution': apply, 'sr_reason': reason,
                            'registration_zooms': ([max(inplane_min, self.args.sr_inplane_res)] * 3 if apply else zooms),
                            'files': {}, 'warnings': []})
        inputs = {}
        for rec in records:
            src = self.bids / rec['source']
            log.info('%s: %s', rec['key'], rec['sr_reason'])
            self.artifact_score(rec, src, d)
            n4 = self.n4(rec, src, d)
            inputs[rec['key']] = self.super_resolution(rec, n4, d)
        grid = reference_grid(self.template)
        grid_path = self.work / 'grid.nii.gz'
        save_nifti(np.zeros(GRID_SHAPE), grid.affine, grid_path, dtype=np.uint8)
        self.register(records, inputs, d, grid_path)
        self.brain_extraction(records, d)
        if self.targets:
            self.harmonize(records, d)
        template_mask = None
        if self.template_mask:
            import ants
            resampled = ants.resample_image_to_target(ants.image_read(str(self.template_mask)),
                                                      ants.image_read(str(grid_path)), interp_type='nearestNeighbor')
            template_mask = resampled.numpy() > 0
        self.finalize(records, grid, template_mask, anat_out)
        scans = []
        for rec in records:
            entry = {k: v for k, v in rec.items() if k not in ('files', 'registration_zooms')}
            entry['files'] = {k: str(Path(v).relative_to(self.out)) for k, v in rec['files'].items()}
            scans.append(entry)
        write_json(marker, {'subject': sub, 'session': ses, 'status': 'complete', 'settings': self.settings(),
                            'finished': datetime.now().isoformat(timespec='seconds'), 'scans': scans})
        shutil.rmtree(self.work, ignore_errors=True)
        for parent in (self.work.parent, self.work.parent.parent):  # work/sub-*, work/ when empty
            try:
                parent.rmdir()
            except OSError:
                break

    def process_subject(self, sub):
        """Number of failed sessions."""
        images, skipped = pc.find_scans(self.bids, sub)
        for path, reason in skipped:
            log.info('%s: left out (%s)', path.relative_to(self.bids), reason)
        sessions = {}
        for path in images:
            sessions.setdefault(pc.scan_info(path.name)['ses'], []).append(path)
        if not sessions:
            log.error('%s: no T1w, T2w, FLAIR or PDw image', sub)
            return 1
        sessions_tsv = self.bids / sub / f'{sub}_sessions.tsv'
        if sessions_tsv.is_file():
            (self.out / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(sessions_tsv, self.out / sub / sessions_tsv.name)
        failures = 0
        for ses, paths in sorted(sessions.items(), key=lambda kv: kv[0] or ''):
            label = f'{sub}_{ses}' if ses else sub
            try:
                self.process_session(sub, ses, paths)
            except DataProblem as error:
                failures += 1
                log.error('%s: SKIPPED (data problem): %s', label, error)
            except Exception:  # keep going with the other sessions, fail the run at the end
                failures += 1
                log.exception('%s: FAILED', label)
        from preproc_qc import write_subject_report
        try:
            report = write_subject_report(self.out, sub, self.template, self.args.artifact_threshold, self.bids,
                                          self.template_mask)
            log.info('%s: report %s', sub, report)
        except Exception:
            failures += 1
            log.exception('%s: report FAILED', sub)
        return failures


def resolve_subjects(bids: Path, values):
    known = sorted(p.name for p in bids.glob('sub-*') if p.is_dir())
    if not values:
        return known
    wanted = [v.strip() if v.strip().startswith('sub-') else 'sub-' + v.strip() for v in values.split(',') if v.strip()]
    missing = [w for w in wanted if w not in known]
    if missing:
        raise SystemExit(f'Not in {bids}: {", ".join(missing)}')
    return wanted


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bids-dir', type=Path, required=True, help='Input BIDS dataset (read only).')
    p.add_argument('--out-dir', type=Path, required=True, help='Output BIDS dataset (created if missing).')
    p.add_argument('--subjects', help='Comma-separated IDs (001 or sub-001). Default: all subjects.')
    p.add_argument('--template', type=Path, required=True,
                   help=f'{pc.SPACE} T1w template at 1 mm (MNI_T1_TEMPLATE, scripts/prepare_atlas.py).')
    p.add_argument('--template-mask', type=Path, help='Brain mask of the template, for the registration QC.')
    p.add_argument('--haca3-targets', type=Path,
                   help='Directory with <contrast>.nii.gz target images or a JSON file with target theta per contrast.')
    p.add_argument('--skip-harmonization', action='store_true',
                   help='Stop after registration and brain mask (e.g. to create HACA3+ target images).')
    p.add_argument('--artifact-threshold', type=float,
                   help='Flag images whose artifact score exceeds this value in the report.')
    p.add_argument('--sr-min-slice', type=float, default=1.5,
                   help='Super-resolution only if the slice spacing is at least this (mm). Default: 1.5')
    p.add_argument('--sr-min-ratio', type=float, default=1.5,
                   help='... and slice spacing / in-plane spacing is at least this. Default: 1.5')
    p.add_argument('--sr-inplane-res', type=float, default=1.0,
                   help='In-plane spacing below this (mm) is resampled to it before ECLARE. Default: 1.0')
    p.add_argument('--eclare-n-patches', type=int, default=1000000, help='ECLARE training patches. Default: 1000000')
    p.add_argument('--run-id', default=datetime.now().strftime('%Y%m%d_%H%M%S'), help='Used in the log file name.')
    args = p.parse_args(argv)
    if not args.skip_harmonization and not args.haca3_targets:
        p.error('--haca3-targets (HACA3_TARGETS) is required unless --skip-harmonization is given')
    bids, out = args.bids_dir.resolve(), args.out_dir.resolve()
    if out == bids or bids in out.parents or out in bids.parents:
        p.error('--out-dir must be a separate directory, neither inside nor above the input dataset')
    for path in (args.template, args.template_mask):
        if path and not path.is_file():
            p.error(f'not found: {path}')
    return args


def main(argv=None):
    args = parse_args(argv)
    subjects = resolve_subjects(args.bids_dir.resolve(), args.subjects)
    pre = Preprocessor(args)
    pre.write_dataset_files()
    failures = 0
    for sub in subjects:
        log_dir = pre.out / pc.LOGS
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_dir / f'preproc_{args.run_id}_{sub}.log')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        log.addHandler(handler)
        try:
            log.info('%s: start (pipeline %s, settings %s)', sub, VERSION, json.dumps(pre.settings()))
            failures += pre.process_subject(sub)
        finally:
            log.removeHandler(handler)
            handler.close()
    if failures:
        log.error('%d session(s) or report(s) failed; see the log above', failures)
        return 1
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    sys.exit(main())
