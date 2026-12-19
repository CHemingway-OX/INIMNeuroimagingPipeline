"""Preprocessing pipeline: input selection, parsers, orchestration with a fake container, reports, driver.

The container tools (ECLARE, HD-BET, HACA3+, artifact_scoring) are replaced by a fake singularity
executable and the two ANTs steps (N4, registration) by simple stand-ins, so the tests need neither
a GPU nor ANTs. They check commands, file names, parsing and the reports, not imaging results.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'Pipeline'))
sys.path.insert(0, str(ROOT / 'hpc'))
import cohort_driver as cd  # noqa: E402
import preproc_bids as pb  # noqa: E402
import preproc_common as pc  # noqa: E402
import preproc_driver as pd  # noqa: E402

FAKE_CONTAINER = r"""#!{python}
import json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as out:
    out.write(json.dumps(args) + '\n')
image = next(i for i, a in enumerate(args) if a.endswith('.sif'))
pwd = Path(args[args.index('--pwd') + 1])
cmd = args[image + 1:]
def values(flag):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == flag]
def save(data, affine, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, np.float32), affine), str(path))
if cmd[0] == 'run-eclare':
    src = nib.load(values('--in-fpath')[0])
    save(src.get_fdata(), src.affine, Path(values('--out-dir')[0]) / 'input_eclare.nii.gz')
elif cmd[0] == 'hd-bet':
    out = Path(cmd[cmd.index('-o') + 1])
    for path in Path(cmd[cmd.index('-i') + 1]).glob('*.nii.gz'):
        src = nib.load(str(path))
        save(src.get_fdata(), src.affine, out / path.name)
        save(src.get_fdata() > 0, src.affine, out / path.name.replace('.nii.gz', '_bet.nii.gz'))
elif cmd[0] == 'haca3-test':
    sources, outs = values('--in-path'), values('--out-path')
    inter = Path(values('--intermediate-out-dir')[0])
    inter.mkdir(parents=True, exist_ok=True)
    for k, (src, out) in enumerate(zip(sources, outs)):
        img = nib.load(src)
        prefix = Path(out).name.replace('.nii.gz', '')
        save(img.get_fdata() * 2, img.affine, Path(out).parent / f'{prefix}_harmonized_fusion.nii.gz')
        save(img.get_fdata(), img.affine, Path(out).parent / f'{prefix}_harmonized_axial.nii.gz')
    prefix = Path(outs[0]).name.replace('.nii.gz', '')
    if values('--target-image'):  # one file for all targets, named after the first output
        (inter / f'{prefix}_targets.txt').write_text('img,theta0,theta1,eta0,eta1\n' + ''.join(
            f'target{k},{0.9 - 0.1 * k:.6f},0.100000,0.3,0.5\n' for k in range(len(outs))))
    rows = ['img,slice,theta0,theta1,eta0,eta1']
    for i in range(len(sources)):
        rows += ['source%d,slice%03d,-49.112076,127.509087,0.245298,-0.289704' % (i, j) for j in range(3)]  # empty
        rows += [f'source{i},slice{j:03d},{0.1 * (i + 1) + 0.01 * j:.6f},{0.5 - 0.1 * i:.6f},0.3,0.5' for j in range(3, 7)]
    (inter / f'{prefix}_sources.txt').write_text('\n'.join(rows) + '\n')
elif cmd[0] == 'bash' and 'artifact_scoring' in cmd[2]:
    (pwd / 'outputs').mkdir(exist_ok=True)
    (pwd / 'outputs' / 'image.nii_artifact_score.txt').write_text(f'{cmd[4]}, avg_score, 0.5000\n')
else:
    sys.exit(f'fake container: unknown command {cmd}')
"""


def write_image(path, shape, zooms=(1, 1, 1), value=100.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros(shape, np.float32)
    sl = tuple(slice(s // 4, 3 * s // 4) for s in shape)
    data[sl] = value
    nib.save(nib.Nifti1Image(data, np.diag([*zooms, 1.0])), str(path))


class CommonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bids = Path(self.tmp.name) / 'BIDS'

    def touch(self, rel):
        path = self.bids / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('x')

    def test_scan_info(self):
        info = pc.scan_info('sub-001_ses-1_acq-sag_run-2_FLAIR.nii.gz')
        self.assertEqual((info['sub'], info['ses'], info['prefix'], info['key']),
                         ('sub-001', 'ses-1', 'sub-001_ses-1_acq-sag_run-2', 'sub-001_ses-1_acq-sag_run-2_FLAIR'))
        self.assertEqual(pc.scan_info('sub-2_PDw.nii')['ses'], None)
        for name in ('sub-001_ses-1_dwi.nii.gz', 'sub-001_ses-1_T2starw.nii.gz', 'sub-001_ses-1_T1w.json'):
            self.assertIsNone(pc.scan_info(name))

    def test_find_scans_and_upload(self):
        for rel in ('sub-001/ses-1/anat/sub-001_ses-1_T1w.nii.gz', 'sub-001/ses-1/anat/sub-001_ses-1_T1w.json',
                    'sub-001/ses-1/anat/sub-001_ses-1_T1w.nii', 'sub-001/ses-1/anat/sub-001_ses-1_ce-gd_T1w.nii.gz',
                    'sub-001/ses-1/anat/sub-001_ses-1_T2starw.nii.gz', 'sub-001/ses-2/anat/sub-001_ses-2_FLAIR.nii',
                    'sub-001/ses-2/anat/sub-001_ses-2_PDw.nii.gz', 'sub-001/ses-2/dwi/sub-001_ses-2_dwi.nii.gz'):
            self.touch(rel)
        images, skipped = pc.find_scans(self.bids, 'sub-001')
        self.assertEqual([p.name for p in images],
                         ['sub-001_ses-1_T1w.nii.gz', 'sub-001_ses-2_FLAIR.nii', 'sub-001_ses-2_PDw.nii.gz'])
        self.assertEqual(sorted(p.name for p, _ in skipped), ['sub-001_ses-1_T2starw.nii.gz', 'sub-001_ses-1_ce-gd_T1w.nii.gz'])
        self.assertEqual(pc.upload_rels(self.bids, 'sub-001', ['ses-2']),
                         ['sub-001/ses-1/anat/sub-001_ses-1_T1w.nii.gz', 'sub-001/ses-1/anat/sub-001_ses-1_T1w.json'])
        self.touch('sub-002/anat/sub-002_T2w.nii.gz')
        self.assertEqual([p.name for p in pc.find_scans(self.bids, 'sub-002')[0]], ['sub-002_T2w.nii.gz'])

    def test_artifact_outliers(self):
        rows = [{'contrast': 'T1w', 'artifact_score': str(v)} for v in (1.0, 1.1, 0.9, 1.05, 0.95, 5.0)]
        rows += [{'contrast': 'FLAIR', 'artifact_score': '50'}, {'contrast': 'FLAIR', 'artifact_score': ''}]
        flagged = pc.artifact_outliers(rows)
        self.assertEqual(list(flagged), [5])  # FLAIR has too few scores for a robust z
        self.assertEqual(sorted(pc.artifact_outliers(rows, threshold=10)), [5, 6])

    def test_cohort_report(self):
        out = Path(self.tmp.name) / 'OUT'
        for sub, theta in (('sub-001', 0.2), ('sub-002', 0.4)):
            pc.write_tsv(out / pc.DERIV / sub / f'{sub}_preproc_summary.tsv',
                         [{'subject': sub, 'session': 'ses-1', 'contrast': c, 'scan': f'{sub}_ses-1_{c}.nii.gz',
                           'theta0': theta, 'theta1': i, 'artifact_score': 1 + i} for i, c in enumerate(pc.CONTRASTS)])
        report = pc.write_cohort_report(out, threshold=3.5)
        text = report.read_text()
        self.assertIn('<svg', text)
        self.assertEqual(text.count('<circle cx'), 8 + len(pc.CONTRASTS) + 1)  # points + legend
        self.assertIn('sub-001/sub-001_preproc_qc.html', text)
        self.assertIn('score 4 &gt; threshold 3.5', text)
        with (out / pc.DERIV / 'cohort_preproc_summary.tsv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream, delimiter='\t'))), 8)


class ParserTests(unittest.TestCase):
    def test_super_resolution_decision(self):
        self.assertTrue(pb.super_resolution_decision([0.45, 0.45, 5.0], '2D')[0])
        self.assertTrue(pb.super_resolution_decision([0.9, 4.0, 0.9], '')[0])  # axis from geometry, unknown type
        self.assertFalse(pb.super_resolution_decision([0.45, 0.45, 5.0], '3D')[0])
        self.assertFalse(pb.super_resolution_decision([1.0, 1.0, 1.2], '2D')[0])
        self.assertFalse(pb.super_resolution_decision([0.5, 0.5, 1.0], '2D')[0])  # thin slices
        self.assertIn('declared 3D', pb.super_resolution_decision([1, 1, 3], '3D')[1])

    def test_parse_artifact_score(self):
        self.assertEqual(pb.parse_artifact_score('/x/image.nii.gz, avg_score, 1.2345\n'), 1.2345)
        with self.assertRaises(ValueError):
            pb.parse_artifact_score('nothing')

    def test_parse_thetas(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x_sources.txt'
            empty = '-49.1, 127.5, 0.2, -0.3'
            path.write_text('img, slice, theta0, theta1, eta0, eta1\n'
                            + ''.join(f'source{i}, slice00{j}, {empty}\n' for i in (0, 1) for j in (0, 1))
                            + 'source0, slice002, 1, 2, 0.1, 0.2\nsource0, slice003, 3, 4, 0.3, 0.4\n'
                            + 'source0, slice004, 50, 60, 0.5, 0.6\nsource1, slice002, 5, 6, 0, 0\n')
            parsed = pb.parse_haca3_thetas(path, 3)
            self.assertEqual(parsed[0], {'theta': [3.0, 4.0], 'eta': [0.3, 0.4], 'slices': 3})
            self.assertEqual(parsed[1]['theta'], [5.0, 6.0])
            self.assertIsNone(parsed[2])
            # A repeated code that occurs less often than the background threshold is kept.
            self.assertEqual(pb.parse_haca3_thetas(path, 1, min_background_rows=5)[0]['slices'], 5)

    def test_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'targets.json'
            config.write_text(json.dumps({'T1w': [0.1, 0.2], 'FLAIR': {'theta': [0.3, 0.4], 'norm': 500}}))
            targets = pb.load_haca3_targets(config)
            self.assertEqual(targets['mode'], 'theta')
            self.assertEqual(targets['targets']['T1w'], {'theta': [0.1, 0.2], 'eta': [0.3, 0.5], 'norm': 1000.0})
            self.assertEqual(targets['targets']['FLAIR']['norm'], 500)
            write_image(Path(tmp) / 'dir' / 'T2w.nii.gz', (4, 4, 4))
            self.assertEqual(list(pb.load_haca3_targets(Path(tmp) / 'dir')['targets']), ['T2w'])
            config.write_text(json.dumps({'DWI': [0, 0]}))
            with self.assertRaises(SystemExit):
                pb.load_haca3_targets(config)

    def test_reference_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_image(Path(tmp) / 't.nii.gz', (197, 233, 189))
            grid = pb.reference_grid(Path(tmp) / 't.nii.gz')
            self.assertEqual(grid.shape, pb.GRID_SHAPE)
            centre_t = np.array([98, 116, 94, 1.0])
            centre_g = np.linalg.inv(grid.affine) @ (np.diag([1, 1, 1, 1.0]) @ centre_t)
            np.testing.assert_allclose(centre_g[:3], (np.array(pb.GRID_SHAPE) - 1) / 2)


def fake_n4(self, rec, src, d):
    out = d / f'{rec["prefix"]}_desc-n4_{rec["contrast"]}.nii.gz'
    field = d / f'{rec["prefix"]}_desc-biasfield_{rec["contrast"]}.nii.gz'
    rec['files'].update(n4=out, biasfield=field)
    image = pb.load_3d(src)
    pb.save_nifti(image.get_fdata(), image.affine, out)
    pb.save_nifti(np.ones(image.shape), image.affine, field)
    return out


def fake_register(self, records, inputs, d, grid_path):
    grid = nib.load(str(grid_path))
    for rec in records:
        out = d / f'{rec["prefix"]}_space-{pc.SPACE}_desc-registered_{rec["contrast"]}.nii.gz'
        data = np.zeros(pb.GRID_SHAPE, np.float32)
        data[40:150, 40:180, 40:150] = 100 + pc.CONTRASTS.index(rec['contrast'])
        pb.save_nifti(data, grid.affine, out)
        rec.update(reference=records[0]['key'], transforms=[])
        rec['files']['registered'] = out


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='inim preproc ')
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.bids, self.out = base / 'BIDS', base / 'OUT'
        anat = self.bids / 'sub-001' / 'ses-1' / 'anat'
        write_image(anat / 'sub-001_ses-1_T1w.nii.gz', (20, 20, 20))
        (anat / 'sub-001_ses-1_T1w.json').write_text(json.dumps({'MRAcquisitionType': '3D', 'Manufacturer': 'X'}))
        write_image(anat / 'sub-001_ses-1_FLAIR.nii.gz', (20, 20, 6), zooms=(1, 1, 4))
        (anat / 'sub-001_ses-1_FLAIR.json').write_text(json.dumps({'MRAcquisitionType': '2D'}))
        write_image(anat / 'sub-001_ses-1_dwi.nii.gz', (4, 4, 4))
        (self.bids / 'sub-001' / 'sub-001_sessions.tsv').write_text('session_id\tacq_time\nses-1\t2020-01-01\n')
        (self.bids / 'participants.tsv').write_text('participant_id\nsub-001\n')
        self.template = base / 'atlas' / 'template_T1w.nii.gz'
        write_image(self.template, (197, 233, 189))
        self.targets = base / 'targets.json'
        self.targets.write_text(json.dumps({c: [0.5, 0.5] for c in pc.CONTRASTS}))
        fake = base / 'singularity'
        fake.write_text(FAKE_CONTAINER.replace('{python}', sys.executable))
        fake.chmod(0o755)
        (base / 'inim-preproc-1.0.0.sif').touch()
        self.log = base / 'commands.jsonl'
        env = {'CONTAINER_RUNTIME': 'singularity', 'CONTAINER_DIR': str(base), 'FAKE_LOG': str(self.log),
               'PATH': f'{base}{os.pathsep}{os.environ["PATH"]}', 'CUDA_VISIBLE_DEVICES': '0'}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop('PREPROC_SIF', None)
        for name, fake_fn in (('n4', fake_n4), ('register', fake_register)):
            patcher = mock.patch.object(pb.Preprocessor, name, fake_fn)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_pipeline(self, *extra):
        return pb.main(['--bids-dir', str(self.bids), '--out-dir', str(self.out), '--template', str(self.template),
                        *extra])

    def commands(self):
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [c[next(i for i, a in enumerate(c) if a.endswith('.sif')) + 1:] for c in calls], calls

    def test_full_run(self):
        self.assertEqual(self.run_pipeline('--haca3-targets', str(self.targets), '--artifact-threshold', '0.4'), 0)
        commands, calls = self.commands()
        tools = [c[0] for c in commands]
        self.assertEqual(tools.count('run-eclare'), 1)  # only the 2D FLAIR
        self.assertEqual((tools.count('hd-bet'), tools.count('haca3-test'), tools.count('bash')), (1, 1, 2))
        self.assertTrue(all('--nv' in c for c in calls))
        haca = commands[tools.index('haca3-test')]
        self.assertEqual(haca.count('--in-path'), 2)
        # HACA3+ gets the registered head images, not skull-stripped ones (version 1.1.0).
        self.assertTrue(all('_desc-registered_' in a for i, a in enumerate(haca[1:], 1) if haca[i - 1] == '--in-path'))
        self.assertFalse(list((self.out / pc.DERIV).rglob('*_desc-brain_*.nii.gz')))
        self.assertTrue(list((self.out / pc.DERIV).rglob('*brain_mask.nii.gz')))
        self.assertTrue(all(p.name.startswith('haca3-head-') for p in (self.out / pc.DERIV).rglob('haca3-*') if p.is_dir()))
        self.assertEqual(haca.count('--target-theta'), 2)
        self.assertIn('/opt/haca3-plus/harmonization.pt', haca)
        # New BIDS dataset: harmonized images under the original names, no other modalities.
        anat = self.out / 'sub-001' / 'ses-1' / 'anat'
        self.assertEqual(sorted(p.name for p in anat.iterdir()),
                         ['sub-001_ses-1_FLAIR.json', 'sub-001_ses-1_FLAIR.nii.gz',
                          'sub-001_ses-1_T1w.json', 'sub-001_ses-1_T1w.nii.gz'])
        final = nib.load(str(anat / 'sub-001_ses-1_T1w.nii.gz'))
        self.assertEqual(final.shape, pb.GRID_SHAPE)
        self.assertEqual(int(final.header['sform_code']), 4)
        self.assertEqual(float(final.get_fdata().max()), 200.0)  # fake HACA3+ doubles the registered image
        sidecar = json.loads((anat / 'sub-001_ses-1_FLAIR.json').read_text())
        self.assertFalse(sidecar['SkullStripped'])
        self.assertTrue(sidecar['InimPreprocessing']['SuperResolution'])
        self.assertEqual(sidecar['MRAcquisitionType'], '2D')
        self.assertTrue((self.out / 'dataset_description.json').exists())
        self.assertTrue((self.out / 'participants.tsv').exists())
        self.assertTrue((self.out / 'sub-001' / 'sub-001_sessions.tsv').exists())
        self.assertFalse((self.out / pc.WORK / 'sub-001').exists())
        record = json.loads((self.out / pc.DERIV / 'sub-001/ses-1/anat/sub-001_ses-1_preproc.json').read_text())
        thetas = {s['contrast']: s['theta'] for s in record['scans']}
        # Sources in file order (FLAIR, T1w); empty slices left out, median over the others.
        self.assertEqual((thetas['FLAIR'], thetas['T1w']), ([0.145, 0.5], [0.245, 0.4]))
        self.assertEqual({tuple(s['eta']) for s in record['scans']}, {(0.3, 0.5)})
        self.assertFalse(list((self.out / pc.DERIV).rglob('*_harmonized_axial.nii.gz')))
        # Reports
        report = (self.out / pc.QC / 'sub-001' / 'sub-001_preproc_qc.html').read_text()
        self.assertIn('Check 2 image(s)', report)  # both scores 0.5 > 0.4
        self.assertEqual({s['brain_volume_ml'] for s in record['scans']}, {1694.0})  # 110x140x110 mm³
        self.assertIn('data:image/png;base64', report)
        with (self.out / pc.DERIV / 'sub-001' / 'sub-001_preproc_summary.tsv').open() as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        self.assertEqual(sorted(r['contrast'] for r in rows), ['FLAIR', 'T1w'])
        self.assertEqual({r['artifact_flag'] for r in rows}, {'1'})
        self.assertTrue(list((self.out / pc.LOGS).glob('preproc_*_sub-001.log')))
        # Rerun: complete sessions are skipped without container calls.
        before = len(self.log.read_text().splitlines())
        self.assertEqual(self.run_pipeline('--haca3-targets', str(self.targets), '--artifact-threshold', '0.4'), 0)
        self.assertEqual(len(self.log.read_text().splitlines()), before)
        # New targets: only HACA3+ runs again.
        self.targets.write_text(json.dumps({c: [0.6, 0.4] for c in pc.CONTRASTS}))
        self.assertEqual(self.run_pipeline('--haca3-targets', str(self.targets)), 0)
        self.assertEqual([c[0] for c in self.commands()[0][before:]], ['haca3-test'])

    def test_refresh_theta_from_kept_tables(self):
        self.assertEqual(self.run_pipeline('--haca3-targets', str(self.targets)), 0)
        anat = self.out / pc.DERIV / 'sub-001' / 'ses-1' / 'anat'
        marker = anat / 'sub-001_ses-1_preproc.json'
        record = json.loads(marker.read_text())
        # Results of version 1.0.0: theta included the empty slices.
        for scan in record['scans']:
            scan['theta'] = [-49.112076, 127.509087]
            scan.pop('eta', None)
        marker.write_text(json.dumps(record))
        theta_json = next(anat.glob('haca3-*/theta.json'))
        theta_json.write_text(json.dumps({s['key']: {'theta': [-49.112076, 127.509087]} for s in record['scans']}))
        sidecar = self.out / 'sub-001' / 'ses-1' / 'anat' / 'sub-001_ses-1_T1w.json'
        before = len(self.log.read_text().splitlines())
        import preproc_qc as pqc
        pqc.main(['--out-dir', str(self.out), '--refresh-theta'])
        self.assertEqual(len(self.log.read_text().splitlines()), before)  # no container calls
        record = json.loads(marker.read_text())
        self.assertEqual({s['contrast']: s['theta'] for s in record['scans']},
                         {'FLAIR': [0.145, 0.5], 'T1w': [0.245, 0.4]})
        self.assertEqual(json.loads(theta_json.read_text())['sub-001_ses-1_T1w']['eta'], [0.3, 0.5])
        meta = json.loads(sidecar.read_text())['InimPreprocessing']
        self.assertEqual((meta['Theta'], meta['ThetaMethod']), ([0.245, 0.4], pb.THETA_METHOD))
        with (self.out / pc.DERIV / 'sub-001' / 'sub-001_preproc_summary.tsv').open() as stream:
            rows = {r['contrast']: r for r in csv.DictReader(stream, delimiter='\t')}
        self.assertEqual(rows['T1w']['theta0'], '0.245')
        self.assertTrue((self.out / pc.QC / 'index.html').exists())
        # The refreshed record still counts as complete: a rerun calls no container.
        self.assertEqual(self.run_pipeline('--haca3-targets', str(self.targets)), 0)
        self.assertEqual(len(self.log.read_text().splitlines()), before)

    def test_theta_targets_from_image_target_codes(self):
        targets = Path(self.tmp.name) / 'image_targets'
        for contrast in ('T1w', 'FLAIR'):
            write_image(targets / f'{contrast}.nii.gz', (20, 20, 20))
        self.assertEqual(self.run_pipeline('--haca3-targets', str(targets)), 0)
        sys.path.insert(0, str(Path(pb.__file__).resolve().parents[1] / 'scripts'))
        import make_haca3_theta_targets as mt
        output = Path(self.tmp.name) / 'theta_targets.json'
        mt.main(['--out-dir', str(self.out), '--target-dir', str(targets), '--output', str(output),
                 '--contrasts', 'T1w,FLAIR'])
        written = json.loads(output.read_text())
        # HACA3+'s target rows (FLAIR target0, T1w target1), not the source codes of the reports.
        self.assertEqual((written['FLAIR']['theta'], written['T1w']['theta']), ([0.9, 0.1], [0.8, 0.1]))
        self.assertEqual(written['T1w']['eta'], [0.3, 0.5])
        self.assertEqual(written['T1w']['norm'], 100.0)  # p95 of the target image (cube fills 12.5 %)
        self.assertTrue(written['_provenance']['method'].startswith('haca3-test target'))
        with self.assertNoLogs('preproc', level='WARNING'):
            loaded = pb.load_haca3_targets(output)
        self.assertEqual((loaded['mode'], sorted(loaded['targets'])), ('theta', ['FLAIR', 'T1w']))
        with self.assertRaises(SystemExit):  # existing output
            mt.main(['--out-dir', str(self.out), '--target-dir', str(targets), '--output', str(output)])
        other = Path(self.tmp.name) / 'other_targets'
        for contrast in ('T1w', 'FLAIR'):
            write_image(other / f'{contrast}.nii.gz', (20, 20, 20), value=50.0)
        with self.assertRaises(SystemExit):  # different images: no session was harmonized with them
            mt.main(['--out-dir', str(self.out), '--target-dir', str(other), '--output', str(output),
                     '--contrasts', 'T1w,FLAIR', '--force'])

    def test_theta_json_without_provenance_warns(self):
        with self.assertLogs('preproc', level='WARNING'):
            pb.load_haca3_targets(self.targets)

    def test_image_targets_give_every_image_its_target_theta(self):
        targets = Path(self.tmp.name) / 'image_targets'
        for contrast in ('T1w', 'FLAIR'):
            write_image(targets / f'{contrast}.nii.gz', (20, 20, 20))
        self.assertEqual(self.run_pipeline('--haca3-targets', str(targets)), 0)
        anat = self.out / pc.DERIV / 'sub-001' / 'ses-1' / 'anat'
        marker = anat / 'sub-001_ses-1_preproc.json'
        record = json.loads(marker.read_text())
        # Sources and targets in the same order (FLAIR, T1w): rows target0, target1 of one file.
        expected = {'FLAIR': [0.9, 0.1], 'T1w': [0.8, 0.1]}
        self.assertEqual({s['contrast']: s['target_theta'] for s in record['scans']}, expected)
        self.assertEqual(len(list(anat.glob('haca3-head-*/*_targets.txt'))), 1)
        # Results written before the fix had a target only for the first image: --refresh-theta repairs them.
        for scan in record['scans'][1:]:
            scan['target_theta'] = None
        marker.write_text(json.dumps(record))
        import preproc_qc as pqc
        pqc.main(['--out-dir', str(self.out), '--refresh-theta'])
        record = json.loads(marker.read_text())
        self.assertEqual({s['contrast']: s['target_theta'] for s in record['scans']}, expected)
        with (self.out / pc.DERIV / 'sub-001' / 'sub-001_preproc_summary.tsv').open() as stream:
            rows = {r['contrast']: r for r in csv.DictReader(stream, delimiter='\t')}
        self.assertEqual((rows['T1w']['target_theta0'], rows['FLAIR']['target_theta0']), ('0.8', '0.9'))

    def test_skip_harmonization_and_missing_target(self):
        self.assertEqual(self.run_pipeline('--skip-harmonization'), 0)
        self.assertNotIn('haca3-test', [c[0] for c in self.commands()[0]])
        final = nib.load(str(self.out / 'sub-001/ses-1/anat/sub-001_ses-1_T1w.nii.gz'))
        self.assertEqual(float(final.get_fdata().max()), 100.0)
        self.targets.write_text(json.dumps({'T1w': [0.5, 0.5]}))
        self.assertEqual(self.run_pipeline('--haca3-targets', str(self.targets)), 1)  # no FLAIR target

    def test_arguments(self):
        with self.assertRaises(SystemExit), open(os.devnull, 'w') as sink, mock.patch('sys.stderr', sink):
            self.run_pipeline()  # neither targets nor --skip-harmonization
        with self.assertRaises(SystemExit), open(os.devnull, 'w') as sink, mock.patch('sys.stderr', sink):
            pb.parse_args(['--bids-dir', str(self.bids), '--out-dir', str(self.bids / 'derivatives' / 'x'),
                           '--template', str(self.template), '--skip-harmonization'])


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        fake_ssh = self.base / 'ssh'
        fake_ssh.write_text('#!/bin/bash\nexport COPYFILE_DISABLE=1\nexec bash -c "${@: -1}"\n')
        fake_ssh.chmod(0o755)
        self.bindir = self.base / 'bin'
        self.bindir.mkdir()
        (self.bindir / 'python3').symlink_to(sys.executable)
        patcher = mock.patch.dict(os.environ, {'PATH': f'{self.bindir}{os.pathsep}{os.environ["PATH"]}'})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.bids, self.out, self.remote = self.base / 'BIDS', self.base / 'OUT', self.base / 'remote'
        anat = self.bids / 'sub-001' / 'ses-1' / 'anat'
        anat.mkdir(parents=True)
        for name in ('sub-001_ses-1_T1w.nii.gz', 'sub-001_ses-1_FLAIR.nii.gz', 'sub-001_ses-1_dwi.nii.gz'):
            (anat / name).write_bytes(__import__('gzip').compress(name.encode()))
        (anat / 'sub-001_ses-1_T1w.json').write_text('{}')
        (self.bids / 'sub-001' / 'sub-001_sessions.tsv').write_text('session_id\nses-1\n')
        (self.bids / 'sub-002').mkdir()
        self.args = pd.parse_args(['--local-bids', str(self.bids), '--local-out', str(self.out),
                                   '--remote-bids', str(self.remote), '--all', '--time', '01:00:00',
                                   '--remote-repo', str(ROOT), '--ssh', str(fake_ssh), '--once', '--',
                                   '--sr-min-ratio', '2'])
        self.driver = pd.PreprocDriver(self.args)
        self.driver.state_dir.mkdir(parents=True)

    def test_full_cycle_with_fake_slurm(self):
        result = f'"$PREPROC_OUT"/{pc.DERIV}/sub-001'
        (self.bindir / 'sbatch').write_text(
            '#!/bin/bash\necho "$@" > "%s"\necho "$BIDS_DIR" >> "%s"\n'
            'mkdir -p %s/ses-1/anat "$PREPROC_OUT"/sub-001/ses-1/anat "$PREPROC_OUT"/%s/sub-001 "$PREPROC_OUT"/%s/work/sub-001\n'
            'echo x > "$PREPROC_OUT"/sub-001/ses-1/anat/sub-001_ses-1_T1w.nii.gz\n'
            'printf "subject\\tcontrast\\tscan\\ttheta0\\ttheta1\\tartifact_score\\nsub-001\\tT1w\\ta\\t0.1\\t0.2\\t1\\n" '
            '> %s/sub-001_preproc_summary.tsv\n'
            'echo html > "$PREPROC_OUT"/%s/sub-001/sub-001_preproc_qc.html\necho {} > "$PREPROC_OUT"/dataset_description.json\n'
            'echo 4242\n' % (self.base / 'sbatch_args', self.base / 'sbatch_args', result, pc.QC, pc.DERIV, result, pc.QC))
        (self.bindir / 'sacct').write_text('#!/bin/bash\necho "4242|COMPLETED"\n')
        for name in ('sbatch', 'sacct'):
            (self.bindir / name).chmod(0o755)
        self.driver.hpc.helper(op='prepare_staging', root=str(self.remote))
        self.driver.load(pd.select_subjects(self.args))
        self.assertTrue(self.driver.poll())
        state = self.driver.state['subjects']
        self.assertEqual((state['sub-001']['status'], state['sub-001']['job']), ('submitted', '4242'))
        self.assertEqual(state['sub-002']['status'], 'skipped')
        sbatch = (self.base / 'sbatch_args').read_text()
        self.assertIn('hpc/preproc.sbatch sub-001 --sr-min-ratio 2', sbatch)
        self.assertIn(f'{self.remote}/rawdata', sbatch)
        uploaded = sorted(p.name for p in (self.remote / 'rawdata').rglob('*') if p.is_file())
        self.assertEqual(uploaded, ['sub-001_ses-1_FLAIR.nii.gz', 'sub-001_ses-1_T1w.json', 'sub-001_ses-1_T1w.nii.gz'])
        self.driver.poll()
        self.assertEqual(state['sub-001']['status'], 'done')
        self.assertTrue((self.out / 'sub-001/ses-1/anat/sub-001_ses-1_T1w.nii.gz').exists())
        self.assertTrue((self.out / 'sub-001/sub-001_sessions.tsv').exists())
        self.assertTrue((self.out / pc.QC / 'index.html').exists())
        self.assertFalse((self.remote / 'rawdata' / 'sub-001').exists())
        self.assertFalse((self.remote / 'preproc' / 'sub-001').exists())
        self.assertFalse((self.remote / 'preproc' / pc.WORK / 'sub-001').exists())
        # Reset moves the fetched results to a backup.
        self.driver.reset(['sub-001'])
        self.assertFalse((self.out / 'sub-001').exists())
        self.assertTrue(list((self.driver.state_dir / 'reset_backup').rglob('sub-001_preproc_qc.html')))
        self.assertEqual(self.driver.state['subjects']['sub-001']['status'], 'pending')

    def test_fetch_without_report_fails_and_keeps_data(self):
        (self.remote / 'preproc' / 'sub-001').mkdir(parents=True)
        (self.remote / cd.STAGING_MARKER).touch()
        with self.assertRaises(cd.RemoteError):
            self.driver.fetch('sub-001', {'status': 'submitted', 'job': '1'})
        self.assertTrue((self.remote / 'preproc' / 'sub-001').exists())

    def test_excluded_sessions_are_not_uploaded(self):
        self.driver.load(['sub-001'])
        self.driver.set_excluded_sessions('sub-001_ses-1', None)
        entry = {'status': 'pending'}
        self.driver.start('sub-001', entry)
        self.assertEqual(entry['status'], 'skipped')

    def test_arguments(self):
        base = ['--local-bids', str(self.bids), '--remote-bids', '/s', '--all']
        for bad in (['--local-out', str(self.bids / 'derivatives')], ['--local-out', str(self.out), '--', '--out-dir', 'x'],
                    ['--local-out', str(self.out), '--', '--poll', '3']):
            with self.assertRaises(SystemExit), open(os.devnull, 'w') as sink, mock.patch('sys.stderr', sink):
                pd.parse_args(base + bad)


if __name__ == '__main__':
    unittest.main()
