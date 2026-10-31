"""Tract-overlap driver: input selection, verified fetch and cleanup, arguments, with ssh faked locally."""
import argparse
import gzip
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'hpc'))
import cohort_driver as cd
import tract_driver as td


def write_gz(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode()))


class TractDriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        fake_ssh = self.base / 'ssh'
        fake_ssh.write_text('#!/bin/bash\nexport COPYFILE_DISABLE=1\nexec bash -c "${@: -1}"\n')
        fake_ssh.chmod(0o755)
        bindir = self.base / 'bin'
        bindir.mkdir()
        (bindir / 'python3').symlink_to(sys.executable)
        path = os.environ['PATH']
        os.environ['PATH'] = f'{bindir}{os.pathsep}{path}'
        self.addCleanup(os.environ.__setitem__, 'PATH', path)
        self.out = self.base / 'out'
        self.remote = self.base / 'remote'
        self.lst = self.out / td.LST / 'sub-001'
        for ses in ('ses-1', 'ses-2'):
            write_gz(self.lst / ses / 'anat' / f'sub-001_{ses}_space-FLAIR_label-lesion_mask.nii.gz', 'les' + ses)
            write_gz(self.lst / ses / 'temp' / f'sub-001_{ses}_space-t1w_desc-stripped_T1w.nii.gz', 't1' + ses)
            write_gz(self.lst / ses / 'temp' / f'sub-001_{ses}_space-flair_desc-stripped_FLAIR.nii.gz', 'fl' + ses)
        self.args = argparse.Namespace(host='host', ssh=str(fake_ssh), remote_repo=str(ROOT), local_out=self.out,
                                       remote_bids=str(self.remote), time='01:00:00', tract_args=[],
                                       max_failed=3, max_on_hpc=10, poll=1, once=True)
        self.driver = td.TractDriver(self.args)
        self.driver.state_dir.mkdir(parents=True)

    def test_upload_selects_complete_sessions(self):
        rels, incomplete = td.upload_files(self.out, 'sub-001')
        self.assertEqual(len(rels), 6)
        self.assertEqual(incomplete, [])
        (self.lst / 'ses-2' / 'temp' / 'sub-001_ses-2_space-t1w_desc-stripped_T1w.nii.gz').unlink()
        rels, incomplete = td.upload_files(self.out, 'sub-001')
        self.assertEqual((len(rels), incomplete), (3, ['ses-2']))
        self.assertTrue(all('ses-1' in r for r in rels))

    def test_flair_name_variants_and_exclusion(self):
        old = self.lst / 'ses-1' / 'temp' / 'sub-001_ses-1_space-flair_desc-stripped_FLAIR.nii.gz'
        old.rename(old.with_name('sub-001_ses-1_space-FLAIR_desc-stripped_FLAIR.nii.gz'))
        self.assertEqual(len(td.upload_files(self.out, 'sub-001')[0]), 6)
        self.assertEqual(len(td.upload_files(self.out, 'sub-001', ['ses-2'])[0]), 3)

    def test_start_skips_subject_without_inputs(self):
        entry = {'status': 'pending'}
        self.driver.start('sub-009', entry)
        self.assertEqual(entry['status'], 'skipped')
        self.assertFalse(entry['remote_data'])

    def make_result(self, with_qc=True):
        results = self.remote / td.RESULT / 'sub-001' / 'ses-1'
        results.mkdir(parents=True)
        (results / 'sub-001_ses-1_tract_lesion_overlap.csv').write_text('tract\nCC\n')
        if with_qc:
            (results / 'sub-001_ses-1_qc.png').write_text('png')
        write_gz(self.remote / td.LST / 'sub-001' / 'ses-1' / 'anat' / 'mask.nii.gz', 'x')
        (self.remote / cd.STAGING_MARKER).touch()
        (self.remote / td.LST / 'sub-002').mkdir(parents=True)

    def test_fetch_verifies_then_removes_only_the_subject(self):
        self.make_result()
        entry = {'status': 'submitted', 'job': '123'}
        self.driver.fetch('sub-001', entry)
        self.assertEqual(entry['status'], 'done')
        self.assertEqual((self.out / td.RESULT / 'sub-001/ses-1/sub-001_ses-1_qc.png').read_text(), 'png')
        self.assertFalse((self.remote / td.RESULT / 'sub-001').exists())
        self.assertFalse((self.remote / td.LST / 'sub-001').exists())
        self.assertTrue((self.remote / td.LST / 'sub-002').exists())

    def test_fetch_without_qc_figure_fails_and_keeps_data(self):
        self.make_result(with_qc=False)
        with self.assertRaises(cd.RemoteError):
            self.driver.fetch('sub-001', {'status': 'submitted', 'job': '123'})
        self.assertTrue((self.remote / td.RESULT / 'sub-001').exists())
        self.assertFalse((self.out / td.RESULT).exists())

    def test_full_cycle_with_fake_slurm(self):
        bindir = self.base / 'bin'
        # sbatch writes the result the real job would write and prints the job id; sacct reports COMPLETED.
        (bindir / 'sbatch').write_text(
            '#!/bin/bash\necho "$@" > "%s"\nd="$BIDS_DIR/%s/sub-001/ses-1"\nmkdir -p "$d"\n'
            'echo csv > "$d/sub-001_ses-1_tract_lesion_overlap.csv"\necho png > "$d/sub-001_ses-1_qc.png"\necho 4242\n'
            % (self.base / 'sbatch_args', td.RESULT))
        (bindir / 'sacct').write_text('#!/bin/bash\necho "4242|COMPLETED"\n')
        for name in ('sbatch', 'sacct'):
            (bindir / name).chmod(0o755)
        self.args.tract_args = ['--fast']
        self.driver.hpc.helper(op='prepare_staging', root=str(self.remote))
        self.driver.load(['sub-001'])
        self.assertTrue(self.driver.poll())
        entry = self.driver.state['subjects']['sub-001']
        self.assertEqual((entry['status'], entry['job']), ('submitted', '4242'))
        self.assertIn('--time 01:00:00', (self.base / 'sbatch_args').read_text())
        self.assertIn('hpc/tract_overlap.sbatch sub-001 --fast', (self.base / 'sbatch_args').read_text())
        self.assertTrue((self.remote / td.LST / 'sub-001/ses-1/anat/sub-001_ses-1_space-FLAIR_label-lesion_mask.nii.gz').exists())
        self.driver.poll()
        self.assertEqual(self.driver.state['subjects']['sub-001']['status'], 'done')
        self.assertTrue((self.out / td.RESULT / 'sub-001/ses-1/sub-001_ses-1_qc.png').exists())
        self.assertFalse((self.remote / td.LST / 'sub-001').exists())

    def test_arguments(self):
        base = ['--local-out', str(self.out), '--remote-bids', '/staging', '--all']
        args = td.parse_args(base + ['--', '--fast'])
        self.assertEqual(args.tract_args, ['--fast'])
        for bad in (['--', '--sub', '1'], ['--', '--poll', '5'], ['--', '--template', 'x']):
            with self.assertRaises(SystemExit), open(os.devnull, 'w') as sink:
                old, sys.stderr = sys.stderr, sink
                try:
                    td.parse_args(base + bad)
                finally:
                    sys.stderr = old
        with self.assertRaises(SystemExit), open(os.devnull, 'w') as sink:
            old, sys.stderr = sys.stderr, sink
            try:
                td.parse_args(['--local-out', str(self.out), '--remote-bids', 'relative', '--all'])
            finally:
                sys.stderr = old

    def test_select_subjects_by_number(self):
        args = td.parse_args(['--local-out', str(self.out), '--remote-bids', '/s', '--subjects', '1,sub-001'])
        self.assertEqual(td.select_subjects(args), ['sub-001'])
        args = td.parse_args(['--local-out', str(self.out), '--remote-bids', '/s', '--all'])
        self.assertEqual(td.select_subjects(args), ['sub-001'])
        args = td.parse_args(['--local-out', str(self.out), '--remote-bids', '/s', '--subjects', '7'])
        with self.assertRaises(SystemExit):
            td.select_subjects(args)


if __name__ == '__main__':
    unittest.main()
