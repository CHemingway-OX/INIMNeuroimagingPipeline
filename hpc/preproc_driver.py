#!/usr/bin/env python3
"""Preprocess a BIDS cohort that lives on the workstation on the HPC into a new BIDS dataset.

Companion of cohort_driver.py and tract_driver.py (same directory, same ssh/transfer rules; copy
hpc/ to the workstation). Per subject it uploads only the T1w, T2w, FLAIR and PDw images with
their JSON sidecars into <remote-bids>/rawdata, submits hpc/preproc.sbatch (output BIDS dataset
<remote-bids>/preproc), fetches the subject's results into --local-out once the job completed,
verifies every file by SHA-256 and removes the subject from the HPC. Template, HACA3+ targets and
the container are configured on the HPC (hpc/config.local.sh). After every fetched subject the
cohort report --local-out/derivatives/inim_preproc/qc/index.html is rebuilt. Restart at any time:
the state is kept in <local-out>/.preproc_driver/state.json.

  python3 hpc/preproc_driver.py --local-bids /mnt/e/COHORT/BIDS --local-out /mnt/e/COHORT/BIDS_preproc \\
      --remote-bids /data2/core-nrad-liebig/chemingw/INIM_NIPipeline/staging/COHORT_preproc --all
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import shutil
import sys

import cohort_driver as cd
from cohort_driver import FINISHED, RemoteError, manifest, receive, send
import preproc_common as pc
import tract_driver as td

RAW = 'rawdata'
OUT = 'preproc'


class PreprocDriver(td.TractDriver):
    """The scheduling loop, state and status of TractDriver with preprocessing inputs and outputs."""

    def __init__(self, args):
        super().__init__(args)
        self.local_bids = args.local_bids.resolve()
        self.state_dir = self.local_out / '.preproc_driver'
        self.state_file = self.state_dir / 'state.json'
        self.log_file = self.state_dir / 'driver.log'

    def excluded(self, sub):
        return self.state.get('excluded_sessions', {}).get(sub, [])

    def start(self, sub, entry):
        rels = pc.upload_rels(self.local_bids, sub, self.excluded(sub))
        if not any(r.endswith(('.nii', '.nii.gz')) for r in rels):
            entry.update(status='skipped', remote_data=False, reason='no T1w, T2w, FLAIR or PDw image')
            self.log(f'{sub}: SKIPPED before upload: {entry["reason"]}')
            return
        for rel in rels:
            error = cd.broken_gzip(self.local_bids / rel) if rel.endswith('.gz') else None
            if error:
                entry.update(status='skipped', remote_data=False, reason=f'corrupt file {rel}: {error}')
                self.log(f'{sub}: SKIPPED before upload: {entry["reason"]}')
                return
        raw = f'{self.remote_bids}/{RAW}'
        self.log(f'{sub}: uploading {len(rels)} files')
        entry['remote_data'] = True
        send(self.hpc, self.local_bids, rels, raw)
        if manifest(self.local_bids, rels) != self.hpc.helper(op='manifest', root=raw, rels=rels):
            raise RemoteError(f'{sub}: upload verification failed')
        out = self.hpc.in_repo(
            f'BIDS_DIR={shlex.quote(raw)} PREPROC_OUT={shlex.quote(self.remote_bids + "/" + OUT)} '
            f'sbatch --parsable --time {shlex.quote(self.args.time)} hpc/preproc.sbatch {shlex.quote(sub)} '
            + ' '.join(map(shlex.quote, self.args.preproc_args)))
        job = out.strip().split(';')[0]
        if not job.isdigit():
            raise RemoteError(f'{sub}: could not read the job id from sbatch: {out!r}')
        entry.update(status='submitted', job=job, submitted=datetime.now().isoformat(timespec='seconds'))
        self.log(f'{sub}: submitted job {job}')

    def remote_paths(self, sub):
        return [f'{RAW}/{sub}'] + [f'{OUT}/{rel}' for rel in pc.subject_files(sub)] + [f'{OUT}/{pc.WORK}/{sub}']

    def fetch(self, sub, entry):
        root = f'{self.remote_bids}/{OUT}'
        remote = self.hpc.helper(op='manifest', root=root, rels=pc.subject_files(sub) + ['dataset_description.json'])
        if f'{pc.QC}/{sub}/{sub}_preproc_qc.html' not in remote:
            raise RemoteError(f'{sub}: job {entry["job"]} completed but wrote no QC report')
        self.log(f'{sub}: fetching {len(remote)} files ({sum(v.get("size", 0) for v in remote.values()) / 1e6:.0f} MB)')
        receive(self.hpc, root, sorted(remote), self.local_out)
        local = manifest(self.local_out, sorted(remote))
        if local != remote:
            differing = sorted(k for k in remote if local.get(k) != remote[k])[:5]
            raise RemoteError(f'{sub}: download verification failed, e.g. {differing}')
        repo_root = self.hpc.in_repo('pwd').strip()
        logs = self.hpc.helper(op='manifest', root=repo_root, rels=[f'logs/inim-preproc-{entry["job"]}_*.out'])
        if logs:
            receive(self.hpc, repo_root, sorted(logs), self.state_dir / 'slurm')
        # Only now, with every file verified locally, remove the subject from the HPC.
        self.hpc.helper(op='remove', root=self.remote_bids, subject=sub, rels=self.remote_paths(sub))
        self.copy_tables(sub)
        entry.update(status='done', remote_data=False, fetched=datetime.now().isoformat(timespec='seconds'))
        self.log(f'{sub}: done, verified locally and removed from the HPC')
        self.cohort_report()

    def copy_tables(self, sub):
        """BIDS tables that need no processing come straight from the workstation copy."""
        sessions = self.local_bids / sub / f'{sub}_sessions.tsv'
        if sessions.is_file():
            (self.local_out / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(sessions, self.local_out / sub / sessions.name)
        for name in ('participants.tsv', 'participants.json', 'README', 'CHANGES'):
            if (self.local_bids / name).is_file():
                shutil.copy2(self.local_bids / name, self.local_out / name)

    def cohort_report(self):
        try:
            path = pc.write_cohort_report(self.local_out, self.args.artifact_mad, self.args.artifact_threshold)
            self.log(f'cohort report updated: {path}')
        except Exception as error:  # the report must never stop the processing
            self.log(f'cohort report FAILED: {error}')

    def reset(self, subjects):
        """Queue subjects again; fetched results are moved to a backup, not deleted."""
        backup = self.state_dir / 'reset_backup' / datetime.now().strftime('%Y%m%d_%H%M%S')
        active = [s for s in subjects if self.state['subjects'][s]['status'] == 'submitted']
        if active:
            states = cd.job_states(self.hpc, {self.state['subjects'][s]['job'] for s in active})
            running = [s for s in active if states.get(self.state['subjects'][s]['job']) not in FINISHED]
            if running:
                raise SystemExit(f'--reset: jobs still queued or running for {", ".join(running)}; scancel them first')
        for sub in subjects:
            self.hpc.helper(op='remove', root=self.remote_bids, subject=sub, rels=self.remote_paths(sub))
            for rel in pc.subject_files(sub):
                for source in cd.expand(self.local_out, rel):
                    target = backup / source.relative_to(self.local_out)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(source), str(target))
            self.state['subjects'][sub] = {'status': 'pending', 'reset': datetime.now().isoformat(timespec='seconds')}
            self.save()
            self.log(f'{sub}: reset')
        self.cohort_report()

    def set_excluded_sessions(self, exclude, include):
        known = list(self.state['subjects'])
        current = {s: set(v) for s, v in self.state.get('excluded_sessions', {}).items()}
        for sub, sessions in cd.parse_session_list(exclude or '', known).items():
            current.setdefault(sub, set()).update(sessions)
        for sub, sessions in cd.parse_session_list(include or '', known).items():
            current.get(sub, set()).difference_update(sessions)
        self.state['excluded_sessions'] = {s: sorted(v) for s, v in sorted(current.items()) if v}
        self.save()

    def status(self):
        super().status()
        for sub, sessions in self.state.get('excluded_sessions', {}).items():
            print(f'{sub:>14} excluded sessions: {", ".join(sessions)}')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--local-bids', type=Path, required=True, help='Input BIDS dataset on the workstation.')
    p.add_argument('--local-out', type=Path, required=True,
                   help='Output BIDS dataset on the workstation (new directory, not inside --local-bids).')
    p.add_argument('--remote-bids', required=True,
                   help='Dedicated staging directory on the HPC; subjects are deleted there after fetching.')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--subjects', help='Comma-separated IDs, e.g. 394,sub-395.')
    group.add_argument('--subjects-file', type=Path, help='One ID per line; # comments allowed.')
    group.add_argument('--all', action='store_true', help='Every sub-* in --local-bids.')
    p.add_argument('--host', default='core-mgm')
    p.add_argument('--remote-repo', default='~/code/INIMNeuroimagingPipeline')
    p.add_argument('--ssh', default='ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60')
    p.add_argument('--max-on-hpc', type=int, default=4,
                   help='Subjects with data on the HPC; each submitted subject waits for or uses one GPU. Default: 4')
    p.add_argument('--max-failed', type=int, default=3, help='Stop admitting subjects after this many failures.')
    p.add_argument('--time', default='08:00:00', help='Slurm time limit per subject. Default: 08:00:00')
    p.add_argument('--poll', type=int, default=120, help='Seconds between checks. Default: 120')
    p.add_argument('--artifact-mad', type=float, default=3.0,
                   help='Cohort report: flag artifact scores above median + k * MAD per contrast. Default: 3')
    p.add_argument('--artifact-threshold', type=float,
                   help='Cohort report: also flag scores above this value (the subject reports use '
                        'ARTIFACT_THRESHOLD of the HPC config).')
    p.add_argument('--once', action='store_true', help='Run one scheduling round and exit.')
    p.add_argument('--status', action='store_true', help='Print the state and exit.')
    p.add_argument('--retry-failed', action='store_true', help='Queue failed and skipped subjects again.')
    p.add_argument('--reset', metavar='IDS',
                   help='Process these subjects again: HPC data is removed, fetched results go to '
                        '.preproc_driver/reset_backup/. With --status only resets.')
    p.add_argument('--exclude-sessions', metavar='LIST',
                   help='Leave sessions out of future uploads, e.g. sub-072_ses-2,73_ses-1.')
    p.add_argument('--include-sessions', metavar='LIST', help='Undo --exclude-sessions for these sessions.')
    p.add_argument('--report-only', action='store_true', help='Rebuild the cohort report and exit.')
    p.add_argument('preproc_args', nargs=argparse.REMAINDER,
                   help='After --: options for preproc_bids.py, e.g. --skip-harmonization or --sr-min-ratio 2')
    args = p.parse_args(argv)
    args.preproc_args = [a for a in args.preproc_args if a != '--']
    if any(a.split('=')[0] in ('--bids-dir', '--out-dir', '--subjects', '--template', '--run-id')
           for a in args.preproc_args):
        p.error('paths, subjects and template are set by hpc/preproc.sbatch and the HPC config')
    driver_options = {o for a in p._actions for o in a.option_strings}
    misplaced = [a for a in args.preproc_args if a.split('=')[0] in driver_options]
    if misplaced:
        p.error(f'{" ".join(misplaced)} after "--" would go to preproc_bids.py; put driver options before "--"')
    if not args.remote_bids.startswith('/'):
        p.error('--remote-bids must be an absolute path')
    if min(args.max_on_hpc, args.max_failed, args.poll) < 1:
        p.error('limits and --poll must be positive')
    bids, out = args.local_bids.resolve(), args.local_out.resolve()
    if out == bids or bids in out.parents or out in bids.parents:
        p.error('--local-out must be a separate directory, neither inside nor above --local-bids')
    return args


def select_subjects(args):
    known = sorted(p.name for p in args.local_bids.glob('sub-*') if p.is_dir())
    if args.all:
        return known
    if args.subjects:
        items = args.subjects.split(',')
    else:
        items = [line.split('#')[0] for line in args.subjects_file.read_text().splitlines()]
    subjects, missing = cd.resolve_subjects([i for i in items if i.strip()], known)
    if missing:
        raise SystemExit(f'Not in {args.local_bids}: {", ".join(missing)}')
    return subjects


def main(argv=None):
    args = parse_args(argv)
    if not args.local_bids.is_dir():
        raise SystemExit(f'{args.local_bids} not found')
    driver = PreprocDriver(args)
    driver.state_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        driver.cohort_report()
        return 0
    driver.load(select_subjects(args))
    if args.status and not (args.reset or args.exclude_sessions or args.include_sessions):
        driver.status()
        return 0
    lock = driver.state_dir / 'driver.pid'
    if lock.exists():
        try:
            os.kill(int(lock.read_text()), 0)
            raise SystemExit(f'Another driver is running (PID {lock.read_text().strip()})')
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    try:
        if args.exclude_sessions or args.include_sessions:
            driver.set_excluded_sessions(args.exclude_sessions, args.include_sessions)
        if args.reset:
            subjects, missing = cd.resolve_subjects([s for s in args.reset.split(',') if s.strip()],
                                                    list(driver.state['subjects']))
            if missing:
                raise SystemExit(f'--reset: not in the selected subjects: {", ".join(missing)}')
            driver.reset(subjects)
        if args.status:
            driver.status()
            return 0
        if args.retry_failed:
            for _, entry in driver.entries('failed', 'skipped'):
                entry.update(status='pending', reason=None)
        driver.save()
        driver.hpc.helper(op='prepare_staging', root=driver.remote_bids)
        driver.log(f'Driver started: {len(driver.entries("pending"))} pending, remote {driver.remote_bids}, '
                   f'options {" ".join(args.preproc_args) or "(defaults)"}')
        return driver.run()
    finally:
        lock.unlink()


if __name__ == '__main__':
    sys.exit(main())
