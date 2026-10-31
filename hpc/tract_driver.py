#!/usr/bin/env python3
"""Run the lesion-tract overlap on the HPC for subjects whose LST-AI results are on the workstation.

Companion of cohort_driver.py (same directory, same ssh/transfer rules). It reads the LST-AI
derivatives that cohort_driver.py fetched into --local-out, uploads per subject only what
Pipeline/lesion_tract_overlap.py needs (lesion mask and skull-stripped T1w and FLAIR of each
session) into a dedicated staging directory, submits hpc/tract_overlap.sbatch, fetches
derivatives/tract_overlap/<sub> once the job completed, verifies every file by SHA-256 and
removes the subject from the HPC. The atlas and template are configured on the HPC
(hpc/config.local.sh: MNI_T1_TEMPLATE, TRACT_DIR, ...). Restart at any time: the state is
kept in <local-out>/.tract_driver/state.json.

  python3 tract_driver.py --local-out /mnt/e/COHORT/hpc_results \\
      --remote-bids /data2/core-nrad-liebig/chemingw/INIM_NIPipeline/staging/COHORT_tracts --all
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

import cohort_driver as cd
from cohort_driver import FAILED, FINISHED, Hpc, RemoteError, manifest, receive, send

LST = 'derivatives/lst-ai-v1.2.0_docker'
RESULT = 'derivatives/tract_overlap'


def session_inputs(lst_root, sub, ses):
    """Files of one session that the overlap script reads, relative to --local-out, or None if incomplete."""
    base = lst_root / sub / ses
    prefix = f'{sub}_{ses}'
    lesion = base / 'anat' / f'{prefix}_space-FLAIR_label-lesion_mask.nii.gz'
    t1 = base / 'temp' / f'{prefix}_space-t1w_desc-stripped_T1w.nii.gz'
    flair = [base / 'temp' / f'{prefix}_space-{case}_desc-stripped_FLAIR.nii.gz' for case in ('flair', 'FLAIR')]
    flair = [p for p in flair if p.is_file()]
    if not (lesion.is_file() and t1.is_file() and flair):
        return None
    return [lesion, t1, flair[0]]


def upload_files(local_out, sub, excluded=()):
    """(relative paths, incomplete sessions) for the sessions that can be processed."""
    local_out = Path(local_out)
    lst_root = local_out / LST
    rels, incomplete = [], []
    for ses_dir in sorted((lst_root / sub).glob('ses-*')):
        if ses_dir.name in excluded:
            continue
        files = session_inputs(lst_root, sub, ses_dir.name)
        if files is None:
            incomplete.append(ses_dir.name)
        else:
            rels += [p.relative_to(local_out).as_posix() for p in files]
    return rels, incomplete


def result_paths(sub):
    return [f'{RESULT}/{sub}']


class TractDriver:
    def __init__(self, args):
        self.args = args
        self.hpc = Hpc(args.host, args.ssh, args.remote_repo)
        self.local_out = args.local_out.resolve()
        self.remote_bids = args.remote_bids.rstrip('/')
        self.state_dir = self.local_out / '.tract_driver'
        self.state_file = self.state_dir / 'state.json'
        self.log_file = self.state_dir / 'driver.log'
        self.state = {'subjects': {}}

    def log(self, message):
        line = f'{datetime.now().isoformat(timespec="seconds")} {message}'
        print(line, flush=True)
        with self.log_file.open('a') as stream:
            stream.write(line + '\n')

    def save(self):
        tmp = self.state_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state, indent=2) + '\n')
        tmp.replace(self.state_file)

    def load(self, subjects):
        if self.state_file.exists():
            self.state = json.loads(self.state_file.read_text())
            if self.state.get('remote_bids') != self.remote_bids:
                raise SystemExit(f'State in {self.state_file} belongs to --remote-bids '
                                 f'{self.state.get("remote_bids")}; use that or a new --local-out')
        self.state['remote_bids'] = self.remote_bids
        for sub in subjects:
            self.state['subjects'].setdefault(sub, {'status': 'pending'})

    def entries(self, *statuses):
        return [(s, e) for s, e in self.state['subjects'].items() if e['status'] in statuses]

    def start(self, sub, entry):
        rels, incomplete = upload_files(self.local_out, sub)
        if not rels:
            reason = 'no session with lesion mask and skull-stripped T1w/FLAIR in ' + LST
            entry.update(status='skipped', remote_data=False, reason=reason)
            self.log(f'{sub}: SKIPPED before upload: {reason}')
            return
        if incomplete:
            self.log(f'{sub}: sessions without complete inputs are left out: {", ".join(incomplete)}')
        for rel in rels:
            error = cd.broken_gzip(self.local_out / rel)
            if error:
                entry.update(status='skipped', remote_data=False, reason=f'corrupt file {rel}: {error}')
                self.log(f'{sub}: SKIPPED before upload: {entry["reason"]}')
                return
        self.log(f'{sub}: uploading {len(rels)} files')
        entry['remote_data'] = True
        send(self.hpc, self.local_out, rels, self.remote_bids)
        if manifest(self.local_out, rels) != self.hpc.helper(op='manifest', root=self.remote_bids, rels=rels):
            raise RemoteError(f'{sub}: upload verification failed')
        out = self.hpc.in_repo(
            f'BIDS_DIR={shlex.quote(self.remote_bids)} sbatch --parsable --time {shlex.quote(self.args.time)} '
            f'hpc/tract_overlap.sbatch {shlex.quote(sub)} ' + ' '.join(map(shlex.quote, self.args.tract_args)))
        job = out.strip().split(';')[0]
        if not job.isdigit():
            raise RemoteError(f'{sub}: could not read the job id from sbatch: {out!r}')
        entry.update(status='submitted', job=job, submitted=datetime.now().isoformat(timespec='seconds'))
        self.log(f'{sub}: submitted job {job}')

    def fetch(self, sub, entry):
        rels = result_paths(sub)
        remote = self.hpc.helper(op='manifest', root=self.remote_bids, rels=rels)
        if not any(name.endswith('_qc.png') for name in remote):
            raise RemoteError(f'{sub}: job {entry["job"]} completed but wrote no result (no *_qc.png)')
        self.log(f'{sub}: fetching {len(remote)} files ({sum(v.get("size", 0) for v in remote.values()) / 1e6:.0f} MB)')
        receive(self.hpc, self.remote_bids, sorted(remote), self.local_out)
        local = manifest(self.local_out, sorted(remote))
        if local != remote:
            differing = sorted(k for k in remote if local.get(k) != remote[k])[:5]
            raise RemoteError(f'{sub}: download verification failed, e.g. {differing}')
        repo_root = self.hpc.in_repo('pwd').strip()
        logs = self.hpc.helper(op='manifest', root=repo_root, rels=[f'logs/inim-tract-{entry["job"]}_*.out'])
        if logs:
            receive(self.hpc, repo_root, sorted(logs), self.state_dir / 'slurm')
        # Only now, with every file verified locally, remove the subject from the HPC.
        self.hpc.helper(op='remove', root=self.remote_bids, subject=sub, rels=[f'{LST}/{sub}'] + rels)
        entry.update(status='done', remote_data=False, fetched=datetime.now().isoformat(timespec='seconds'))
        self.log(f'{sub}: done, verified locally and removed from the HPC')

    def poll(self):
        submitted = self.entries('submitted')
        states = cd.job_states(self.hpc, {e['job'] for _, e in submitted})
        for sub, entry in submitted:
            state = states.get(entry['job'], 'UNKNOWN')
            try:
                if state == 'COMPLETED':
                    self.fetch(sub, entry)
                elif state in FAILED:
                    entry.update(status='failed', reason=f'job {entry["job"]} {state}')
                    self.log(f'{sub}: FAILED ({entry["reason"]}); data stays on the HPC for inspection')
            except RemoteError as error:
                if error.transient:
                    raise
                entry.update(status='failed', reason=str(error))
                self.log(f'{sub}: FAILED: {error}; data stays on the HPC for inspection')
            finally:
                self.save()
        if len(self.entries('failed')) >= self.args.max_failed:
            return False
        for sub, entry in self.entries('pending'):
            on_hpc = len(self.entries('submitted')) + sum(1 for _, e in self.entries('failed') if e.get('remote_data'))
            if on_hpc >= self.args.max_on_hpc:
                break
            try:
                self.start(sub, entry)
            except RemoteError as error:
                if error.transient:
                    raise
                entry.update(status='failed', reason=str(error))
                self.log(f'{sub}: FAILED to start: {error}')
            self.save()
        return True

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
            self.hpc.helper(op='remove', root=self.remote_bids, subject=sub, rels=[f'{LST}/{sub}'] + result_paths(sub))
            for rel in result_paths(sub):
                source = self.local_out / rel
                if os.path.lexists(source):
                    (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(source), str(backup / rel))
            self.state['subjects'][sub] = {'status': 'pending', 'reset': datetime.now().isoformat(timespec='seconds')}
            self.save()
            self.log(f'{sub}: reset')

    def status(self):
        counts = {}
        for sub, entry in sorted(self.state['subjects'].items()):
            counts[entry['status']] = counts.get(entry['status'], 0) + 1
            if entry['status'] in ('submitted', 'failed', 'skipped'):
                print(f'{sub:>14} {entry["status"]:<9} job={entry.get("job", "-")} {entry.get("reason", "")}')
        print(' '.join(f'{k}={v}' for k, v in sorted(counts.items())))

    def run(self):
        admitting = True
        while True:
            try:
                admitting = self.poll() and admitting
            except RemoteError as error:
                if not error.transient:
                    raise
                self.log(f'HPC not reachable, retrying at the next poll: {error}')
            if not self.entries('submitted') and (not admitting or not self.entries('pending')):
                break
            if self.args.once:
                return 0
            time.sleep(self.args.poll)
        failed, skipped = self.entries('failed'), self.entries('skipped')
        if not admitting:
            self.log(f'Stopped admitting subjects after {len(failed)} failures (--max-failed)')
        self.log(f'Finished: {len(self.entries("done"))} done, {len(failed)} failed, '
                 f'{len(skipped)} skipped, {len(self.entries("pending"))} pending')
        return 1 if failed or skipped else 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--local-out', type=Path, required=True,
                   help='The --local-out of cohort_driver.py: LST-AI results are read from derivatives/ there '
                        'and the overlap results are written to derivatives/tract_overlap/.')
    p.add_argument('--remote-bids', required=True,
                   help='Dedicated staging directory on the HPC (not the one of cohort_driver.py); '
                        'subjects are deleted there after fetching.')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--subjects', help='Comma-separated IDs, e.g. 394,sub-395.')
    group.add_argument('--subjects-file', type=Path, help='One ID per line; # comments allowed.')
    group.add_argument('--all', action='store_true', help='Every subject with LST-AI results in --local-out.')
    p.add_argument('--host', default='core-mgm')
    p.add_argument('--remote-repo', default='~/code/INIMNeuroimagingPipeline')
    p.add_argument('--ssh', default='ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60')
    p.add_argument('--max-on-hpc', type=int, default=10, help='Subjects with data on the HPC. Default: 10')
    p.add_argument('--max-failed', type=int, default=3, help='Stop admitting subjects after this many failures.')
    # Pilot (full SyN, 8 CPUs): about 2.5 min per session; the template asks for 2 h.
    p.add_argument('--time', default='04:00:00', help='Slurm time limit per subject. Default: 04:00:00')
    p.add_argument('--poll', type=int, default=120, help='Seconds between checks. Default: 120')
    p.add_argument('--once', action='store_true', help='Run one scheduling round and exit.')
    p.add_argument('--status', action='store_true', help='Print the state and exit.')
    p.add_argument('--retry-failed', action='store_true', help='Queue failed and skipped subjects again.')
    p.add_argument('--reset', metavar='IDS',
                   help='Process these subjects again: HPC data is removed, fetched results go to '
                        '.tract_driver/reset_backup/. With --status only resets.')
    p.add_argument('tract_args', nargs=argparse.REMAINDER,
                   help='After --: options for lesion_tract_overlap.py, e.g. --fast or --tract-threshold 0.5')
    args = p.parse_args(argv)
    args.tract_args = [a for a in args.tract_args if a != '--']
    if any(a.split('=')[0] in ('--bids-dir', '--sub', '--ses', '--out-dir', '--template', '--tract-dir')
           for a in args.tract_args):
        p.error('paths, subject and session are set by hpc/tract_overlap.sbatch and the HPC config')
    driver_options = {o for a in p._actions for o in a.option_strings}
    misplaced = [a for a in args.tract_args if a.split('=')[0] in driver_options]
    if misplaced:
        p.error(f'{" ".join(misplaced)} after "--" would go to lesion_tract_overlap.py; put driver options before "--"')
    if not args.remote_bids.startswith('/'):
        p.error('--remote-bids must be an absolute path')
    if min(args.max_on_hpc, args.max_failed, args.poll) < 1:
        p.error('limits and --poll must be positive')
    return args


def select_subjects(args):
    known = sorted(p.name for p in (args.local_out / LST).glob('sub-*') if p.is_dir())
    if args.all:
        return known
    if args.subjects:
        items = args.subjects.split(',')
    else:
        items = [line.split('#')[0] for line in args.subjects_file.read_text().splitlines()]
    subjects, missing = cd.resolve_subjects([i for i in items if i.strip()], known)
    if missing:
        raise SystemExit(f'No LST-AI results in {args.local_out / LST} for: {", ".join(missing)}')
    return subjects


def main(argv=None):
    args = parse_args(argv)
    if not (args.local_out / LST).is_dir():
        raise SystemExit(f'{args.local_out / LST} not found; --local-out must be the one of cohort_driver.py')
    driver = TractDriver(args)
    driver.state_dir.mkdir(parents=True, exist_ok=True)
    driver.load(select_subjects(args))
    if args.status and not args.reset:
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
                   f'options {" ".join(args.tract_args) or "(defaults)"}')
        return driver.run()
    finally:
        lock.unlink()


if __name__ == '__main__':
    sys.exit(main())
