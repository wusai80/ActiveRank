"""Capture a single fresh-session check through the installed Kimi Code client."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/context-fusion-v17-kimi/local-client-check'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source = json.loads((OUT.parent / 'preflight/request.json').read_text())
    workspace = Path(tempfile.mkdtemp(prefix='activerank-v17-kimi-')).resolve()
    skills = workspace / 'empty-skills'
    skills.mkdir()
    job = {'model': 'kimi-code/k3', 'prompt': source['prompt'],
           'workspace': str(workspace), 'image': source['expected_image'],
           'expected_answer': source['expected_answer'], 'max_calls': 1,
           'fresh_session': True, 'benchmark_data': False}
    (OUT / 'request.json').write_text(json.dumps(job, indent=2) + '\n')
    started = time.monotonic()
    timed_out = False
    with (OUT / 'events.jsonl').open('x') as stdout, (OUT / 'stderr.txt').open('x') as stderr:
        p = subprocess.Popen(['kimi', '--model', job['model'], '--skills-dir', str(skills),
                              '--output-format', 'stream-json', '--prompt', job['prompt']],
                             cwd=workspace, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            code = p.wait(timeout=180)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(p.pid, signal.SIGKILL)
            code = p.wait()
    record = {'exit_code': code, 'timed_out': timed_out,
              'elapsed_seconds': time.monotonic() - started,
              'status': 'trace_pending_validation' if code == 0 else 'failed',
              'benchmark_calls': 0,
              'events_sha256': hashlib.sha256((OUT / 'events.jsonl').read_bytes()).hexdigest()}
    (OUT / 'record.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
