"""Run the frozen GME baseline in an isolated directory on the existing GPU host."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-old100-common400-gme-20261130'
REMOTE = '/home/ws/ActiveRank-gme-old100-common400-20261130'
ARCHIVE = Path('/tmp/activerank-old100-common400-gme-20261130.tar.gz')
HOST = 'dbpruner-remote'


def status(stage, **extra):
    obj = dict(stage=stage, updated_unix=time.time(), **extra)
    p = OUT / 'dispatch-status.json'
    t = p.with_suffix('.next.json')
    t.write_text(json.dumps(obj, indent=2) + '\n')
    t.replace(p)
    print(json.dumps(obj), flush=True)


def run(args, **kwargs):
    subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def main():
    try:
        status('queued_after_fresh300_gpu')
        prior_status=ROOT/'outputs/mmqa-validation300-gme-20261130/dispatch-status.json'
        while True:
            state=json.loads(prior_status.read_text())
            if state['stage']=='complete':break
            if state['stage'].startswith('blocked'):raise RuntimeError('Prior300 GPU baseline blocked; inspect before proceeding.')
            time.sleep(20)
        protocol = json.loads((OUT / 'payload/protocol.json').read_text())
        prior = json.loads((ROOT / 'outputs/mmqa-validation100-gme-20261127/payload/protocol.json').read_text())
        for key in ('model', 'revision', 'remote_model_cache'):
            assert protocol[key] == prior[key]
        assert protocol['inputs']['gme_inference.py'] == prior['inputs']['gme_inference.py']
        assert protocol['inputs']['official-model-tree.json'] == prior['inputs']['official-model-tree.json']
        digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
        status('transferring_public_candidates', archive_sha256=digest)
        run(['scp', '-o', 'BatchMode=yes', str(ARCHIVE), f'{HOST}:{ARCHIVE}'])
        status('running_gpu_encoder')
        command = f'''set -eu
test "$(sha256sum {ARCHIVE} | cut -d ' ' -f1)" = {digest}
mkdir {REMOTE}
tar -xzf {ARCHIVE} -C {REMOTE}
cp -a --reflink=auto /home/ws/ActiveRank-gme-validation300-20261130/vector-cache {REMOTE}/vector-cache
CUDA_VISIBLE_DEVICES=0 USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 /home/ws/ActiveRank-m3doc-20261116/.venv/bin/python -u {REMOTE}/runner.py {REMOTE} > {REMOTE}/run.log 2>&1
'''
        run(['ssh', '-x', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30',
             '-o', 'ServerAliveCountMax=3', HOST, 'bash', '-s'], input=command, text=True)
        status('collecting_sealed_encoder_results')
        target = OUT / 'remote-results'
        target.mkdir(exist_ok=False)
        run(['scp', '-o', 'BatchMode=yes', '-r', f'{HOST}:{REMOTE}/terminal', str(target)])
        # The summary is copied last: it acts as the completion marker for the evaluator.
        pending = target / 'encoder-summary.pending.json'
        run(['scp', '-o', 'BatchMode=yes', f'{HOST}:{REMOTE}/encoder-summary.json', str(pending)])
        summary = json.loads(pending.read_text())
        assert summary['questions'] == 100
        assert summary['protocol_sha256'] == hashlib.sha256((OUT / 'payload/protocol.json').read_bytes()).hexdigest()
        for name, h in summary['terminal_hashes'].items():
            assert hashlib.sha256((target / 'terminal' / name).read_bytes()).hexdigest() == h
        pending.replace(target / 'encoder-summary.json')
        status('complete', questions=100, generation_calls=0)
    except Exception as exc:
        status('blocked_no_automatic_retry', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
