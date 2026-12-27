"""Run the frozen 50-query comparison; stop and record any incomplete call."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/m3doc-grok-comparison-20261116'


def status(phase, **extra):
    data = {'phase': phase, 'time_unix': time.time(), 'pid': os.getpid(), **extra}
    path = OUT / 'pipeline-status.json'
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)
    print(json.dumps(data), flush=True)


def main():
    status('starting')
    try:
        spec = importlib.util.spec_from_file_location('comparison', ROOT / 'scripts/m3doc_grok_comparison.py')
        comparison = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(comparison)
        comparison.verify_lock()
        assert (OUT / 'candidate-images/manifest.json').exists(), 'Candidate export incomplete'
        assert len(list((OUT / 'candidate-images').glob('*.png'))) == 1445
        status('selection')
        comparison.run('select', 50)
        status('reading')
        comparison.run('read', 50)
        status('local_evaluation')
        evaluator = ROOT / 'scripts/m3doc_grok_evaluate.py'
        assert comparison.sha(evaluator) == comparison.sha(OUT / 'evaluation-code/m3doc_grok_evaluate.py')
        with (OUT / 'evaluation.log').open('x') as out:
            subprocess.run([sys.executable, str(evaluator)], stdout=out, stderr=subprocess.STDOUT, check=True)
        status('completed', validated_calls=len(list((OUT / 'calls').glob('*/validated.json'))))
        # Mutable progress logs and bulk images are excluded. Images have individual
        # receipts; final traces, outputs, protocols and scripts are sealed here.
        files = {}
        for path in sorted(OUT.rglob('*')):
            if not path.is_file() or 'candidate-images' in path.parts or path.name == 'manifest.json' or path.name.endswith('.log'):
                continue
            files[str(path.relative_to(OUT))] = comparison.sha(path)
        with (OUT / 'manifest.json').open('x') as f:
            json.dump({'status': 'complete', 'files': files,
                       'candidate_manifest_sha256': comparison.sha(OUT / 'candidate-images/manifest.json')}, f, indent=2)
            f.write('\n')
    except Exception as e:
        status('stopped', reason=f'{type(e).__name__}: {e}',
               validated_calls=len(list((OUT / 'calls').glob('*/validated.json'))),
               failed_calls=sum(not (p.parent / 'validated.json').exists()
                                for p in (OUT / 'calls').glob('*/failed.json')))
        raise


if __name__ == '__main__':
    main()
