"""Score once after both 300-question selection and GME encoding are sealed."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-old100-common400-run-20261130'
GME = ROOT / 'outputs/mmqa-old100-common400-gme-20261130'


def record(stage, **extra):
    value = dict(stage=stage, updated_unix=time.time(), **extra)
    path = OUT / 'evaluation-finalizer-status.json'
    tmp = path.with_suffix('.next.json')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)
    print(json.dumps(value), flush=True)


def main():
    with (OUT / 'evaluation-finalizer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'evaluation-started.json').exists():
            raise RuntimeError('Evaluation was already attempted; inspect before resuming.')
        record('waiting_for_both_seals')
        while True:
            state = json.loads((OUT / 'status.json').read_text())
            if state['status'] == 'blocked':
                record('inference_blocked_no_evaluation', error=state.get('error'))
                return 1
            ours = state['status'] == 'ours_complete_awaiting_external_selection_seal'
            external = (GME / 'remote-results/encoder-summary.json').is_file()
            if ours and external:
                assert state['completed'] == 100
                assert (OUT / 'ours-selection-lock.json').is_file()
                assert len(list((OUT / 'terminal').glob('*.json'))) == 100
                assert len(list((OUT / 'comparator-plans').glob('*.json'))) == 100
                break
            time.sleep(20)
        with (OUT / 'evaluation-started.json').open('x') as f:
            json.dump(dict(started_unix=time.time(), automatic_retries=0), f)
        record('evaluating_sealed_original100_common_corpus')
        env = dict(os.environ, USE_TF='0', USE_FLAX='0')
        with (OUT / 'evaluation.log').open('x') as log:
            result = subprocess.run(
                [sys.executable, '-u', str(ROOT / 'scripts/evaluate_mmqa_old100_common400.py')],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            record('evaluation_failed_no_retry', returncode=result.returncode)
            return result.returncode
        summary = json.loads((OUT / 'summary.json').read_text())
        assert summary['questions'] == 100 and summary['attempts'] <= 261
        record('evaluated_awaiting_report', questions=100, coverage=summary['coverage'],
               valid_model_calls=summary['valid_model_calls'], attempts=summary['attempts'])
        return 0


if __name__ == '__main__':
    sys.exit(main())
