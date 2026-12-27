"""Read-only FiF preflight. Never launches inference or reads EASE outcomes."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'upstream/failure_is_feedback'
OUT = ROOT / 'outputs/fif-author-pilot-20261206'


def main():
    import pyarrow.parquet as pq
    questions_path = ROOT / 'outputs/ease-independent100-pool-20261205/inference-questions.json'
    questions = json.loads(questions_path.read_text())
    # Project only identity columns; exclude released answers and evidence labels.
    author = pq.read_table(OUT / 'author-dev.parquet', columns=['qid', 'question'])
    author_ids = set(author['qid'].to_pylist())
    author_texts = set(author['question'].to_pylist())
    commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    syntax_errors = []
    files = sorted((REPO / 'src/algorithm/fif').rglob('*.py'))
    for path in files:
        try:
            ast.parse(path.read_text(), filename=str(path))
        except SyntaxError as exc:
            syntax_errors.append({'path': str(path.relative_to(REPO)), 'error': str(exc)})
    probe = subprocess.run(
        [sys.executable, '-c',
         'from src.algorithm.fif.data_structure.layered_component_graph.component.text import Text'],
        cwd=REPO, capture_output=True, text=True, timeout=30)
    (OUT / 'author-import-stderr.txt').write_text(probe.stderr)
    model_runtime = REPO / 'src/algorithm/fif/failure_is_feedback/fif_retriever.py'
    findings = {
        'repository': 'https://github.com/joohyung00/failure_is_feedback',
        'commit': commit,
        'frozen_questions': len(questions),
        'frozen_questions_sha256': hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        'author_released_questions': author.num_rows,
        'qid_overlap': sum(q['qid'] in author_ids for q in questions),
        'question_text_overlap': sum(q['question'] in author_texts for q in questions),
        'fif_python_files_parsed': len(files),
        'syntax_errors': syntax_errors,
        'author_component_import_exit_code': probe.returncode,
        'author_component_import_error': probe.stderr.strip().splitlines()[-1] if probe.stderr else None,
        'budget_script_target_exists': (REPO / 'src/algorithm/fif/failure_is_feedback_budget_limit/fif_retriever.py').exists(),
        'entrypoint_drops_first_sample_before_target_filter': 'sampled_qids[1:]' in model_runtime.read_text(),
        'new_llm_calls': 0,
        'retrieval_results': 0,
        'status': 'Preflight only; corpus design decision pending; runtime not ready',
        'author_code_modified': False,
    }
    (OUT / 'preflight.json').write_text(json.dumps(findings, indent=2) + '\n')
    (OUT / 'target-qids.json').write_text(json.dumps([q['qid'] for q in questions], indent=2) + '\n')
    print(json.dumps(findings, indent=2))


if __name__ == '__main__':
    main()
