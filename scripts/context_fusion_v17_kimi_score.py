"""Score the completed fixed App pilot, only after locking every output."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/context-fusion-v17-kimi/app-pilot'
sys.path[:0] = [str(ROOT / 'upstream/multimodalqa-v16'),
               '/private/tmp/activerank-mmqa-v16-deps']
from evaluate import list_em, list_f1


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = read(OUT / 'config.json')
    status = read(OUT / 'collection-status.json')
    if len(status) != 42 or any(r['status'] != 'schema_valid' for r in status):
        raise SystemExit('All 42 outputs must validate before opening labels.')
    lock = {str(p.relative_to(ROOT)): sha(p) for p in OUT.glob('*/*/*.json')
            if p.name in ('result.json', 'validated-answer.json', 'validated-decision.json', 'context.json')}
    lockfile = OUT / 'pre-score-output-lock.json'
    if lockfile.exists():
        if read(lockfile)['artifact_files'] != lock:
            raise ValueError('Outputs changed after scoring lock')
    else:
        lockfile.write_text(json.dumps({'locked_utc': datetime.now(timezone.utc).isoformat(),
                                      'artifact_files': lock}, indent=2) + '\n')
    # Labels are first accessed only after the above validation and locking.
    rows = []
    arms = ['ordinary'] + config['variants']
    for qid in config['qids']:
        labels = read(ROOT / 'outputs/mmqa-fusion-v16/labels' / (qid + '.json'))
        refs = [str(a['answer']) for a in labels['answers']]
        baseline = read(ROOT / 'outputs/context-fusion-v17/ordinary-reader-inputs' / qid / 'context.json')
        initial = [c['id'] for c in baseline['evidence']]
        for arm in arms:
            if arm == 'ordinary':
                folder = OUT / qid / arm
                context = baseline
            else:
                folder = OUT / qid / ('reader_' + arm)
                context = read(folder / 'context.json')
            prediction = read(folder / 'validated-answer.json')
            selected = [c['id'] for c in context['evidence']]
            supports = set(labels['support_ids'])
            rows.append({'qid': qid, 'arm': arm, 'answer': prediction['answer'],
                         'reference': refs, 'em': list_em(prediction['answer'], refs),
                         'f1': list_f1(prediction['answer'], refs), 'selected_ids': selected,
                         'selected_documents': len(selected),
                         'changed_from_baseline': selected != initial,
                         'support_recall': len(set(selected) & supports) / len(supports),
                         'all_annotated_support_present': supports <= set(selected)})
    summary = {}
    for arm in arms:
        subset = [r for r in rows if r['arm'] == arm]
        summary[arm] = {'questions': len(subset),
                        'em_percent': 100 * sum(r['em'] for r in subset) / len(subset),
                        'f1_percent': 100 * sum(r['f1'] for r in subset) / len(subset),
                        'mean_selected_documents': sum(r['selected_documents'] for r in subset) / len(subset),
                        'complete_support_questions': sum(r['all_annotated_support_present'] for r in subset)}
    first_qid = config['qids'][0]
    sensitivity = {}
    for arm in arms:
        subset = [r for r in rows if r['arm'] == arm and r['qid'] != first_qid]
        sensitivity[arm] = {'questions': len(subset),
                            'em_percent': 100 * sum(r['em'] for r in subset) / len(subset),
                            'f1_percent': 100 * sum(r['f1'] for r in subset) / len(subset)}
    observed_deviations = [config['qids'][0], config['qids'][3]]
    second_sensitivity = {}
    for arm in arms:
        subset = [r for r in rows if r['arm'] == arm and r['qid'] not in observed_deviations]
        second_sensitivity[arm] = {'questions': len(subset),
                                   'em_percent': 100 * sum(r['em'] for r in subset) / len(subset),
                                   'f1_percent': 100 * sum(r['f1'] for r in subset) / len(subset)}
    result = {'status': 'completed_exploratory_native_app_pilot', 'summary': summary, 'rows': rows,
              'sensitivity_excluding_first_question_with_known_tool_protocol_deviation': sensitivity,
              'observed_tool_deviation_questions': observed_deviations,
              'sensitivity_excluding_observed_tool_deviation_questions': second_sensitivity,
              'model': 'Kimi App K3 进阶; backend version not independently exposed',
              'limitations': [
                  'Six development questions; not a full benchmark or SOTA comparison.',
                  'Fresh App tasks isolate supplied dialogue, but hidden system context/memory is not independently auditable.',
                  'Readers see arm names in file paths; this UI pilot is not blinded to condition labels.',
                  'Native UI has no API byte-level image delivery receipts, token usage or cost accounting.',
                  'First score_utility task used shell commands despite the no-shell instruction; keep as protocol-deviating exploratory evidence.',
                  'Fourth question relevance reader used ls -l on the supplied image despite the no-shell instruction. Remaining task traces are not exhaustively audited.',
                  'UI image preview range errors were observed; model-side image delivery cannot be certified from that UI alone.',
                  'All arms receive a shared table; image-independent shortcuts may remain.',
                  'Support annotation coverage is secondary and not a proof of evidence necessity.',
                  'no_score_utility retains the ordinary initial context and is not prior-free.']}
    (OUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
