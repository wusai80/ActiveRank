"""Summarize only a completed, sealed six-query diagnostic."""
import json
from pathlib import Path
from inspect_mmqa_library_structure import sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-two-library-validation-20261117'


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    for name, digest in manifest.items():
        assert sha(OUT / name) == digest, name
    protocol = json.loads((OUT / 'protocol.json').read_text())
    results = json.loads((OUT / 'evaluation/results.json').read_text())
    assert len(results) == 30
    summary = json.loads((OUT / 'evaluation/summary.json').read_text())
    cases = []
    for q in protocol['questions']:
        arms = {r['arm']: {'answers': r['response']['answers'], **r['scores'],
                           'insufficient_evidence_self_report': r['response']['insufficient_evidence']}
                for r in results if r['qid'] == q['qid']}
        em = {arm: row['list_em'] for arm, row in arms.items()}
        cases.append({**q, 'arms': arms,
                      'no_context_exact_match': em['no_context'] == 1,
                      'roundrobin_beats_both_singletons_em': em['roundrobin'] > max(em['table_only'], em['text_only']),
                      'oracle_correct_both_singletons_and_no_context_wrong_em': em['oracle_support'] == 1 and
                           max(em['no_context'], em['table_only'], em['text_only']) == 0})
    calls = [json.loads(p.read_text()) for p in (OUT / 'calls').glob('*/validated.json')]
    usage_keys = {k for c in calls for k in (c.get('usage') or {})}
    output = {'summary': summary, 'cases': cases,
              'observed_usage': {k: sum((c.get('usage') or {}).get(k, 0) for c in calls) for k in sorted(usage_keys)},
              'sum_call_wall_seconds': sum(c['wall_seconds'] for c in calls),
              'raw_outputs_are_authoritative_for_semantic_audit': True,
              'scope': 'Selected exposed questions, one repeat, BM25 and simple roundrobin. No LLM fusion efficacy or population claim.',
              'runtime': 'Python 3.10; initial preparation with default Python stopped before artifact creation because nltk was unavailable.',
              'pre_inference_infrastructure_failures': len(list((OUT / 'infrastructure-failures').glob('*')))}
    target = OUT / 'readout.json'
    with target.open('x') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write('\n')
    with (OUT / 'readout-manifest.json').open('x') as f:
        json.dump({'parent_manifest_sha256': sha(OUT / 'manifest.json'),
                   'script_sha256': sha(Path(__file__)), 'readout_sha256': sha(target)}, f, indent=2)
        f.write('\n')
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
