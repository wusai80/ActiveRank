"""Read only completed sealed need-guided experiment outputs."""
import json
from pathlib import Path
from inspect_mmqa_library_structure import sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-need-guided-20261117'
PARENT = ROOT / 'outputs/mmqa-two-library-validation-20261117'


def main():
    for name, digest in json.loads((OUT / 'manifest.json').read_text()).items():
        assert sha(OUT / name) == digest, name
    protocol = json.loads((OUT / 'protocol.json').read_text())
    rows = json.loads((OUT / 'evaluation/results.json').read_text())
    summary = json.loads((OUT / 'evaluation/summary.json').read_text())
    parent_rows = json.loads((PARENT / 'evaluation/results.json').read_text())
    cases = []
    stage_ids = {'plan': set(), 'update': set(), 'select': set(), 'reader': set()}
    for q in protocol['questions']:
        pool = json.loads((OUT / 'pools' / (q['qid'] + '.json')).read_text())
        sel = json.loads((OUT / 'selections' / (q['qid'] + '.json')).read_text())
        for stage, folder in [('plan', 'plans'), ('update', 'updates'), ('select', 'selections')]:
            stage_ids[stage].add(json.loads((OUT / folder / (q['qid'] + '.json')).read_text())['call_id'])
        arms = {r['arm']: {'answers': r['response']['answers'], **r['scores'],
                          'all_support': r['all_support'], 'support_recall': r['support_recall'],
                          'insufficient_evidence_self_report': r['response']['insufficient_evidence']}
                for r in rows if r['qid'] == q['qid']}
        old = next(r for r in parent_rows if r['qid'] == q['qid'] and r['arm'] == 'no_context')
        cases.append({**q, 'arms': arms, 'no_context_answers': old['response']['answers'],
                      'ordinary_and_llm_identical_context': pool['need_retrieval_roundrobin'] == sel['doc_ids'],
                      'selection_steps': sel['selection_steps'], 'pool_coverage': summary['pool_coverage'][q['qid']]})
    stage_ids['reader'] = {r['call_id'] for r in rows if r['call_root'] == str(OUT)}
    stage_costs = {}
    for stage, ids in stage_ids.items():
        calls = [json.loads((OUT / 'calls' / i / 'validated.json').read_text()) for i in ids]
        stage_costs[stage] = {'new_calls': len(calls), 'sum_wall_seconds': sum(c['wall_seconds'] for c in calls),
                              'mean_wall_seconds': sum(c['wall_seconds'] for c in calls)/max(1,len(calls))}
    result = {'summary': summary, 'stage_costs': stage_costs, 'cases': cases,
              'method_comparison': {'retrieval_package': 'need_retrieval_roundrobin versus original_roundrobin',
                                    'selection_given_same_candidates': 'need_retrieval_llm versus need_retrieval_roundrobin',
                                    'ordinary_expansion_control': 'entity_link_roundrobin'},
              'semantic_or_alias_rescoring_applied': False}
    dest = OUT / 'readout.json'
    with dest.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    with (OUT / 'readout-manifest.json').open('x') as f:
        json.dump({'readout_sha256': sha(dest), 'parent_manifest_sha256': sha(OUT / 'manifest.json'),
                   'script_sha256': sha(Path(__file__))}, f, indent=2)
        f.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
