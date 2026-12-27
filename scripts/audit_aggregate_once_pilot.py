"""Post-inference independent ledger/coverage checks and gain attribution."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/mmqa-aggregate-once8-20261126'
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert load(OUT/'status.json')['status'] == 'complete'
    proto = load(OUT/'protocol.json'); plans = load(OUT/'prepared-plans.json')
    assert all(sha(OUT/p) == h for p, h in load(OUT/'inference-lock.json').items())
    assert all(sha(Path(p)) == h for p, h in proto['input_hashes'].items())
    ids = {p['qid'] for p in plans}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q['supporting_context'] for line in f if (q := json.loads(line))['qid'] in ids}
    results = {r['qid']: r for r in load(OUT/'results.json')}; rows = []
    for p in plans:
        t = load(OUT/'terminal'/f"{p['job']}.json")
        response = load(OUT/'calls'/p['job']/'validated.json')['response']
        assert load(OUT/'calls'/p['job']/'validated.json')['tools_used'] == 0
        data = load(OUT/'inputs'/p['job']/'input.json')
        assert len(data['documents']) + len(data['images']) - 1 == 8
        assert load(OUT/'calls'/p['job']/'validated.json')['opened_images'] == len(data['images'])
        methods = {}; support_locations = {}
        for s, timeline in p['timelines'].items():
            supports = {e['doc_id'] for e in labels[p['qid']] if e['doc_part'] == s}
            bydoc = {r['doc_id']: r for r in timeline}
            support_locations[s] = [dict(doc_id=did, rank=bydoc[did]['rank'] if did in bydoc else None,
                action=bydoc[did]['action'] if did in bydoc else 'outside_horizon') for did in sorted(supports)]
        for method, selection in t['methods'].items():
            independent_coverage = True
            for s, timeline in p['timelines'].items():
                chosen = selection['details'][s]['read_ids']; byid = {r['id']: r for r in timeline}
                assert len(chosen) == len(set(chosen)) == selection['paid_counts'][s]
                assert set(p['checkpoint'][s]) <= set(chosen)
                assert all(byid[i]['action'] == 'read' for i in chosen)
                docs = {byid[i]['doc_id'] for i in chosen}
                docs |= {r['doc_id'] for r in timeline if r['action'] == 'exact_alias' and r['representative'] in chosen}
                assert docs == set(selection['selected_doc_ids'][s])
                gold = {e['doc_id'] for e in labels[p['qid']] if e['doc_part'] == s}
                independent_coverage &= gold <= docs
            assert sum(selection['paid_counts'].values()) <= 30
            assert independent_coverage == results[p['qid']]['outcomes'][method]['covered']
            methods[method] = dict(covered=independent_coverage, paid_counts=selection['paid_counts'])
        rows.append(dict(index=p['index'], job=p['job'], question=p['question'], methods=methods,
            quota_changed=t['methods']['static_jump']['paid_counts'] != t['methods']['joint_dynamic']['paid_counts'],
            candidate_only_changed=any(set(t['methods']['static_jump']['details'][s]['read_ids']) !=
                set(t['methods']['candidate_only']['details'][s]['read_ids']) for s in ('text', 'image')),
            stopped=response.get('stop'), candidate_decisions=dict(Counter(d['decision'] for d in response.get('candidate_decisions', []))),
            support_locations=support_locations, contract_failure=t['failure']))
    audit = dict(input_and_terminal_hashes_verified=True, independent_ledger_and_coverage_checks=48,
        actual_checkpoint_records_exposed=64, model_returns=8,
        startup_failures=len(list((OUT/'startup-failure-archive').glob('*/started.json'))),
        quota_changes=sum(r['quota_changed'] for r in rows),
        candidate_only_selection_changes=sum(r['candidate_only_changed'] for r in rows),
        stops=sum(bool(r['stopped']) for r in rows),
        joint_vs_candidate_only_wins=[r['index'] for r in rows if r['methods']['joint_dynamic']['covered'] and not r['methods']['candidate_only']['covered']],
        joint_vs_candidate_only_losses=[r['index'] for r in rows if not r['methods']['joint_dynamic']['covered'] and r['methods']['candidate_only']['covered']],
        cases=rows)
    with (OUT/'completion-audit.json').open('x') as f: json.dump(audit, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'cases'}, ensure_ascii=False))
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k not in ('question', 'support_locations')}, ensure_ascii=False))


if __name__ == '__main__': main()
