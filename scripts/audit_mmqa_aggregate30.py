"""Independent post-seal ledger/coverage and packet audit for confirmation30."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.aggregate_once import continue_selection
OUT = ROOT/'outputs/mmqa-aggregate30-run-20261126'
POOL = ROOT/'outputs/mmqa-aggregate30-pool-20261126'
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
METHODS = ('static_jump', 'candidate_only', 'candidate_stop', 'joint_dynamic')


def frozen_order_bound(timeline, cp, decisions, cfg, support, quotas):
    """Gold-only evaluation: smallest per-source prefix in fixed priority order.

    Unlike unconstrained gold-aware jumping, hold the candidate scoring order
    fixed. Never used by the inference runner or sent to a model.
    """
    extra = {s: sum(r['action']=='read' for r in rows)-len(cp[s]) for s,rows in timeline.items()}
    order = continue_selection(timeline, cp, extra, decisions, cfg)
    required = {}; blocked = []
    for s, rows in timeline.items():
        docs = {r['doc_id']:r for r in rows}
        positions = {i:n for n,i in enumerate(order['details'][s]['read_ids'],1)}
        needed = len(cp[s]); unreachable = False
        for did in support[s]:
            r = docs.get(did)
            if r is None or r['action'] in ('near_discard','low_match_discard'):
                blocked.append(dict(source=s,doc_id=did,reason='outside_horizon' if r is None else r['action']))
                unreachable = True; continue
            rid = r['representative'] if r['action']=='exact_alias' else r['id']
            needed = max(needed,positions[rid])
        required[s] = None if unreachable else needed
    reachable = all(v is not None for v in required.values())
    feasible = reachable and sum(required.values())<=30
    fixed = reachable and all(required[s]<=quotas[s] for s in quotas)
    return dict(required_paid=required,dynamic_feasible=feasible,fixed_quota_feasible=fixed,
                allocation_opportunity=feasible and not fixed,obstacles=blocked,
                order_kind='Fixed per-source priority sequence; only source counts may vary. Gold-aware diagnostic, not deployed policy.')


def main():
    assert load(OUT/'status.json')['status'] == 'complete'
    protocol = load(OUT/'protocol.json')
    assert all(sha(Path(p)) == h for p, h in protocol['input_hashes'].items())
    assert all(sha(OUT/p) == h for p, h in load(OUT/'inference-lock.json').items())
    results = {r['qid']: r for r in load(OUT/'results.json')}
    ids = set(results); assert len(ids) == 30
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        gold = {q['qid']: q['supporting_context'] for line in f if (q := json.loads(line))['qid'] in ids}
    ranks = load(POOL/'rankings.json'); cases = []; source_checks = 0; read_exposures = 0
    forbidden = {'answers', 'supporting_context', 'intermediate_answers', 'pseudo_language_question', 'wiki_entities_in_answers'}
    def check_keys(value):
        if isinstance(value, dict):
            assert not forbidden & value.keys()
            for v in value.values(): check_keys(v)
        elif isinstance(value, list):
            for v in value: check_keys(v)
    for inp in (OUT/'inputs').glob('*/input.json'):
        data = load(inp); check_keys(data)
        manifest = load(OUT/'input-locks'/f'{inp.parent.name}.json')
        assert manifest == {p.name: sha(p) for p in inp.parent.iterdir()}
        receipt = load(OUT/'calls'/inp.parent.name/'validated.json')
        assert receipt['tools_used'] == 0
        assert receipt['opened_images'] == len(data['images'])
        charged = {r['id'] for r in data['documents']+data['images'] if r['id'] != 'C01'}
        read_exposures += len(charged)
        assert len(charged) == (8 if inp.parent.name.startswith('A') else 4)
        if inp.parent.name.startswith('A'):
            assert data['remaining_budget'] == 22
            for rows in data['remaining_metadata'].values():
                assert not charged & {r['id'] for r in rows}
                assert all(set(r) <= {'id','title','rank','scope_match','question_match','cross_source_match'} for r in rows)
                assert all(r['rank'] <= 36 for r in rows)
    for q in protocol['questions']:
        t = load(OUT/'terminal'/f"{q['qid']}.json")
        path = OUT/'timelines'/f"{q['qid']}.json"
        timeline = load(path) if path.exists() else None
        support = {s: {r['doc_id'] for r in gold[q['qid']] if r['doc_part'] == s} for s in ('text', 'image')}
        support_locations = {}; methods = {}
        for s in support:
            rr = ranks[q['qid']]['text' if s == 'text' else 'image_clip']
            positions = {did: i for i, did in enumerate(rr, 1)}
            bydoc = {r['doc_id']: r for r in timeline[s]} if timeline else {}
            support_locations[s] = [dict(doc_id=did, rank=positions.get(did),
                action=bydoc[did]['action'] if did in bydoc else ('outside_horizon' if positions.get(did,37)>36 else 'initial_failure_no_filter')) for did in sorted(support[s])]
        for method, selection in t['methods'].items():
            covered = True
            for s in support:
                detail = selection['details'][s]; chosen = detail['read_ids']
                assert len(chosen) == len(set(chosen)) == selection['paid_counts'][s]
                assert detail['paid'] == len(chosen)
                if t['checkpoint_paid']:
                    assert set(t['checkpoint_paid'][s]) <= set(chosen)
                if timeline:
                    byid = {r['id']: r for r in timeline[s]}
                    assert all(byid[i]['action'] == 'read' for i in chosen)
                    docs = {byid[i]['doc_id'] for i in chosen}
                    aliases = [r for r in timeline[s] if r['action'] == 'exact_alias' and r['representative'] in chosen]
                    docs |= {r['doc_id'] for r in aliases}
                    assert set(detail['exact_alias_ids']) == {r['id'] for r in aliases}
                else:
                    assert chosen == [('T' if s == 'text' else 'I')+f'{i:02d}' for i in range(1,16)]
                    docs = set(ranks[q['qid']]['text' if s == 'text' else 'image_clip'][:15])
                assert docs == set(selection['selected_doc_ids'][s])
                covered &= support[s] <= docs; source_checks += 1
            assert sum(selection['paid_counts'].values()) <= 30
            assert covered == results[q['qid']]['outcomes'][method]['covered']
            methods[method] = dict(covered=covered, paid_counts=selection['paid_counts'])
        assert methods['candidate_only']['paid_counts'] == methods['static_jump']['paid_counts']
        if t['feedback_stop']:
            assert t['methods']['candidate_stop'] == t['methods']['joint_dynamic']
            assert sum(methods['candidate_stop']['paid_counts'].values()) == 8
        elif t['feedback_valid']:
            assert t['methods']['candidate_stop'] == t['methods']['candidate_only']
        if t['no_feedback_reason'] or t['failure']:
            assert all(v == t['methods']['static_jump'] for v in t['methods'].values())
        order_bounds = None
        if timeline and t['checkpoint_paid']:
            cp = t['checkpoint_paid']; decisions = []
            if t['feedback_valid']:
                decisions = load(OUT/'calls'/f"A{q['index']:02d}F"/'validated.json')['response']['candidate_decisions']
            order_bounds = {
                'initial_order':frozen_order_bound(timeline,cp,[],protocol['config'],support,methods['static_jump']['paid_counts']),
                'feedback_order':frozen_order_bound(timeline,cp,decisions,protocol['config'],support,methods['static_jump']['paid_counts'])}
            # Candidate-only uses the exact per-source prefix in this order.
            assert order_bounds['feedback_order']['fixed_quota_feasible'] == methods['candidate_only']['covered']
        cases.append(dict(index=q['index'], qid=q['qid'], question=q['question'], methods=methods,
            source_quota_changed=methods['candidate_stop']['paid_counts'] != methods['joint_dynamic']['paid_counts'],
            stopped=t['feedback_stop'], no_feedback_reason=t['no_feedback_reason'], failure=t['failure'],
            support_locations=support_locations, oracle=results[q['qid']]['oracle'], frozen_order_bounds=order_bounds))
    all_calls = list((OUT/'calls').glob('*/validated.json'))
    assert len(all_calls) <= 90
    audit = dict(questions=30, inference_seal_and_input_hashes_verified=True,
        independent_source_ledger_checks=source_checks, packet_allowlists_verified=True,
        model_calls=len(all_calls), initial_calls=sum(p.parent.name.startswith('W') for p in all_calls),
        feedback_calls=sum(p.parent.name.startswith('A') for p in all_calls),
        raw_record_exposures_across_all_new_calls=read_exposures,
        raw_read_exposures_note='Repeated records across initial/feedback calls counted here; distinct candidate budget accounting remains per-question irreversible ledger.',
        source_quota_changes=sum(r['source_quota_changed'] for r in cases),
        stops=sum(bool(r['stopped']) for r in cases),
        feedback_order_allocation_opportunities=[r['index'] for r in cases if r['frozen_order_bounds']
            and r['frozen_order_bounds']['feedback_order']['allocation_opportunity'] and not r['no_feedback_reason'] and not r['failure']],
        feedback_order_oracle_feasible=sum(bool(r['frozen_order_bounds'] and r['frozen_order_bounds']['feedback_order']['dynamic_feasible']) for r in cases),
        early_stops_missing_annotation=[r['index'] for r in cases if r['stopped'] and not r['methods']['candidate_stop']['covered']],
        miss_obstacles=dict(Counter(loc['action'] for r in cases if not r['methods']['joint_dynamic']['covered']
            for rows in r['support_locations'].values() for loc in rows if loc['action'] != 'read')),
        cases=cases)
    with (OUT/'completion-audit.json').open('x') as f: json.dump(audit,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='cases'},ensure_ascii=False))


if __name__ == '__main__': main()
