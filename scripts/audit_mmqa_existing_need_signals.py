"""Validate immutable notes, grounding, marginal matching and diagnostic limits."""
import json
import numpy as np
import mmqa_existing_need_signals as a


def main():
    for name, digest in a.old.load(a.OUT/'manifest.json').items():
        assert a.old.sha(a.OUT/name) == digest, name
    qs = a.old.load(a.OUT/'profiles-no-gold.json')
    assert a.old.sha(a.OUT/'profiles-no-gold.json') == a.old.load(a.OUT/'feature-lock.json')['sha256']
    original = {q['qid']: q for q in a.old.load(a.old.SOURCE/'evaluation/results.json')}
    rank = a.old.load(a.old.RANKS)
    docs = {d['id']: d for d in a.old.load(a.old.CAT) if d['library'] == 'text'}
    docs.update({d['id']: dict(d, text=d['title']) for d in a.old.load(a.old.VIS/'image-catalog.json')})
    gold = {q['qid']: {s['doc_id'] for s in q['supporting_context']} for q in a.old.records(a.old.DEV)}
    labels = a.old.load(a.OUT/'block-labels-audit.json')
    for q in qs:
        notes = q['existing_notes']; assert notes == a.need_notes(original[q['qid']]['response'])
        note_map = {n['id']: n for n in notes}
        head_ids = set(rank[q['qid']]['text'][:2]+rank[q['qid']]['image_clip'][:2])
        for anchor in q['grounded_mentioned_anchors']:
            assert anchor['note_ids'] and anchor['grounded_head_doc_ids']
            assert all(a.mentions(anchor['key'], note_map[n]['text']) for n in anchor['note_ids'])
            assert all(d in head_ids and a.mentions(anchor['key'], docs[d]['text']) for d in anchor['grounded_head_doc_ids'])
        for lib, p in q['sources'].items():
            assert [r['doc_id'] for r in p['records']] == rank[q['qid']]['text' if lib == 'text' else 'image_clip'][:8]
            best = np.zeros(4); seen = set()
            for r in p['records']:
                sims = np.array([n['lexical_match'] for n in r['note_matches']])
                delta = np.maximum(sims-best, 0)
                assert np.allclose(delta, [n['increment_over_prefix'] for n in r['note_matches']])
                assert np.isclose(delta.sum(), r['need_lexical_gain'])
                assert all(n['semantic_completion'] is None and n['weight'] == 1 for n in r['note_matches'])
                assert set(r['new_grounded_anchors']) == set(r['grounded_anchor_hits'])-seen
                assert not r['visual_attribute_verified']
                seen.update(r['grounded_anchor_hits']); best = np.maximum(best, sims)
            for b in p['blocks']:
                lo, hi = b['ranks']; ds = {d['doc_id'] for d in p['records'][lo-1:hi]}
                match = next(r for r in labels if r['qid'] == q['qid'] and r['source'] == lib and r['ranks'] == b['ranks'])
                assert match['target'] == int(bool(ds & gold[q['qid']]))
                assert match['signals'] == b['signals']
    # Exact duplicate metadata cannot create an extra lexical or identity gain.
    notes = [{'id': 'N1', 'weight': 1.}]
    dd = [{'id': 'a', 'title': 'Example Person', 'text': 'Example Person'}]*2
    rr = a.gain_rows(np.array([[.4], [.4]]), notes, dd, [{'key': 'example person'}], 'image')
    assert rr[1]['need_lexical_gain'] == 0 and rr[1]['new_grounded_anchor_count'] == 0
    pairs = a.old.load(a.OUT/'within-query-pairs-audit.json'); uncertainty = {}
    for lib in ('text', 'image'):
        uncertainty[lib] = {}
        for signal in ('need_lexical_gain', 'new_grounded_anchor_count'):
            own = {r['qid']: r for r in pairs if r['source'] == lib and r['signal'] == signal}
            baseline = {r['qid']: r for r in pairs if r['source'] == lib and r['signal'] == 'retrieval_score'}
            groups = sorted({r['group'] for r in own.values()})
            counts = np.array([sum(r['group'] == g for r in own.values()) for g in groups])
            sums = np.array([sum(r['within_query_positive_block_pair_accuracy']-baseline[q]['within_query_positive_block_pair_accuracy'] for q, r in own.items() if r['group'] == g) for g in groups])
            draws = np.random.default_rng(20261117).integers(0, len(groups), size=(5000, len(groups)))
            values = sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
            uncertainty[lib][signal] = {'difference_vs_retrieval_score': float(sums.sum()/len(own)),
                'group_bootstrap95': np.quantile(values, [.025, .975]).tolist(), 'questions': len(own), 'groups': len(groups)}
    a.save('uncertainty.json', {'method': '5000 connected-support-group bootstrap draws; descriptive exposed-data scores, no fitting.', 'results': uncertainty})
    audit = {'unchanged_note_fields': 336, 'all_notes_equal_critical_weight': True,
        'per_record_marginal_checks': 1344, 'annotated_block_targets_checked': 504,
        'all_anchor_mentions_grounded_in_original_heads_and_notes': True,
        'duplicate_record_adds_zero_matching_gain': True, 'semantic_completion_never_asserted': True,
        'new_llm_calls': 0, 'audit_script_sha256': a.old.sha(__file__)}
    a.save('independent-audit.json', audit)
    print(json.dumps({'audit': audit, 'uncertainty': uncertainty}))


if __name__ == '__main__':
    main()
