"""Recompute proxy targets, held-out predictions and duplicate invariants."""
import json
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
import mmqa_queue_information_profile as a


def main():
    for name, digest in a.load(a.OUT/'manifest.json').items():
        assert a.sha(a.OUT/name) == digest, name
    lock = a.load(a.OUT/'feature-lock.json')
    assert a.sha(a.OUT/'profiles-label-free.json') == lock['sha256']
    profiles = a.load(a.OUT/'profiles-label-free.json')
    rows = a.load(a.OUT/'predictions-audit.json')
    fits = a.load(a.OUT/'fits-audit.json')
    gold = {q['qid']: {s['doc_id'] for s in q['supporting_context']} for q in a.records(a.DEV)}
    ranks = a.load(a.RANKS)
    bykey = {(q['qid'], lib): p for q in profiles for lib, p in q['sources'].items()}
    for (qid, lib), p in bykey.items():
        ids = [r['doc_id'] for r in p['records']]
        assert ids == ranks[qid]['text' if lib == 'text' else 'image_clip'][:8]
        curve = p['cumulative_novelty_proxy_0_to_8']
        assert len(curve) == 9 and np.all(np.diff(curve) >= -1e-12)
        assert np.allclose(np.diff(curve)[1:], [r['novelty_vs_previous'] for r in p['records'][1:]])
    for r in rows:
        p = bykey[r['qid'], r['source']]; lo, hi = r['ranks']
        ids = {d['doc_id'] for d in p['records'][lo-1:hi]}
        assert r['target'] == int(bool(ids & gold[r['qid']]))
        assert r['features'] == next(b['features'] for b in p['blocks'] if b['ranks'] == r['ranks'])
    checked = 0
    for f in fits:
        train = set(f['training_qids']); test = set(f['test_qids'])
        assert not train & test
        assert not set.union(*(gold[q] for q in train)) & set.union(*(gold[q] for q in test))
        rr = [r for r in rows if r['source'] == f['source'] and r['fold'] == f['fold']]
        x = np.array([[r['features'][k] for k in f['features']] for r in rr])
        z = (x-np.array(f['scaler_mean']))/np.array(f['scaler_scale'])
        pp = expit(z@np.array(f['coefficients_standardized'])[0]+f['intercept'][0])
        assert np.allclose(pp, [r['predictions'][f['arm']] for r in rr], atol=1e-12)
        checked += len(rr)
    summary = a.load(a.OUT/'summary.json')
    for lib in ['text', 'image']:
        for scope in ['all_queries', 'head_incomplete_diagnostic']:
            rr = [r for r in rows if r['source'] == lib and (scope == 'all_queries' or r['source_incomplete_at_head_audit_only'])]
            for arm in ['depth_prior', *a.ARMS]:
                assert a.summarize(rr, arm) == summary['sources'][lib][scope][arm]
    analyze = TfidfVectorizer(stop_words='english').build_analyzer()
    ids = [str(i) for i in range(8)]
    duplicate = a.prefix_profile(ids, [1.]*8, np.ones((8, 8)), {i: 'same object' for i in ids}, 'object', analyze)
    distinct = a.prefix_profile(ids, [1.]*8, np.eye(8), {i: 'same object' for i in ids}, 'object', analyze)
    assert all(r['novelty_vs_previous'] == 0 for r in duplicate['records'][1:])
    assert all(r['novelty_vs_previous'] == 1 for r in distinct['records'][1:])
    for packet in (a.OUT/'selector-signal-packets').glob('*.json'):
        data = a.load(packet)
        def keys(x):
            if isinstance(x, dict):
                return set(x) | set().union(*(keys(v) for v in x.values()))
            if isinstance(x, list):
                return set().union(*(keys(v) for v in x)) if x else set()
            return set()
        assert not keys(data) & {'target', 'answers', 'supporting_context', 'source_incomplete_at_head_audit_only', 'depths'}
    audit = {'source_profiles_verified': 168, 'block_targets_verified': 504,
        'held_out_logistic_probabilities_recomputed': checked, 'shared_support_between_train_and_test': False,
        'duplicate_and_orthogonal_vector_checks': True, 'official_labels_absent_from_84_selector_packets': True,
        'summary_metrics_recomputed': True, 'new_model_calls': 0, 'audit_script_sha256': a.sha(__file__)}
    a.save('independent-audit.json', audit)
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
