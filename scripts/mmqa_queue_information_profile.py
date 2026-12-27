"""Cheap per-prefix information proxies for a future LLM budget selector.

No inference, reranking, quota selection, or claims of Shannon information gain.
Freeze label-free profiles before accessing gold for grouped diagnostics.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, '/private/tmp/activerank-three-state-deps')
sys.path.insert(0, '/private/tmp/activerank-mmqa-v16-deps')
from herb_fusion_v14 import BM25
from inspect_mmqa_library_structure import records, DEV, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/mmqa-queue-information-20261117'
SOURCE = ROOT/'outputs/mmqa-text-image-budget-20261117'
GAPS = ROOT/'outputs/mmqa-image-score-gaps-20261117'
CAT = ROOT/'outputs/mmqa-need-guided-20261117/catalog.json'
VIS = ROOT/'outputs/mmqa-visual-quota-retrieval-20261117'
RANKS = ROOT/'outputs/mmqa-allocation-suitability-20261117/rankings.json'
BASE = ['block_34', 'block_56', 'block_78', 'score_mean', 'score_max', 'score_drop_from_head']
EXTRA = ['sequential_novelty_mean', 'head_novelty_mean', 'title_new_fraction_mean', 'title_query_overlap_mean']
ARMS = {'rank_and_score': BASE, 'rank_score_and_novelty': BASE+EXTRA}


def load(p):
    return json.loads(Path(p).read_text())


def save(name, obj):
    p = OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def prefix_profile(ids, scores, sim, titles, query, analyze):
    """Features depend only on raw index data and the original query."""
    qtokens = set(analyze(query)); seen = set(); rows = []
    for i, doc in enumerate(ids):
        ts = set(analyze(titles[doc])); fresh = ts-seen
        # First-record novelty is undefined, rather than an invented unit gain.
        novelty = None if i == 0 else float(1-np.clip(sim[i, :i].max(), -1, 1))
        row = {'rank': i+1, 'doc_id': doc, 'query_score': float(scores[i]),
               'novelty_vs_previous': novelty,
               'novelty_vs_head2': None if i < 2 else float(1-np.clip(sim[i, :2].max(), -1, 1)),
               'title_new_fraction': len(fresh)/max(1, len(ts)),
               'title_query_overlap': len(ts & qtokens)/max(1, len(qtokens))}
        rows.append(row); seen.update(ts)
    blocks = []
    for lo, hi in [(2, 4), (4, 6), (6, 8)]:
        rr = rows[lo:hi]
        f = {f'block_{a}{b}': float((a, b) == (lo+1, hi)) for a, b in [(3, 4), (5, 6), (7, 8)]}
        f.update(score_mean=float(np.mean(scores[lo:hi])), score_max=float(max(scores[lo:hi])),
                 score_drop_from_head=float(scores[0]-max(scores[lo:hi])),
                 sequential_novelty_mean=float(np.mean([r['novelty_vs_previous'] for r in rr])),
                 head_novelty_mean=float(np.mean([r['novelty_vs_head2'] for r in rr])),
                 title_new_fraction_mean=float(np.mean([r['title_new_fraction'] for r in rr])),
                 title_query_overlap_mean=float(np.mean([r['title_query_overlap'] for r in rr])))
        blocks.append({'ranks': [lo+1, hi], 'additional_records': 2, 'features': f})
    assert all(0 <= r['novelty_vs_previous'] <= 2 for r in rows[1:])
    assert all(r['novelty_vs_previous'] <= r['novelty_vs_head2']+1e-9 for r in rows[2:])
    return {'records': rows, 'blocks': blocks,
            'cumulative_novelty_proxy_0_to_8': [0., 0.]+np.cumsum([r['novelty_vs_previous'] for r in rows[1:]]).tolist()}


def extract(questions):
    texts = [r for r in load(CAT) if r['library'] == 'text']
    vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)
    x = vectorizer.fit_transform([r['text'] for r in texts])
    analyze = vectorizer.build_analyzer(); ti = {r['id']: i for i, r in enumerate(texts)}
    titles = {r['id']: r['title'] for r in texts+load(VIS/'image-catalog.json')}
    bm25 = BM25(texts); ranks = load(RANKS)
    image = {r['qid']: r for r in load(GAPS/'features-label-free.json')}
    save('text-index-metadata.json', {'records': len(texts), 'vocabulary_size': len(vectorizer.vocabulary_),
         'vocabulary_idf': {k: float(vectorizer.idf_[v]) for k, v in sorted(vectorizer.vocabulary_.items())},
         'representation': 'L2 normalized TF-IDF of existing full text, sklearn English stopwords, sublinear_tf=True. Unsupervised whole-corpus fit.'})
    profiles = []
    for q in questions:
        qid = q['qid']; scores = bm25.scores(q['question'])
        assert sorted(bm25.ids, key=lambda d: (-scores.get(d, 0), d)) == ranks[qid]['text']
        ds = ranks[qid]['text'][:8]; v = x[[ti[d] for d in ds]]
        text = prefix_profile(ds, [scores.get(d, 0) for d in ds], (v@v.T).toarray(), titles, q['question'], analyze)
        ir = image[qid]; ds = [r['doc_id'] for r in ir['top8']]
        assert ds == ranks[qid]['image_clip'][:8]
        im = prefix_profile(ds, [r['query_score'] for r in ir['top8']], np.array(ir['pairwise_image_cosines']), titles, q['question'], analyze)
        profiles.append({'qid': qid, 'question': q['question'], 'sources': {'text': text, 'image': im}})
    return profiles


def summarize(rows, arm):
    y = np.array([r['target'] for r in rows]); p = np.array([r['predictions'][arm] for r in rows])
    return {'blocks': len(rows), 'queries': len({r['qid'] for r in rows}), 'positive_blocks': int(y.sum()),
            'brier': float(np.mean((p-y)**2)), 'auc': float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
            'mean_probability': float(p.mean()), 'observed_rate': float(y.mean())}


def evaluate(profiles, source):
    # Only now load annotation labels, after feature file hashes have been frozen.
    gold = {q['qid']: {s['doc_id'] for s in q['supporting_context']} for q in records(DEV)}
    metadata = {r['qid']: r for r in source}; rows = []
    for q in profiles:
        meta = metadata[q['qid']]
        for lib, profile in q['sources'].items():
            depth = meta['depths'][0 if lib == 'text' else 1]
            for b in profile['blocks']:
                lo, hi = b['ranks']; ds = [r['doc_id'] for r in profile['records'][lo-1:hi]]
                rows.append({'qid': q['qid'], 'group': meta['group'], 'fold': meta['fold'], 'source': lib,
                    'ranks': b['ranks'], 'features': b['features'], 'target': int(bool(set(ds) & gold[q['qid']])),
                    'source_incomplete_at_head_audit_only': depth > 2, 'predictions': {}})
    fits = []
    for lib in ['text', 'image']:
        for fold in range(5):
            train = [r for r in rows if r['source'] == lib and r['fold'] != fold]
            test = [r for r in rows if r['source'] == lib and r['fold'] == fold]
            train_ids = {r['qid'] for r in train}; test_ids = {r['qid'] for r in test}
            assert not set.union(*(gold[q] for q in train_ids)) & set.union(*(gold[q] for q in test_ids))
            for r in test:
                same = [t for t in train if t['ranks'] == r['ranks']]
                r['predictions']['depth_prior'] = (sum(t['target'] for t in same)+.5)/(len(same)+1)
            for arm, names in ARMS.items():
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, random_state=0))
                model.fit([[r['features'][n] for n in names] for r in train], [r['target'] for r in train])
                pp = model.predict_proba([[r['features'][n] for n in names] for r in test])[:, 1]
                for r, p in zip(test, pp):
                    r['predictions'][arm] = float(p)
                fits.append({'source': lib, 'fold': fold, 'arm': arm, 'features': names,
                    'training_qids': sorted(train_ids), 'test_qids': sorted(test_ids),
                    'coefficients_standardized': model[-1].coef_.tolist(), 'intercept': model[-1].intercept_.tolist(),
                    'scaler_mean': model[0].mean_.tolist(), 'scaler_scale': model[0].scale_.tolist()})
    summary = {'queries': len(profiles), 'new_llm_calls': 0, 'rankings_or_quotas_changed': False, 'sources': {}}
    for lib in ['text', 'image']:
        rr = [r for r in rows if r['source'] == lib]
        summary['sources'][lib] = {}
        for scope in ['all_queries', 'head_incomplete_diagnostic']:
            ss = rr if scope == 'all_queries' else [r for r in rr if r['source_incomplete_at_head_audit_only']]
            result = {arm: summarize(ss, arm) for arm in ['depth_prior', *ARMS]}
            groups = sorted({r['group'] for r in ss}); counts = np.array([sum(r['group'] == g for r in ss) for g in groups])
            diffs = np.array([sum((r['predictions']['rank_score_and_novelty']-r['target'])**2-
                                 (r['predictions']['rank_and_score']-r['target'])**2 for r in ss if r['group'] == g) for g in groups])
            rng = np.random.default_rng(20261117); draws = rng.integers(0, len(groups), size=(5000, len(groups)))
            delta = diffs[draws].sum(axis=1)/counts[draws].sum(axis=1)
            result['novelty_minus_score_brier'] = {'difference': float(diffs.sum()/len(ss)),
                'group_bootstrap95': np.quantile(delta, [.025, .975]).tolist(), 'negative_is_better': True}
            summary['sources'][lib][scope] = result
    save('fits-audit.json', fits); save('predictions-audit.json', rows); save('summary.json', summary)
    # These are diagnostic out-of-fold probabilities, NOT deployable trained weights.
    for q in profiles:
        packet = {'question': q['question'], 'sources': q['sources'],
            'units': 'Within-source novelty proxies and retrieval scores, not entropy bits, utility or calibrated cross-modal weights.',
            'boundary': 'Tail numerical features use cached index representations of ranks1-8. No tail pixels or full texts are sent to an LLM in this file.',
            'probabilities': [{ 'source': r['source'], 'ranks': r['ranks'], 'p_any_annotated_support_diagnostic_oof': r['predictions']} for r in rows if r['qid'] == q['qid']],
            'warning': 'Probabilities are exploratory grouped out-of-fold estimates on exposed dev data. They predict annotation occurrence, not answer improvement. No final quota is prescribed.'}
        save('selector-signal-packets/'+q['qid']+'.json', packet)
    return rows, summary


def main():
    assert not OUT.exists()
    for root in [SOURCE, GAPS]:
        for name, digest in load(root/'delivery-manifest.json').items():
            assert sha(root/name) == digest, (root, name)
    save('protocol.json', {
        'scope': 'All84 existing native text+image questions; label-free ordinary-index profiles plus grouped proxy prediction diagnostics. No LLM calls or new budget policy.',
        'predeclared_features': {'rank_and_score': BASE, 'additional': EXTRA},
        'novelty': '1-max cosine similarity to preceding records; text uses cached corpus TF-IDF, image uses frozen CLIP vectors. Head-relative novelty uses only ranks1-2. Prefix sums are descriptive proxies, not additive answer information.',
        'metadata': 'Literal title-token novelty and original-query overlap; no named-entity extractor, image captioner, attribute recognition, or LLM-inferred bridge. Title diversity is not semantic entity diversity.',
        'target': 'At least one official supporting document in next2 ranks:3-4,5-6,7-8. This is an annotation-based task-relevance proxy, NOT information gain or actual reader utility.',
        'diagnostic_models': 'Per source: existing5 connected-support-group folds; block Jeffreys prior; StandardScaler+L2 logistic C1 fixed, no tuning. All three blocks stay with their query. No LLM outputs enter training.',
        'primary': 'All84 questions per source; paired Brier difference with/without novelty. Secondary diagnostic subset true source depth>2, never used as a feature or prediction-time condition.',
        'uncertainty': '5000 connected-document-group bootstrap draws of fixed held-out losses; not a refit bootstrap or fresh confirmatory test.',
        'boundary': 'Offline text/image representations and title tokens; cheap query-time scores and prefix aggregation. These access tail index metadata beyond first2 previews. Do not charge as free total compute or claim head-only information equivalence.',
        'interpretation_gate': 'Do not tune weights to the baseball rank5 example or select best features after inspection. No downstream answer gain claim without a later frozen LLM selector comparison.',
        'inputs': {str(p): sha(p) for p in [CAT, RANKS, VIS/'image-catalog.json', GAPS/'features-label-free.json', SOURCE/'evaluation/results.json', DEV, Path(__file__)]}})
    raw = load(SOURCE/'evaluation/results.json')
    questions = [{'qid': r['qid'], 'question': r['question']} for r in raw]
    t = time.perf_counter(); profiles = extract(questions)
    save('profiles-label-free.json', profiles)
    save('feature-lock.json', {'sha256': sha(OUT/'profiles-label-free.json'), 'queries': len(profiles),
        'source_profiles': 2*len(profiles), 'record_features': 16*len(profiles), 'block_features': 6*len(profiles),
        'text_index_and_all_query_feature_wall_seconds': time.perf_counter()-t})
    rows, summary = evaluate(profiles, raw)
    assert len(profiles) == 84 and len(rows) == 504
    save('manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
