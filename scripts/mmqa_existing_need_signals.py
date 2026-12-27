"""Reuse frozen LLM need notes; expose ordinary matching signals, not new needs."""
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import mmqa_queue_information_profile as old

ROOT = old.ROOT
OUT = ROOT/'outputs/mmqa-existing-need-signals-20261117'
FIELDS = ('required_information', 'missing_information')
SIGNALS = ('retrieval_score', 'generic_novelty', 'need_lexical_gain', 'new_grounded_anchor_count')


def save(name, value):
    p = OUT/name; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')


def normalized(s):
    return ' '.join(re.findall(r'\w+', s.casefold()))


def mentions(phrase, text):
    return bool(phrase) and ' '+phrase+' ' in ' '+normalized(text)+' '


def need_notes(response):
    return [{'id': f'{lib}.{field}', 'source_annotation': lib, 'field': field,
             'text': response['sources'][lib][field], 'critical': True, 'weight': 1.0}
            for lib in ('text', 'image') for field in FIELDS]


def grounded_anchors(notes, titles, heads):
    result = []
    for key, title in sorted(titles.items()):
        refs = [n['id'] for n in notes if mentions(key, n['text'])]
        evidence = [h['doc_id'] for h in heads if mentions(key, h['text'])]
        if refs and evidence:
            result.append({'key': key, 'title': title, 'note_ids': refs, 'grounded_head_doc_ids': evidence,
                'status': 'Mentioned in an existing need note and a raw head record; relation/polarity unresolved.'})
    return result


def gain_rows(scores, notes, docs, anchors, lib):
    best = np.zeros(len(notes)); seen = set(); rows = []
    for i, d in enumerate(docs):
        current = scores[i]; delta = np.maximum(current-best, 0)
        hits = [a for a in anchors if (normalized(d['title']) == a['key'] if lib == 'image' else mentions(a['key'], d['text']))]
        fresh = [a for a in hits if a['key'] not in seen]
        rows.append({'rank': i+1, 'doc_id': d['id'],
            'note_matches': [{'note_id': n['id'], 'lexical_match': float(current[j]),
                'increment_over_prefix': float(delta[j]), 'weight': n['weight'],
                'semantic_completion': None} for j, n in enumerate(notes)],
            'need_lexical_gain': float(sum(n['weight']*delta[j] for j, n in enumerate(notes))),
            'grounded_anchor_hits': [a['key'] for a in hits], 'new_grounded_anchors': [a['key'] for a in fresh],
            'new_grounded_anchor_count': len(fresh), 'visual_attribute_verified': False})
        best = np.maximum(best, current); seen.update(a['key'] for a in hits)
    return rows


def build(source):
    texts = [d for d in old.load(old.CAT) if d['library'] == 'text']
    images = old.load(old.VIS/'image-catalog.json')
    documents = texts+[dict(d, text=d['title']) for d in images]
    byid = {d['id']: d for d in documents}; index = {d['id']: i for i, d in enumerate(documents)}
    titles = {normalized(d['title']): d['title'] for d in documents}
    vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)
    matrix = vectorizer.fit_transform([d['text'] for d in documents])
    ranks = old.load(old.RANKS)
    prior = {q['qid']: q for q in old.load(old.OUT/'profiles-label-free.json')}
    profiles = []
    for q in source:
        qid = q['qid']; rank = ranks[qid]; notes = need_notes(q['response'])
        heads = [{'doc_id': d, 'text': byid[d]['text']} for d in rank['text'][:2]+rank['image_clip'][:2]]
        anchors = grounded_anchors(notes, titles, heads)
        note_vectors = vectorizer.transform([n['text'] for n in notes])
        profile = {'qid': qid, 'question': q['question'], 'existing_notes': notes,
            'grounded_mentioned_anchors': anchors, 'sources': {}}
        for lib in ('text', 'image'):
            ids = rank['text' if lib == 'text' else 'image_clip'][:8]
            sims = (matrix[[index[d] for d in ids]]@note_vectors.T).toarray()
            rr = gain_rows(sims, notes, [byid[d] for d in ids], anchors, lib)
            blocks = []
            for lo, hi in [(2, 4), (4, 6), (6, 8)]:
                prev = prior[qid]['sources'][lib]['records'][lo:hi]
                blocks.append({'ranks': [lo+1, hi], 'additional_records': 2,
                    'signals': {'retrieval_score': max(r['query_score'] for r in prev),
                        'generic_novelty': float(np.mean([r['novelty_vs_previous'] for r in prev])),
                        'need_lexical_gain': sum(r['need_lexical_gain'] for r in rr[lo:hi]),
                        'new_grounded_anchor_count': sum(r['new_grounded_anchor_count'] for r in rr[lo:hi])},
                    'note_increment_vector': {n['id']: sum(r['note_matches'][j]['increment_over_prefix'] for r in rr[lo:hi]) for j, n in enumerate(notes)},
                    'new_grounded_anchors': sorted({s for r in rr[lo:hi] for s in r['new_grounded_anchors']})})
            profile['sources'][lib] = {'records': rr, 'blocks': blocks}
        profiles.append(profile)
    return profiles


def evaluate(profiles, source):
    gold = {q['qid']: {s['doc_id'] for s in q['supporting_context']} for q in old.records(old.DEV)}
    meta = {q['qid']: q for q in source}; rows = []; pairs = []
    for q in profiles:
        for lib, p in q['sources'].items():
            local = []
            for b in p['blocks']:
                lo, hi = b['ranks']; ds = {r['doc_id'] for r in p['records'][lo-1:hi]}
                r = {'qid': q['qid'], 'group': meta[q['qid']]['group'], 'source': lib,
                     'ranks': b['ranks'], 'signals': b['signals'], 'target': int(bool(ds & gold[q['qid']]))}
                rows.append(r); local.append(r)
            pos = [r for r in local if r['target']]; neg = [r for r in local if not r['target']]
            if pos and neg:
                for signal in SIGNALS:
                    values = [float(a['signals'][signal] > b['signals'][signal])+0.5*float(a['signals'][signal] == b['signals'][signal]) for a in pos for b in neg]
                    pairs.append({'qid': q['qid'], 'group': meta[q['qid']]['group'], 'source': lib,
                        'signal': signal, 'within_query_positive_block_pair_accuracy': float(np.mean(values))})
    summary = {'queries': 84, 'new_llm_calls': 0, 'new_notes': 0, 'sources': {}, 'weights_fitted': False,
        'diagnostic': 'Within-query positive-versus-negative tail block concordance;1 correct,0.5 tie. Not deployment ranking, calibrated probabilities, or answer accuracy.'}
    for lib in ('text', 'image'):
        rr = [r for r in rows if r['source'] == lib]; pp = [r for r in pairs if r['source'] == lib]
        flagged = [r for r in rr if r['signals']['new_grounded_anchor_count'] > 0]
        positive = [r for r in rr if r['target']]
        ss = {'all_blocks': len(rr), 'positive_blocks': len(positive),
            'anchor_flagged_blocks': len(flagged), 'anchor_flagged_positive_blocks': sum(r['target'] for r in flagged),
            'positive_blocks_without_anchor_flag': sum(r['signals']['new_grounded_anchor_count'] == 0 for r in positive),
            'discriminative_queries': len({r['qid'] for r in pp}), 'signals': {}}
        for signal in SIGNALS:
            xx = [r for r in pp if r['signal'] == signal]
            ss['signals'][signal] = float(np.mean([r['within_query_positive_block_pair_accuracy'] for r in xx])) if xx else None
        summary['sources'][lib] = ss
    save('block-labels-audit.json', rows); save('within-query-pairs-audit.json', pairs); save('summary.json', summary)
    return summary


def main():
    assert not OUT.exists()
    for root in (old.OUT, old.SOURCE):
        for name, digest in old.load(root/'delivery-manifest.json').items():
            assert old.sha(root/name) == digest, name
    save('protocol.json', {
        'population': 'All84 exposed native text+image dev questions. No fresh evaluation claim.',
        'notes': 'Copy exactly existing required_information and missing_information from both sources, four fields per query. All are critical, weight1; no rewrite, splitting, expansion, new LLM calls, or labels.',
        'established_information': 'Not a new need; existing head documents ground matching names. All four needs may match either source, preserving cross-source evidence opportunity.',
        'offline': 'Ordinary TF-IDF full text plus image title metadata; whole-corpus unsupervised fit. Existing image vectors remain a generic novelty comparator. No visual attribute extractor.',
        'query_time': 'Transform existing notes into TF-IDF; prefix max-similarity differences per note. Exact normalized corpus titles mentioned in a note AND in raw top2 text or top2 image titles are grounded anchor candidates. Image hits require exact normalized title; text hits require a whole phrase.',
        'anchor_caution': 'Mention grounding does not establish positive relation or identity coreference. Negated and ambiguous mentions may survive; no claim that all flags are correct targets. Single-word titles are retained, potentially noisy.',
        'critical_weighting': 'All note slots carry equal weight1. Retain a critical-signal vector separately from generic novelty; no arbitrary numeric tradeoff or fitted fusion weight. Duplicate note meanings may overlap; this is lexical proxy coverage, not number of distinct facts.',
        'coverage': 'Per-source prefix matching state; image title hits cannot verify hands/hair/attributes. semantic_completion remains null. Observed preview facts do not become reader evidence unless retained; no final reader context is constructed here.',
        'evaluation': 'No training or tuning. Primary within-query positive/negative block concordance for ranks3-4,5-6,7-8 with tie0.5; all blocks retained for counts. Gold annotation occurrence is a proxy, not actual need fulfillment.',
        'prior_leakage': 'Existing LLM notes were produced with statistical priors trained on other folds. Do not fit models across these cached notes; no new predictor is trained here. Descriptive diagnostics remain on previously exposed data.',
        'boundary': 'Uses cached tail text/index metadata through8, not just visual top2. Representation costs and previous LLM-note generation are not free. No quota or rank changes.',
        'inputs': {str(p): old.sha(p) for p in [Path(__file__), old.SOURCE/'evaluation/results.json', old.OUT/'profiles-label-free.json', old.CAT, old.VIS/'image-catalog.json', old.RANKS, old.DEV]}})
    source = old.load(old.SOURCE/'evaluation/results.json')
    profiles = build(source)
    save('profiles-no-gold.json', profiles)
    save('feature-lock.json', {'sha256': old.sha(OUT/'profiles-no-gold.json'), 'queries': len(profiles), 'unchanged_note_fields': 4*len(profiles)})
    for q in profiles:
        save('selector-signal-packets/'+q['qid']+'.json', {**q,
            'instructions': 'Existing notes are all critical. Matching is tentative, not semantic completion. Give need-directed signals priority over generic diversity when judging budgets; no numeric tradeoff supplied. Preserve uncertainty about unseen visual attributes.'})
    summary = evaluate(profiles, source)
    save('manifest.json', {str(p.relative_to(OUT)): old.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
