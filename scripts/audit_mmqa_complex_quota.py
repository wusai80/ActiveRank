"""Offline complexity and quota-headroom audit; labels never affect retrieval."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from inspect_mmqa_library_structure import records, DEV, sha
from herb_fusion_v14 import BM25
from mmqa_need_guided import save, search, fuse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-complex-quota-audit-20261117'
CATALOG = ROOT / 'outputs/mmqa-need-guided-20261117/catalog.json'
PRIOR = ROOT / 'outputs/mmqa-quota-preview-20261117/protocol.json'
SEED = 'complex-quota-audit-v1-20261117'


def main():
    assert not OUT.exists()
    protocol = {
        'population': 'All2441 official dev questions inventoried; rank all411 annotated table+text questions in existing2522-record native table/text corpus.',
        'complexity': 'At least3 distinct annotated supporting records OR a Compare/Intersect operator in official question type. Structural proxy, not verified reader difficulty.',
        'retrievers': ['unchanged original-query BM25', 'existing ordinary entity-link expansion: top2 original tables -> linked text entities; original-question BM25 orders linked list; RRF with original text top30; no table rerank'],
        'budgets': {'primary': 4, 'prespecified_sensitivity': 8},
        'headroom': 'All annotated supports obtainable from prefixes whose summed depths<=K, while equal K/2 per library fails. Label-based diagnostic, not an unbiased deployment sample.',
        'ranking_gold_separation': 'Construct both lists from question and static catalog only, then read supporting IDs for offline assessment. No answers or intermediate-answer values exported or used.',
        'exclusion': 'Exclude previous six questions from selected new diagnostic packets; global historical exposure is not certified.',
        'selection': 'Up to8 complex/headroom primary-K4 questions per retrieval arm, sorted by support count descending then Compare/Intersect before Compose then SHA256(seed+qid). Also export up to8 complex retrieval-failure controls per arm using same order.',
        'shortlist_caveat': 'Support labels used for challenge selection only; never passed to allocator/reader. No model-success-based selection.',
        'model_calls': 0,
        'source_sha256': {str(p): sha(p) for p in [DEV, CATALOG, PRIOR, Path(__file__)]},
    }
    save(OUT / 'protocol.json', protocol)
    catalog = json.loads(CATALOG.read_text())
    byid = {d['id']: d for d in catalog}
    indexes = {k: BM25([d for d in catalog if d['library'] == k]) for k in ('table', 'text')}
    all_queries = list(records(DEV))
    inventory = Counter()
    for q in all_queries:
        support = {(s['doc_part'], s['doc_id']) for s in q['supporting_context']}
        inventory[('+'.join(sorted({m for m, _ in support})), len(support))] += 1
    questions = [q for q in all_queries if {s['doc_part'] for s in q['supporting_context']} == {'table', 'text'}]
    ranked, report = {}, []
    excluded = {q['qid'] for q in json.loads(PRIOR.read_text())['questions']}
    for ix, q in enumerate(questions):
        original = {k: search(indexes[k], q['question']) for k in ('table', 'text')}
        linked_keys = {key for r in original['table'][:2] for key in byid[r['doc_id']]['linked_entities']}
        scores = indexes['text'].scores(q['question'])
        linked_ids = [d for d in indexes['text'].ids if byid[d]['entity_key'] in linked_keys]
        linked_list = [{'doc_id': d, 'score': scores.get(d, 0)} for d in sorted(linked_ids, key=lambda d: (-scores.get(d, 0), d))[:30]]
        views = {'bm25': original, 'entity_link': {'table': original['table'], 'text': fuse([original['text'], linked_list])}}
        ranked[q['qid']] = views
        # Support labels are consulted only after both rankings have been built.
        support = {(s['doc_part'], s['doc_id']) for s in q['supporting_context']}
        typ = q['metadata']['type']
        op = 'Compare' in typ or 'Intersect' in typ
        row = {'qid': q['qid'], 'question': q['question'], 'type': typ, 'support_count': len(support),
               'support_counts_by_library': dict(Counter(k for k, _ in support)),
               'complex': len(support) >= 3 or op, 'compare_or_intersect': op,
               'previous_six': q['qid'] in excluded, 'views': {}}
        for name, lists in views.items():
            positions = {k: {r['doc_id']: i+1 for i, r in enumerate(lists[k])} for k in lists}
            ranks = [{'library': k, 'doc_id': d, 'rank': positions[k].get(d), 'title': byid[d]['title']} for k,d in sorted(support)]
            reachable = all(r['rank'] is not None for r in ranks)
            minimum = {k: max((r['rank'] or 10**9 for r in ranks if r['library'] == k), default=0) for k in lists}
            budgets = {}
            for budget in (4, 8):
                feasible = reachable and sum(minimum.values()) <= budget
                uniform = reachable and all(d <= budget//2 for d in minimum.values())
                budgets[str(budget)] = {'prefix_feasible': feasible, 'uniform_all_support': uniform, 'quota_headroom': feasible and not uniform}
            row['views'][name] = {'support_positions': ranks, 'min_prefix_depths': minimum if reachable else None, 'budget_audit': budgets}
        report.append(row)
        if (ix+1) % 100 == 0:
            print(json.dumps({'ranked': ix+1, 'total': len(questions)}), flush=True)
    save(OUT / 'rankings.json', ranked)
    save(OUT / 'audit-records.json', report)
    summary = {'all_dev_questions': len(all_queries), 'support_structure': [dict(libraries=k[0], support_records=k[1], queries=v) for k,v in sorted(inventory.items())],
               'table_text_questions': len(report), 'complex_table_text_questions': sum(r['complex'] for r in report),
               'three_or_more_support_table_text': sum(r['support_count'] >= 3 for r in report), 'retrieval_views': {}}
    selections = {}
    def order(r):
        return (-r['support_count'], -int(r['compare_or_intersect']), hashlib.sha256((SEED+r['qid']).encode()).hexdigest())
    for view in ('bm25', 'entity_link'):
        stats = {}
        for budget in ('4', '8'):
            stats[budget] = {}
            for group, rs in [('all', report), ('complex', [r for r in report if r['complex']])]:
                stats[budget][group] = {'n': len(rs), **{field: sum(r['views'][view]['budget_audit'][budget][field] for r in rs) for field in ('prefix_feasible', 'uniform_all_support', 'quota_headroom')}}
        summary['retrieval_views'][view] = stats
        eligible = [r for r in report if r['complex'] and not r['previous_six']]
        opportunities = sorted([r for r in eligible if r['views'][view]['budget_audit']['4']['quota_headroom']], key=order)[:8]
        failures = sorted([r for r in eligible if not r['views'][view]['budget_audit']['4']['prefix_feasible']], key=order)[:8]
        selections[view] = {'opportunities': opportunities, 'retrieval_failure_controls': failures}
        # This packet deliberately excludes support IDs, ranks, answers, and complexity labels.
        save(OUT / (view+'-question-packet.json'), [{'qid': r['qid'], 'question': r['question']} for r in opportunities])
    save(OUT / 'diagnostic-shortlist-audit-only.json', selections)
    save(OUT / 'summary.json', summary)
    save(OUT / 'manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
