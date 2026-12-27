"""Recompute frozen query fusion and diagnose query-versus-need vote inflation."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.need_query_retrieval import fuse_rankings

PARENT = ROOT/'outputs/mmqa-need-query-pipeline-b8-20261118'
ORIGINAL = ROOT/'outputs/mmqa-allocation-suitability-20261117/rankings.json'
OUT = ROOT/'outputs/mmqa-query-fusion-audit-20261119'


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, obj):
    p = OUT/name
    assert not p.exists()
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def group_max(rows, queries, fallback):
    """Diagnostic only: same exact need-ID set gets at most one vote per doc."""
    groups = defaultdict(dict)
    for row, query in zip(rows, queries):
        group = tuple(sorted(query['need_ids']))
        for i, doc in enumerate(row['ranking'][:30], 1):
            groups[group][doc] = max(groups[group].get(doc, 0), 1/(60+i))
    scores = defaultdict(float)
    for votes in groups.values():
        for doc, score in votes.items(): scores[doc] += score
    head = sorted(scores, key=lambda doc: (-scores[doc], doc))
    return head+[d for d in fallback if d not in scores], dict(scores)


def main():
    assert not OUT.exists()
    for n,h in load(PARENT/'delivery-manifest.json').items(): assert sha(PARENT/n)==h, n
    OUT.mkdir()
    save('protocol.json', {
        'frozen_unix': time.time(), 'scope': 'All16 frozen need-rewritten questions,32 source queues,75 query lists. No new models, embeddings, queries or reader calls.',
        'primary': 'Verify exact baseline implementation and trace every annotated support through raw query ranks, top30 cutoff, vote counts and final ordering. Distinguish retrieval weakness from fusion demotion.',
        'counterfactual': 'One diagnostic only: group queries by EXACT sorted need-ID set; take maximum reciprocal-rank vote within group per document, sum across groups. Same top30 unions and fallback. No new weights or search over constants. This removes repeated same-declared-need votes but is not semantic deduplication.',
        'boundary': 'Query/need provenance and counterfactual orders computed before loading support labels in this script. Existing sample outcomes were previously inspected; this is exploratory diagnosis, not an independent test.',
        'metrics': 'Evidence ranks and complete annotated support coverage at4+4. No new QA scores or claims about dynamic allocation.',
        'limits': ['Exact need-ID sets can overlap and may themselves be wrong.',
                   'A query can bundle several needs or one candidate hypothesis; no guarantee that a vote means a need is satisfied.',
                   'Max aggregation discards potentially useful cross-query consensus.',
                   'Production ranking remains unchanged regardless of counterfactual outcome.'],
        'inputs': {str(p):sha(p) for p in [PARENT/'delivery-manifest.json',ORIGINAL]},
        'code': {str(p):sha(p) for p in [Path(__file__),ROOT/'activeprobe/need_query_retrieval.py']}})
    traces = load(PARENT/'retrieval-traces.json'); baseline = load(PARENT/'rankings.json'); original = load(ORIGINAL)
    counterfactual, provenance, heads, stats = {}, {}, [], []
    duplicate_checks = 0
    for qid, trace in traces.items():
        queries = load(PARENT/'queries'/f'{qid}.json')['response']['queries']
        counterfactual[qid], provenance[qid] = {}, {}
        for source, key in [('text','text'),('image','image_clip')]:
            rows = trace[source]; qs = queries[source]; fallback = original[qid][key]
            assert len(rows)==len(qs) and all(r['query']==q['query'] for r,q in zip(rows,qs))
            replay, scores = fuse_rankings([r['ranking'] for r in rows], fallback)
            assert replay==baseline[qid][key] and scores==trace['rrf_scores'][source]
            detail = defaultdict(list)
            for qi,r in enumerate(rows):
                for rank, doc in enumerate(r['ranking'][:30],1):
                    detail[doc].append({'query_index':qi,'rank':rank,'score':1/(60+rank),'need_ids':qs[qi]['need_ids']})
            # Independent record-wise summation and ordering, not just same-function replay.
            independent = {}
            for doc, votes in detail.items():
                value = 0.0
                for vote in votes: value += vote['score']
                independent[doc] = value
            assert independent==scores
            ordered = sorted(independent,key=lambda d:(-independent[d],d))
            assert ordered==replay[:len(ordered)]
            counts = [len(detail[d]) for d in ordered]
            assert counts==sorted(counts,reverse=True), 'At <=3 queries, current constants imply strict vote-count tiers'
            order, score = group_max(rows,qs,fallback)
            assert set(score)==set(scores) and set(order)==set(replay) and len(order)==len(replay)
            assert order[len(score):]==replay[len(scores):]
            if rows:
                duplicated,_ = group_max(rows+[rows[0]],qs+[qs[0]],fallback)
                assert duplicated==order;duplicate_checks+=1
            counterfactual[qid][key]=order;provenance[qid][source]=dict(detail)
            groups = Counter(tuple(sorted(q['need_ids'])) for q in qs)
            stats.append({'qid':qid,'source':source,'query_count':len(qs),'exact_need_groups':len(groups),
                          'group_query_counts': [{'need_ids':list(g),'queries':n} for g,n in groups.items()],
                          'candidate_pool_size':len(scores),'vote_count_tiers':dict(Counter(counts))})
            for i,r in enumerate(rows):
                doc=r['ranking'][0]
                heads.append({'qid':qid,'source':source,'query_index':i,'need_ids':qs[i]['need_ids'],
                              'doc_id':doc,'rrf_rank':replay.index(doc)+1,'group_max_rank':order.index(doc)+1})
    save('counterfactual-rankings.json',counterfactual)
    save('vote-provenance-no-labels.json',provenance)
    save('queue-statistics.json',stats)
    save('query-head-audit.json',heads)
    save('ranking-lock.json',{n:sha(OUT/n) for n in ['counterfactual-rankings.json','vote-provenance-no-labels.json','queue-statistics.json','query-head-audit.json']})
    labels = load(PARENT/'labels-audit-only.json')
    catalog = load(ROOT/'outputs/mmqa-need-guided-20261117/catalog.json')+load(ROOT/'outputs/mmqa-visual-quota-retrieval-20261117/image-catalog.json')
    titles = {d['id']:d['title'] for d in catalog}
    support_rows, cases = [], []
    for qid in traces:
        support = {s.split(':')[1] for s in labels[qid]['support_ids']};case={'qid':qid}
        for method,rankings in [('rrf',baseline),('group_max_diagnostic',counterfactual)]:
            depths = {s:max([i for i,d in enumerate(rankings[qid][k],1) if d in support] or [0]) for s,k in [('text','text'),('image','image_clip')]}
            selected = set(rankings[qid]['text'][:4]+rankings[qid]['image_clip'][:4])
            case[method]={'support_depths':depths,'covered_at4plus4':support<=selected,'any_split_feasible_at8':sum(depths.values())<=8}
        cases.append(case)
        for source,key in [('text','text'),('image','image_clip')]:
            order=baseline[qid][key]
            for doc in sorted(support & set(order)):
                rank=order.index(doc)+1; raw=[r['ranking'].index(doc)+1 for r in traces[qid][source]]
                votes=provenance[qid][source].get(doc,[])
                support_rows.append({'qid':qid,'source':source,'doc_id':doc,'title':titles[doc],
                    'original_question_rank':original[qid][key].index(doc)+1,
                    'per_need_query_ranks':raw,'best_individual_need_query_rank':min(raw) if raw else None,
                    'rrf_rank':rank,'rrf_score':sum(v['score'] for v in votes),'vote_count':len(votes),
                    'group_max_rank':counterfactual[qid][key].index(doc)+1,
                    'above_target_vote_counts':dict(Counter(len(provenance[qid][source].get(d,[])) for d in order[:rank-1])),
                    'contributions':votes})
    save('support-provenance-audit-only.json',support_rows);save('case-coverage-audit-only.json',cases)
    summary={'questions':16,'source_queues':32,'query_lists':len(heads),'nonempty_queues':sum(r['query_count']>0 for r in stats),
             'queues_with_repeated_exact_need_sets':sum(r['query_count']>r['exact_need_groups'] for r in stats),
             'same_need_duplicate_query_invariance_checks':duplicate_checks,
             'rrf_query_top1_outside_top4':sum(r['rrf_rank']>4 for r in heads),
             'rrf_query_top1_outside_top8':sum(r['rrf_rank']>8 for r in heads),
             'annotated_support_records':len(support_rows),
             'support_best_query_top4_demoted_outside4':sum(r['best_individual_need_query_rank'] is not None and r['best_individual_need_query_rank']<=4<r['rrf_rank'] for r in support_rows),
             'support_best_query_top8_demoted_outside8':sum(r['best_individual_need_query_rank'] is not None and r['best_individual_need_query_rank']<=8<r['rrf_rank'] for r in support_rows),
             'support_absent_from_all_need_query_top30':sum(bool(r['per_need_query_ranks']) and min(r['per_need_query_ranks'])>30 for r in support_rows),
             'methods':{m:{'covered_at4plus4':sum(r[m]['covered_at4plus4'] for r in cases),'any_split_feasible_at8':sum(r[m]['any_split_feasible_at8'] for r in cases)} for m in ['rrf','group_max_diagnostic']},
             'counterfactual_coverage_gains':[r['qid'] for r in cases if r['group_max_diagnostic']['covered_at4plus4'] and not r['rrf']['covered_at4plus4']],
             'counterfactual_coverage_losses':[r['qid'] for r in cases if r['rrf']['covered_at4plus4'] and not r['group_max_diagnostic']['covered_at4plus4']],
             'production_rankings_changed':False,'new_model_calls':0,'new_embedding_calls':0,'qa_accuracy_measured':False}
    save('summary.json',summary)
    save('execution-audit.json',{'all32_rrf_orders_exactly_recomputed':True,'all32_score_maps_exactly_recomputed':True,
         'query_text_rank_alignment_checked':75,'candidate_pool_and_fallback_unchanged':True,
         'strict_vote_count_tier_order_verified':True,'group_max_duplicate_invariance':duplicate_checks,
         'no_method_selected_or_deployed':True})
    for section in ('inputs','code'):
        for path,h in load(OUT/'protocol.json')[section].items():assert sha(Path(path))==h
    for name,h in load(OUT/'ranking-lock.json').items():assert sha(OUT/name)==h
    save('manifest.json',{str(f.relative_to(OUT)):sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()})
    print(json.dumps(summary))


if __name__=='__main__':main()
