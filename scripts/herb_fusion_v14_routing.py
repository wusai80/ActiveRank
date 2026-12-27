"""Post-pilot retrieval diagnosis on all 50 template queries; no LLM answers."""
from collections import Counter, defaultdict
import json
import re
from herb_fusion_v14 import RAW, OUT, SOURCES, BM25, read, write


def main():
    chunks = read(OUT/'corpus.json')
    inventory = read(OUT/'question-inventory.json')
    eligible = set(read(OUT/'sample.json')['eligible_ids'])
    queries = [q for q in inventory if q['id'] in eligible]
    local = {s: BM25([r for r in chunks if r['library']==s]) for s in SOURCES}
    byid = {r['id']:r for r in chunks}
    # Routing uses product names literally present in question, never answer/citations.
    product_names = sorted({c['product'] for c in chunks})
    results = []
    for q in queries:
        mentioned = [p for p in product_names if re.search(r'\b'+re.escape(p)+r'\b',q['question'])]
        assert len(mentioned)==1
        product = mentioned[0]
        selections = {'global':[], 'literal_product_filter':[]}
        for source in SOURCES:
            scores = local[source].scores(q['question'])
            ranked = sorted(local[source].ids, key=lambda cid:(-scores.get(cid,0),cid))
            selections['global'].extend(ranked[:10])
            selections['literal_product_filter'].extend([cid for cid in ranked if byid[cid]['product']==product][:10])
        # Selection is complete before looking up evaluation annotations.
        gold = read(RAW/'data/products'/f'{product}.json')['answerable_questions'][q['index']]
        target = set(gold['citations'])
        for condition, selected in selections.items():
            hit = {byid[c]['artifact_id'] for c in selected if byid[c]['product']==product}&target
            results.append({'question_id':q['id'],'condition':condition,'candidate_ids':selected,
                            'gold_count':len(target),'hit_count':len(hit),'citation_recall':len(hit)/len(target),
                            'target_product_candidates':sum(byid[c]['product']==product for c in selected),
                            'citation_hits_by_library':dict(Counter(byid[c]['library'] for c in selected if byid[c]['product']==product and byid[c]['artifact_id'] in target))})
    write(OUT/'routing-diagnostic.json',{'status':'post-pilot diagnostic, not new blind LLM test',
          'policy':'Same local full-corpus IDF/scores/top10 budget; restrict to product name explicitly in question; no query expansion or annotation filtering.',
          'rows':results})
    summary={}
    for condition in selections:
        rows=[r for r in results if r['condition']==condition]
        summary[condition]={'n':len(rows),'mean_citation_recall':sum(r['citation_recall'] for r in rows)/len(rows),
                            'mean_target_product_candidates':sum(r['target_product_candidates'] for r in rows)/len(rows)}
    write(OUT/'routing-summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
