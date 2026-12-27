"""Post-selection, gold-aware opportunity audit; never feeds inference or tuning."""
import json
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent),
               '/private/tmp/activerank-wide-eval-deps-20261124']
from run_musique_quota30_20261204 import ROOT, OUT, SOURCES, Matcher, load, save, sha, verify, resources
from ease_text_shards_selector import select
from activeprobe.cheap_queue_metadata import title_key


def main():
    p=verify();lock=load(OUT/'selection-lock.json')
    assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    for name,h in {**lock['files'],**lock['judgments']}.items():assert sha(name)==h
    corpus,_,rankings=resources();matcher=Matcher();rows=load(OUT/'results.json');audit=[]
    lookup={(d['title'],d['text']):i for i,d in enumerate(corpus)}
    ids={r['qid'] for r in rows};gold={}
    for line in (ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl').open():
        q=json.loads(line)
        if q['id'] in ids:gold[q['id']]={lookup[(d['title'],d['paragraph_text'])] for d in q['paragraphs'] if d['is_supporting']}
    for r in rows:
        judgment=load(OUT/'judgments'/f"M{r['index']:02}.json")
        needs=[r['question']];bindings=set()
        if judgment['valid']:
            plan=judgment['response']['needs_plan'];needs += [n['relation'] for n in plan['requirements']]
            bindings={title_key(b['candidate']) for b in plan['bindings']}
        queues={s:rankings[s][r['corpus_query_index']].tolist() for s in SOURCES}
        maximum=select(r['question'],queues,corpus,needs,bindings,{s:26 for s in SOURCES},p['config'],matcher)
        # Causal stream outputs form a nested sequence as quota increases. Validate
        # against both sealed treatment arms before using the large-quota sequence.
        for arm in ('equal_jump_needs','llm_jump_needs'):
            m=r['methods'][arm]
            for s in SOURCES:
                assert m['docs'][s]==maximum['docs'][s][:m['quotas'][s]],(r['qid'],arm,s)
        # No actual run reads 78 records. This diagnostic asks which SAME stream
        # slots contain gold evidence, and enforces sum quotas <=30 afterward.
        required={};missing=[];outside=[]
        for s in SOURCES:
            g=gold[r['qid']]&set(queues[s]);slots={d:i+1 for i,d in enumerate(maximum['docs'][s])}
            missing += sorted(g-set(slots))
            required[s]=max([2]+[slots[d] for d in g if d in slots])
        outside=sorted(gold[r['qid']]-set().union(*(set(q) for q in queues.values())))
        feasible=not missing and not outside and sum(required.values())<=30
        equal=r['methods']['equal_jump_needs']['complete'];llm=r['methods']['llm_jump_needs']['complete']
        assert not equal or feasible
        assert not llm or feasible
        audit.append(dict(index=r['index'],qid=r['qid'],initial_valid=r['initial_valid'],
            equal_complete=equal,llm_complete=llm,jump_quota_envelope=feasible,
            minimum_quotas=required if not missing and not outside else None,
            missing_from_26_selected_per_source=missing,outside_h800=outside,
            rescuable_equal_failure=feasible and not equal))
    result=dict(n=30,complete_equal=sum(r['equal_complete'] for r in audit),
        complete_llm=sum(r['llm_complete'] for r in audit),
        frozen_jump_quota_envelope=sum(r['jump_quota_envelope'] for r in audit),
        equal_failures_rescuable=sum(r['rescuable_equal_failure'] for r in audit),
        any_gold_outside_h800=sum(bool(r['outside_h800']) for r in audit),
        new_llm_calls=0,nesting_checks=30*2*3,
        limitation='Gold-aware post-selection diagnostic, not a controller result. At most26 per source in diagnostic streams, at least2 per source, sum<=30 for feasibility. No parameters fitted.')
    save(OUT/'quota-opportunity-rows.json',audit);save(OUT/'quota-opportunity-summary.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
