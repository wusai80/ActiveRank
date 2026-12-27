"""Post-hoc, gold-aware error attribution; no model calls or algorithm changes.

Source-wise extended streams are diagnostic envelopes, NOT feasible B30 runs.
Only a sum of minimum source quotas <=30 is a feasible quota-only oracle.
"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import run_musique_full_ease100_20261205 as exp
from activeprobe.streaming_skip_probe import stream_source

ROOT=exp.ROOT;RUN=exp.OUT
OUT=ROOT/'outputs/musique100-selection-limits-audit'
load,save,sha=exp.load,exp.save,exp.sha

class CachedMatcher(exp.CachedMatcher):
    @lru_cache(maxsize=26000)
    def encode(self,text):return super().encode(text)

def main():
    exp.configure();engine=exp.base.engine
    corpus,_,ranks=exp.base.prior.resources();lookup={(d['title'],d['text']):i for i,d in enumerate(corpus)}
    results=load(RUN/'results.json');wanted={r['qid'] for r in results}
    raw=ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl'
    assert sha(raw)==load(exp.base.AUDIT/'protocol.json')['data_sha256']
    gold={}
    for line in raw.open():
        d=json.loads(line)
        if d['id'] in wanted:gold[d['id']]={lookup[(p['title'],p['paragraph_text'])] for p in d['paragraphs'] if p['is_supporting']}
    cfg=load(exp.NEW/'protocol.json')['config'];matcher=CachedMatcher();answer=[];captures={}
    def instrument(records,paid,quota,feature,config,mode,scan_guard=200):
        trace=stream_source(records,paid,quota,feature,config,mode,scan_guard)
        source=paid[0].split('R')[0];captures[source]=trace
        return trace
    original=engine.stream_source;engine.stream_source=instrument
    try:
        for q in results:
            run=exp.OLD if q['index']<=30 else exp.NEW
            plan=load(run/'plans'/f"M{q['index']:02}.json")
            rows=engine.records(q['question'],{s:ranks[s][q['corpus_query_index']].tolist() for s in engine.SOURCES},corpus)
            bydoc={r['doc_id']:r for rs in rows.values() for r in rs}
            g=gold[q['qid']];selected=set(v for ds in q['methods']['full_ease']['docs'].values() for v in ds)
            assert (g<=selected)==q['methods']['full_ease']['complete']
            positive=[d['id'] for d in (q['feedback_response'] or {}).get('candidate_decisions',[]) if d['decision']=='prioritize']
            stopped=sum(map(len,plan['checkpoint'].values()))<8 or q['feedback_stop'] is True
            actual={}
            if not stopped:
                captures.clear();replay=engine.continuation(rows,plan,cfg,matcher,positive)
                assert replay['selected']==q['methods']['full_ease']['selected']
                actual=dict(captures)
            base_count={s:len(v) for s,v in plan['checkpoint'].items()}
            # Give each source the largest possible quota while retaining other
            # already-paid checkpoint records. These are separate envelopes.
            maxima={s:30-sum(v for t,v in base_count.items() if t!=s) for s in engine.SOURCES}
            captures.clear();expanded=engine.continuation(rows,plan,cfg,matcher,positive,quotas=maxima)
            expanded_traces=dict(captures)
            if not stopped:
                for s in engine.SOURCES:
                    assert replay['selected'][s]==expanded['selected'][s][:plan['quotas'][s]],(q['index'],s)
            needed={};unreachable=[]
            for s in engine.SOURCES:
                source_gold=[bydoc[d]['id'] for d in g if d in bydoc and bydoc[d]['source']==s]
                order=expanded['selected'][s]
                if any(e not in order for e in source_gold):
                    needed[s]=None;unreachable.extend(e for e in source_gold if e not in order)
                else:needed[s]=max([base_count[s]]+[order.index(e)+1 for e in source_gold])
            outside=[d for d in g if d not in bydoc]
            minimum=sum(needed.values()) if not outside and all(v is not None for v in needed.values()) else None
            misses=[]
            for d in sorted(g-selected):
                if d not in bydoc:
                    misses.append(dict(doc_id=d,title=corpus[d]['title'],reason='outside_H800'));continue
                r=bydoc[d];s=r['source'];eid=r['id']
                events=[e for e in actual.get(s,{}).get('trace',[]) if e['id']==eid]
                ee=[e for e in expanded_traces[s]['trace'] if e['id']==eid]
                action=events[-1]['action'] if events else None
                if stopped:reason='stopped_before_continuation'
                elif action in ('exact_alias','near_discard','low_match_discard'):reason=action
                elif action=='defer_unknown':reason='deferred_not_selected_in_fallback'
                elif action is None:reason='source_quota_filled_before_candidate'
                else:raise AssertionError((q['index'],eid,events))
                misses.append(dict(doc_id=d,id=eid,title=r['title'],rank=r['rank'],source=s,reason=reason,
                  current_quota=plan['quotas'][s],actual_events=events,expanded_events=ee,
                  selected_at_source_quota=(expanded['selected'][s].index(eid)+1 if eid in expanded['selected'][s] else None)))
            item=dict(index=q['index'],qid=q['qid'],question=q['question'],ease_complete=g<=selected,
              gme_complete=q['methods']['gme_top30']['complete'],quotas=plan['quotas'],checkpoint_counts=base_count,
              stopped=stopped,stop_type='initial' if sum(base_count.values())<8 else 'feedback' if stopped else None,
              gold_outside_H800=outside,source_minimum_quotas=needed,minimum_total_with_current_selector=minimum,
              quota_only_recoverable=minimum is not None and minimum<=30 and not stopped,
              stop_removal_and_quota_oracle_recoverable=minimum is not None and minimum<=30,
              missing=misses,expanded_unreachable_ids=unreachable)
            save(OUT/'cases'/f"M{q['index']:03}.json",item);answer.append(item)
            if len(answer)%10==0:print(json.dumps(dict(checked=len(answer),new_llm_calls=0)),flush=True)
    finally:engine.stream_source=original
    groups={'all100':answer,'ease_failures':[q for q in answer if not q['ease_complete']],
      'gme_wins':[q for q in answer if q['gme_complete'] and not q['ease_complete']],
      'ease_wins':[q for q in answer if q['ease_complete'] and not q['gme_complete']]}
    summaries={}
    for name,qs in groups.items():
        summaries[name]=dict(n=len(qs),outside_pool=sum(bool(q['gold_outside_H800']) for q in qs),
          stopped=sum(q['stopped'] for q in qs),quota_only_recoverable=sum(q['quota_only_recoverable'] for q in qs),
          stop_and_quota_oracle_recoverable=sum(q['stop_removal_and_quota_oracle_recoverable'] for q in qs),
          missing_evidence_reasons=dict(Counter(m['reason'] for q in qs for m in q['missing'])),
          questions_by_reason={reason:sum(any(m['reason']==reason for m in q['missing']) for q in qs)
            for reason in sorted({m['reason'] for q in qs for m in q['missing']})})
    save(OUT/'summary.json',dict(groups=summaries,new_llm_calls=0,diagnostic_only=True,
      limits='Gold-aware source quota envelope under frozen needs, filters, checkpoint and feedback priorities. Not a deployable allocation policy, new accuracy result, or proof that changing H36 will recover cases.',
      inputs={str(p):sha(p) for p in [Path(__file__),RUN/'results.json',RUN/'combined-selection-lock.json',Path(engine.__file__)]}))
    report=['# MuSiQue100 selection-limit audit','',
      'No new LLM calls, changed thresholds, or new official method scores. Actual continuation selections replayed exactly. Separate source envelopes retain the paid checkpoint; only sums <=30 count as feasible B30 oracle allocations. Gold labels identify errors only after frozen selection.',
      '', '## GME-complete / EASE-incomplete cases','',
      '| Index | Current quotas S0/S1/S2 | Missing evidence / reason | Minimum total with fixed selector |',
      '|---|---|---|---:|']
    for q in groups['gme_wins']:
        report.append(f"| {q['index']} | {'/'.join(str(v) for v in q['quotas'].values())} | "+'; '.join(f"{m.get('id','outside H800')}: {m['reason']}" for m in q['missing'])+f" | {q['minimum_total_with_current_selector']} |")
    report+=['','## Aggregates','', '```json',json.dumps(summaries,indent=2),'```','',
      'A finite quota envelope is retrospective potential, not achieved performance. Failure of this envelope means that quota changes alone cannot fix the case under the current checkpoint, cues, filters and ordering. Multiple evidence-level reasons can occur within one question. Early stopping is evaluated separately from quota-only recovery.']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(summaries,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
