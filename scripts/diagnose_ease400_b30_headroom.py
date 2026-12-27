"""Frozen B30/H36 diagnostics and prespecified generic selection probes.

All variants are chosen and sealed without support labels. Labels subsequently
measure coverage and oracle ceilings only. No generation, training, tuning grid,
or modification to production choices. These are development diagnostics.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.aggregate_once import pack,continue_selection
from activeprobe.need_conditioned_online import entity_key
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
OUT=ROOT/'outputs/mmqa-best400-b30-headroom-20261203'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def select_variant(p,t,cfg,scores,variant):
    if not t['feedback_valid']:return t['methods']['ease']
    r=t['response'];cp=p['checkpoint'];tl=p['timeline']
    if r['stop'] and variant!='ignore_feedback_stop':return pack(tl,cp)
    more={s:p['initial_quotas'][s]-len(cp[s]) for s in cp}
    if variant=='ignore_feedback_stop':
        return continue_selection(tl,cp,more,r['candidate_decisions'],cfg)
    decisions=r['candidate_decisions'];priority={d['id']:1 if d['decision']=='prioritize' else -1 for d in decisions}
    if variant=='defer_as_neutral':priority={k:max(v,0) for k,v in priority.items()}
    chosen=deepcopy(cp)
    for source,rows in tl.items():
        byid={row['id']:row for row in rows};seen=Counter(entity_key(byid[i]['title']) for i in chosen[source])
        for _ in range(more[source]):
            available=[row for row in rows if row['action']=='read' and row['id'] not in chosen[source]]
            def key(row):
                title=entity_key(row['title'])
                dedup_title=not (variant=='no_title_discount' or (variant=='no_image_title_discount' and source=='image'))
                novelty=cfg['repeat_title_discount'] if dedup_title and title and seen[title] else 1.
                value=novelty*(cfg['exploration_weight']+cfg['scope_weight']*bool(row.get('scope_match') or row.get('question_match'))
                    +cfg['cross_source_weight']*bool(row.get('cross_source_match'))+cfg['rank_weight']*(cfg['rank_offset']+1)/(cfg['rank_offset']+row['rank']))
                if variant=='gme_within_feedback_priority' or (variant=='gme_image_within_feedback_priority' and source=='image'):
                    value=scores[row['id']]
                return (-priority.get(row['id'],0),-value,row['rank'],row['id'])
            row=min(available,key=key);chosen[source].append(row['id']);seen[entity_key(row['title'])]+=1
    return pack(tl,chosen)


def main():
    assert not OUT.exists();OUT.mkdir()
    proto=load(RUN/'protocol.json');lock=load(RUN/'selection-lock.json')
    assert sha(RUN/'all-selections.json')==lock['selections_sha256']
    terminals=load(RUN/'all-selections.json');cfg=proto['config']
    variants=['baseline','no_image_title_discount','no_title_discount','defer_as_neutral',
        'gme_within_feedback_priority','gme_image_within_feedback_priority','ignore_feedback_stop']
    save(OUT/'protocol.json',dict(budget=30,horizon=36,new_llm_calls=0,variants=variants,
        controls='All initial quotas, acquired checkpoints, filtering and feedback responses fixed. Except ignore_feedback_stop, preserve per-query actual counts and all stopping decisions.',
        no_image_title_discount='Do not treat matching native image titles as payload redundancy; preserve exact duplicate filtering.',
        gme_within_feedback_priority='Use existing question-only GME cosine within the same LLM ordinal-priority bucket and source; no score calibration or cross-source mixing.',
        ignore_feedback_stop='Diagnostic only: continue within original initial quotas. May increase actual records but never B30 ceiling.',
        limitation='Cached-feedback development replay. Labels used only after all variants sealed; no claim of independent validation or end-to-end accuracy.',
        frozen_run_sha256=sha(RUN/'all-selections.json'),script_sha256=sha(Path(__file__))))
    plans={};selections=[];pins={str(RUN/'all-selections.json'):sha(RUN/'all-selections.json')}
    for t in terminals:
        path=RUN/'plans'/f"{t['qid']}.json";p=load(path);pins[str(path)]=sha(path);plans[t['qid']]=p
        scorepath=ROOT/f"outputs/mmqa-{p['cohort']}-gme-20261130/remote-results/terminal/P{p['source_index']:03}.json"
        scoredata=load(scorepath);assert scoredata['qid']==t['qid'];pins[str(scorepath)]=sha(scorepath)
        scores={r['id']:r['score'] for r in scoredata['scores']}
        methods={v:select_variant(p,t,cfg,scores,v) for v in variants}
        assert methods['baseline']==t['methods']['ease']
        for v,m in methods.items():
            assert sum(m['paid_counts'].values())<=30
            if v!='ignore_feedback_stop':assert m['paid_counts']==methods['baseline']['paid_counts']
            if p['checkpoint'] is not None:
                assert all(set(p['checkpoint'][s])<=set(m['details'][s]['read_ids']) for s in p['checkpoint'])
        selections.append(dict(qid=t['qid'],index=t['index'],cohort=p['cohort'],methods=methods))
    save(OUT/'selections.json',selections);save(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins))
    wanted=set(plans)
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']}
            for line in f if (q:=json.loads(line))['qid'] in wanted}
    assert len(gold)==400
    def evidence(p,sel):
        strict={s:{row['doc_id'] for row in rs if row['id'] in sel['details'][s]['read_ids']} for s,rs in p['timeline'].items()}
        uniform={s:{d for did in ds for d in p['alias_groups'][s][did]} for s,ds in strict.items()}
        return strict,uniform
    def metric(p,sel,g):
        strict,uniform=evidence(p,sel)
        return dict(complete=all(g[s]<=uniform[s] for s in g),strict_complete=all(g[s]<=strict[s] for s in g),
            recall=sum(len(g[s]&uniform[s]) for s in g)/sum(map(len,g.values())),selected=sum(sel['paid_counts'].values()))
    results=[];diagnostics=[];categories=Counter();ceilings=Counter();missing_sources=Counter();stops=Counter()
    for t,selected in zip(terminals,selections):
        p=plans[t['qid']];g=gold[t['qid']];tl=p['timeline'];baseline=selected['methods']['baseline'];_,observed=evidence(p,baseline)
        metrics={v:metric(p,m,g) for v,m in selected['methods'].items()}
        results.append(dict(qid=t['qid'],index=t['index'],cohort=p['cohort'],metrics=metrics))
        cp=p['checkpoint'] or {s:[r['id'] for r in rs[:2]] for s,rs in tl.items()}
        raw_ok=all(g[s]<={r['doc_id'] for r in rs} for s,rs in tl.items())
        minimum={};filtered_ok=True;missing=[]
        decisions={} if not t['response'] else {d['id']:d['decision'] for d in t['response']['candidate_decisions']}
        for s,rs in tl.items():
            bydoc={r['doc_id']:r for r in rs};byid={r['id']:r for r in rs}
            eligible=[r for r in rs if r['action']=='read']
            available={d for r in eligible for d in p['alias_groups'][s][r['doc_id']]}
            if not g[s]<=available:filtered_ok=False;minimum[s]=None
            else:
                paid_docs={d for i in cp[s] for d in p['alias_groups'][s][byid[i]['doc_id']]}
                # Exact-payload equivalence classes need one additional record each.
                groups={tuple(sorted(p['alias_groups'][s][d])) for d in g[s]-paid_docs}
                minimum[s]=len(cp[s])+len(groups)
            selected_titles=Counter(entity_key(byid[i]['title']) for i in baseline['details'][s]['read_ids'])
            for did in sorted(g[s]-observed[s]):
                row=bydoc.get(did)
                missing.append(dict(source=s,doc_id=did,rank=row['rank'] if row else None,
                    action=row['action'] if row else 'outside_horizon',title=row['title'] if row else None,
                    feedback_decision=decisions.get(row['id'],'neutral') if row else None,
                    shares_selected_title=bool(row and selected_titles[entity_key(row['title'])]),
                    cheap_scope_cue=bool(row and (row.get('scope_match') or row.get('question_match')))))
        feasible=filtered_ok and sum(minimum.values())<=30
        fixed=feasible and all(minimum[s]<=p['initial_quotas'][s] for s in minimum)
        for name,value in [('raw_h36',raw_ok),('filtered_h36',filtered_ok),('checkpoint_preserved_B30_oracle',feasible),('fixed_initial_quota_oracle',fixed)]:ceilings[name]+=bool(value)
        complete=metrics['baseline']['complete']
        if complete:category='covered'
        elif not raw_ok:category='outside_H36'
        elif not filtered_ok:category='hard_filter_removes_support'
        elif not feasible:category='checkpoint_plus_support_exceeds_B30'
        elif t['no_feedback_reason']=='initial_stop':category='initial_stop_with_budget_remaining'
        elif not fixed:category='initial_source_quota_bottleneck'
        elif t['feedback_stop']:category='feedback_stop_before_annotated_support'
        else:category='within_quota_selection_miss'
        categories[category]+=1
        if not complete:missing_sources['+'.join(s for s in ['text','image'] if g[s]-observed[s])]+=1
        if t['feedback_stop']:
            stops['total']+=1;stops['already_covered']+=complete
            stops['recoverable_by_ignoring_stop']+=not complete and metrics['ignore_feedback_stop']['complete']
            stops['within_h36']+=raw_ok
        diagnostics.append(dict(qid=t['qid'],index=t['index'],cohort=p['cohort'],question=p['question'],category=category,
            initial_quotas=p['initial_quotas'],actual_counts=baseline['paid_counts'],minimum_counts_with_checkpoint=minimum,
            raw_h36_available=raw_ok,filtered_available=filtered_ok,fixed_quota_feasible=fixed,b30_feasible=feasible,
            feedback_stop=t['feedback_stop'],no_feedback_reason=t['no_feedback_reason'],missing=missing))
    def summarize(rows):
        stats={}
        for v in variants:
            ms=[r['metrics'][v] for r in rows];bs=[r['metrics']['baseline'] for r in rows]
            stats[v]=dict(complete=sum(m['complete'] for m in ms),strict_complete=sum(m['strict_complete'] for m in ms),
                macro_recall_percent=100*sum(m['recall'] for m in ms)/len(ms),mean_selected=sum(m['selected'] for m in ms)/len(ms),
                wins=sum(m['complete'] and not b['complete'] for m,b in zip(ms,bs)),losses=sum(b['complete'] and not m['complete'] for m,b in zip(ms,bs)))
        return dict(questions=len(rows),methods=stats)
    patterns=Counter()
    for d in diagnostics:
        if d['category']=='within_quota_selection_miss':
            for m in d['missing']:
                patterns[f"{m['source']}:missing_evidence"]+=1
                patterns[f"{m['source']}:feedback_{m['feedback_decision']}"]+=1
                patterns[f"{m['source']}:shares_selected_title"]+=m['shares_selected_title']
                patterns[f"{m['source']}:scope_cue"]+=m['cheap_scope_cue']
    summary=dict(all400=summarize(results),cohorts={c:summarize([r for r in results if r['cohort']==c]) for c in ['old100-common400','validation300']},
        exclusive_failure_categories=dict(categories),oracle_ceilings=dict(ceilings),missing_source_sets=dict(missing_sources),
        feedback_stop_diagnostics=dict(stops),within_quota_missing_patterns=dict(patterns),new_llm_calls=0,
        warnings=['Oracle uses annotations and is not an executable selector.','Ignoring stop spends more actual records under the same B30 ceiling.',
            'Probe variants reuse cached judgments. All400 are development cases; do not select per-query winners or claim held-out improvement.'])
    original=load(RUN/'summary.json')['all400']['methods']['ease'];assert summary['all400']['methods']['baseline']['complete']==original['complete']
    save(OUT/'results400.json',results);save(OUT/'diagnostics400.json',diagnostics);save(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
