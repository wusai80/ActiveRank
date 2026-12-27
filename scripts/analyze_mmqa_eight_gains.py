"""Post-hoc mechanism audit; frozen implementation stays unchanged.

One generic title-normalization control is replayed on all131 cases, not tuned
to the eight wins. Diagnostic counterfactuals use cached decisions only.
"""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.aggregate_once import continue_selection,pack
from activeprobe.metadata_jump_probe import select
from activeprobe.need_conditioned_online import entity_key
from mmqa_gpt_native_transport import sha,write

OUT=ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126'
CACHE=ROOT/'outputs/mmqa-cache-reuse131-20261126'
RESULT=ROOT/'outputs/mmqa-cached19-completion-20261126'
load=lambda p:json.loads(p.read_text())
RUNS={'original64':'mmqa-wide64-dynamic-20261124','confirmation37':'mmqa-confirmation37-run-20261125','aggregate30':'mmqa-aggregate30-run-20261126'}
JOBS=[('original64',25,'mmqa-cached19-completion-20261126','C06'),
 ('original64',51,'mmqa-cached19-completion-20261126','C11'),
 ('original64',62,'mmqa-cached19-completion-20261126','C13'),
 ('confirmation37',10,'mmqa-aggregate-once8-20261126','A10'),
 ('confirmation37',37,'mmqa-aggregate-once8-20261126','A37'),
 ('aggregate30',12,'mmqa-aggregate30-run-20261126','A12F'),
 ('aggregate30',7,'mmqa-aggregate30-run-20261126','A07F'),
 ('confirmation37',30,'mmqa-cached19-completion-20261126','C19')]


def normalize(title):
    # A single generic rule, no name dictionaries, aliases or fitted thresholds.
    title=unicodedata.normalize('NFKC',title)
    while re.search(r'\s*\([^()]*\)\s*$',title):title=re.sub(r'\s*\([^()]*\)\s*$','',title)
    return entity_key(title)


def main():
    assert not OUT.exists();OUT.mkdir()
    pins={Path(__file__),CACHE/'plans.json',RESULT/'summary.json',RESULT/'results131.json'}
    allp=load(CACHE/'plans.json');result={r['qid']:r for r in load(RESULT/'results131.json')}
    prepared=[];controls=[]
    for p in allp:
        run=ROOT/'outputs'/RUNS[p['batch']]
        pp=run/'protocol.json';tp=run/'common-tables.json';pins.update([pp,tp])
        cfg=load(pp)['config'];table=load(tp)[p['qid']]
        tl=deepcopy(p['timeline'])
        scope={normalize(cell) for row in table['rows'] for cell in row if isinstance(cell,str)}
        scope={x for x in scope if len(x)>=3 and any(c.isalpha() for c in x)}
        question=' '+normalize(p['question'])+' '
        changed=[]
        for s,rows in tl.items():
            other={normalize(x['title']) for other_s,other_rows in tl.items() if other_s!=s for x in other_rows[:2]}
            for row in rows:
                key=normalize(row['title']);before={k:bool(row.get(k)) for k in ('scope_match','question_match','cross_source_match')}
                if key:
                    row['scope_match']=before['scope_match'] or key in scope
                    row['question_match']=before['question_match'] or (' '+key+' ') in question
                    row['cross_source_match']=before['cross_source_match'] or key in other
                if any(bool(row.get(k))!=v for k,v in before.items()):changed.append(dict(source=s,id=row['id'],title=row['title']))
        arms={}
        for name in ('equal_fixed','llm_initial_fixed'):
            base=p['baselines']['30'][name+'_jump'];counts=base['paid_counts']
            if p['initial_failure']:arms[name]=base
            else:
                chosen=select(tl,counts,cfg);arms[name]=pack(tl,{s:chosen[s]['read_ids'] for s in chosen})
        controls.append(dict(qid=p['qid'],batch=p['batch'],index=p['index'],changed_cues=changed,arms=arms))
    for batch,index,folder,job in JOBS:
        root=ROOT/'outputs'/folder;p=next(p for p in allp if p['batch']==batch and p['index']==index)
        inp=root/'inputs'/job/'input.json';receipt=root/'calls'/job/'validated.json';pins.update([inp,receipt])
        data=load(inp);response=load(receipt)['response']
        if folder=='mmqa-cached19-completion-20261126':
            sp=root/'prepared'/f'{job}.json';spec=load(sp);pins.add(sp)
            timeline=spec['timeline'];cp=spec['checkpoint'];cfg=spec['config'];term=root/'terminal'/f'{job}.json'
        elif folder=='mmqa-aggregate-once8-20261126':
            sp=root/'prepared-plans.json';pins.add(sp);spec=next(x for x in load(sp) if x['job']==job)
            timeline=spec['timelines'];cp=spec['checkpoint'];cfg=load(root/'protocol.json')['config'];term=root/'terminal'/f'{job}.json'
        else:
            timeline=p['timeline'];cp=p['checkpoint'];cfg=load(root/'protocol.json')['config'];term=root/'terminal'/f"{p['qid']}.json"
        pins.add(root/'protocol.json');pins.add(term);terminal=load(term)
        fixed={s:data['original_total_quotas'][s]-len(cp[s]) for s in cp}
        decisions=response['candidate_decisions'];methods={}
        methods['no_feedback_fixed']=continue_selection(timeline,cp,fixed,[],cfg)
        for name,dec in [('prioritize_only',[x for x in decisions if x['decision']=='prioritize']),
                         ('defer_only',[x for x in decisions if x['decision']=='defer']),('both_fixed',decisions)]:
            methods[name]=continue_selection(timeline,cp,fixed,dec,cfg)
        methods['new_quotas_no_priority']=continue_selection(timeline,cp,response['additional_quota'],[],cfg)
        methods['full']=terminal['methods']['joint_dynamic']
        full_order=continue_selection(timeline,cp,{s:sum(r['action']=='read' for r in rows)-len(cp[s]) for s,rows in timeline.items()},decisions,cfg)
        initial_order=continue_selection(timeline,cp,{s:sum(r['action']=='read' for r in rows)-len(cp[s]) for s,rows in timeline.items()},[],cfg)
        prepared.append(dict(batch=batch,index=index,qid=p['qid'],question=p['question'],job=job,folder=folder,
            input_path=str(inp.relative_to(ROOT)),response_path=str(receipt.relative_to(ROOT)),timeline=timeline,
            original_quota=data['original_total_quotas'],new_quota=methods['full']['paid_counts'],checkpoint=cp,
            response=response,methods=methods,initial_order=initial_order,feedback_order=full_order))
    for name in ('aggregate_once.py','metadata_jump_probe.py','need_conditioned_online.py'):pins.add(ROOT/'activeprobe'/name)
    write(OUT/'protocol.json',dict(new_model_calls=0,training=False,method_changed=False,post_hoc=True,
        scope='Inspect eight gains over initial-fixed+jump, not answer accuracy. Counterfactual priority/defer/quota replays and one generic metadata control only.',
        title_control='NFKC, strip all terminal parenthetical suffixes, then existing entity_key. OR in exact matches against normalized table cells, whole query phrases, and opposite-source initial2 record titles. No unseen contents, name dictionaries, fitted weights, filter changes or threshold search. Same frozen quotas/weights.',
        title_control_warning='Post-hoc diagnostic, not activated or validated as a replacement; compare all131 including losses. Model was not re-elicited on normalized metadata.',
        causal_limit='Cached rationales are not proof that paid evidence rather than query, titles or pretrained knowledge caused the gain. No fresh no-evidence/rethink control performed.',
        input_hashes={str(p):sha(p) for p in sorted(pins)}))
    write(OUT/'counterfactual-plans.json',prepared);write(OUT/'normalized-control-plans.json',controls)
    write(OUT/'selection-lock.json',{name:sha(OUT/name) for name in ['counterfactual-plans.json','normalized-control-plans.json']})
    ids=set(result)
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    def covered(qid,sel):
        return all({e['doc_id'] for e in gold[qid] if e['doc_part']==s}<=set(sel['selected_doc_ids'][s]) for s in ('text','image'))
    cases=[]
    for p in prepared:
        locations=[]
        for e in gold[p['qid']]:
            s=e['doc_part']
            if s not in ('text','image'):continue
            row=next(r for r in p['timeline'][s] if r['doc_id']==e['doc_id'])
            rid=row['representative'] if row['action']=='exact_alias' else row['id']
            locations.append(dict(source=s,id=row['id'],title=row['title'],native_rank=row['rank'],
                initial_priority_position=p['initial_order']['details'][s]['read_ids'].index(rid)+1,
                feedback_priority_position=p['feedback_order']['details'][s]['read_ids'].index(rid)+1,
                missing_in_baseline=e['doc_id'] not in p['methods']['no_feedback_fixed']['selected_doc_ids'][s],
                cheap_cues={k:bool(row.get(k)) for k in ('scope_match','question_match','cross_source_match')},
                llm_decision=next((d for d in p['response']['candidate_decisions'] if d['id']==row['id']),None)))
        outcomes={m:covered(p['qid'],sel) for m,sel in p['methods'].items()}
        assert not outcomes['no_feedback_fixed'] and outcomes['full']
        cases.append(dict(**{k:p[k] for k in ('qid','batch','index','question','job','input_path','response_path','original_quota','new_quota')},
            outcomes=outcomes,support_locations=locations))
    control_results=[]
    for p in controls:
        control_results.append(dict(qid=p['qid'],batch=p['batch'],index=p['index'],changed_cues=p['changed_cues'],
            outcomes={m:covered(p['qid'],sel) for m,sel in p['arms'].items()}))
    summary={}
    for method in ('equal_fixed','llm_initial_fixed'):
        wins=[dict(qid=p['qid'],batch=p['batch'],index=p['index']) for p in control_results if p['outcomes'][method] and not result[p['qid']]['outcomes'][method+'_jump']]
        losses=[dict(qid=p['qid'],batch=p['batch'],index=p['index']) for p in control_results if not p['outcomes'][method] and result[p['qid']]['outcomes'][method+'_jump']]
        summary[method]=dict(original=sum(result[p['qid']]['outcomes'][method+'_jump'] for p in control_results),
            normalized=sum(p['outcomes'][method] for p in control_results),wins=wins,losses=losses,
            eight_gains_recovered=[dict(batch=p['batch'],index=p['index']) for p in control_results if p['qid'] in {c['qid'] for c in cases} and p['outcomes'][method]])
    write(OUT/'cases.json',cases);write(OUT/'normalized-control-results.json',control_results)
    write(OUT/'summary.json',dict(new_model_calls=0,gain_cases=8,normalization_control=summary,
        gain_counterfactual_coverage={m:sum(c['outcomes'][m] for c in cases) for m in cases[0]['outcomes']}))
    assert all(sha(p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    print(json.dumps(load(OUT/'summary.json'),ensure_ascii=False,indent=2))
    for c in cases:print(json.dumps(dict(batch=c['batch'],index=c['index'],outcomes=c['outcomes'],support_locations=c['support_locations']),ensure_ascii=False))


if __name__=='__main__':main()
