"""Coverage-only proof pruning and exact cache inventory; no model calls.

Gold annotations may prove a score invariant under every allowed continuation.
They never enter an online policy. Unknown decisions, costs and answers remain
unknown; don't describe this evaluator shortcut as online model call savings.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.aggregate_comparison import prepare_selection
from activeprobe.aggregate_once import pack
from audit_mmqa_three_methods import baseline_plans
from mmqa_gpt_native_transport import sha,write

OUT=ROOT/'outputs/mmqa-cache-reuse131-20261126'
AUDIT=ROOT/'outputs/mmqa-jump-budget131-20261126'
load=lambda p:json.loads(p.read_text())
RUNS={'original64':'mmqa-wide64-dynamic-20261124','confirmation37':'mmqa-confirmation37-run-20261125',
      'aggregate30':'mmqa-aggregate30-run-20261126'}
SOURCES=('text','image')


def main():
    assert not OUT.exists();OUT.mkdir()
    pins={Path(__file__),AUDIT/'plans.json'}
    plans=load(AUDIT/'plans.json')
    current=ROOT/'outputs/mmqa-three-methods-corrected-20261126/plans.json';pins.add(current)
    current_byid={p['qid']:p['methods']['ours_dynamic_jump'] for p in load(current) if p['budget']==30}
    recovery=ROOT/'outputs/mmqa-jump-recovery11-20261126'
    rp=load(recovery/'protocol.json');pins.add(recovery/'protocol.json');recovery_bykey={}
    for j in rp['jobs']:
        f=recovery/'terminal'/f"{j['job']}.json";pins.add(f)
        recovery_bykey[j['qid'],j['budget']]=load(f)['methods']['joint_dynamic']
    cases=[];initial_replays=0
    for p in plans:
        qid=p['qid'];run=ROOT/'outputs'/RUNS[p['batch']]
        cfgpath=run/'protocol.json';pins.add(cfgpath);cfg=load(cfgpath)['config']
        tl=p['initial_timeline'];baseline=p['archived_methods'].get('static_jump',p['archived_methods'].get('static'))
        budgets={};cp=None
        if not p['initial_failure_fallback']:
            ip=run/'initial'/f'{qid}.json';pins.add(ip);initial=load(ip)
            for b in (30,40,50):
                budgets[str(b)],head=baseline_plans(initial,tl,cfg,b)
                if b==30:
                    assert head['paid_counts']==baseline['paid_counts'];initial_replays+=1
            _,cp=prepare_selection(tl,baseline['paid_counts'],cfg)
        else:
            # Explicit ordinary fallback, not a fabricated successful LLM decision.
            for b in (30,40,50):
                fallback=pack(tl,{s:[r['id'] for r in tl[s]][:b//2] for s in SOURCES})
                budgets[str(b)]={m:fallback for m in ('equal_fixed_prefix','equal_fixed_jump','llm_initial_fixed_prefix','llm_initial_fixed_jump')}
        cases.append(dict(qid=qid,index=p['index'],batch=p['batch'],question=p['question'],
            initial_failure=p['initial_failure_fallback'],baseline_paid=baseline['paid_counts'],
            timeline=tl,checkpoint=cp,baselines=budgets,current_cache=current_byid.get(qid),
            latest=p['latest'],latest_timeline=p['timeline'],
            recovery_cache={str(b):recovery_bykey.get((qid,b)) for b in (40,50)}))
    pins.update(ROOT/'activeprobe'/f for f in ('aggregate_comparison.py','aggregate_once.py','metadata_jump_probe.py','need_conditioned_online.py'))
    pins.add(ROOT/'scripts/audit_mmqa_three_methods.py')
    write(OUT/'protocol.json',dict(new_model_calls=0,questions=131,budgets=[30,40,50],metadata_horizon=36,
        current_B30='Current single-feedback aggregate method, initial cheap-jump checkpoint up to8, actual current cache38. Initial failures and <8 initial stops follow frozen method. Other cached old dynamic responses cannot stand in for this prompt/context.',
        historical_extension='Resume the latest recorded per-question historical B30 plan with all chosen records irreversible. Reuse22 actual feedback outputs on11cases; classify untouched cases using paid-support/eligibility proofs. This remains a mixed-history recovery diagnostic, not a current-method end-to-end trial.',
        coverage_proofs='A score is guaranteed1 if all official supports are already irrevocably selected (including verified aliases). It is guaranteed0 if any official support is absent from the eligible fixedH36 universe. Such proofs use gold only in the evaluator and do not synthesize feedback, model decisions, costs, final answers or online stopping.',
        missing_calls='At most one new current-methodB30 feedback per unresolved query. Historical extensions need one call per unresolved query per budget. No two-call initial planning rerun for any valid cached initial.',
        fallback='Three archived initial failures retained. Ordinary equal raw-prefix fallback at each requested budget; never counted as valid initial LLM decisions.',
        baseline_warning='B40/B50 initial controls are offline budget-only rebases from initial2+2; do not treat comparisons with historical extensions as common-start trials.',
        input_hashes={str(p):sha(p) for p in sorted(pins)}))
    write(OUT/'plans.json',cases);write(OUT/'selection-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))
    ids={p['qid'] for p in cases}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    results=[];checks=0
    for p in cases:
        support={s:{x['doc_id'] for x in gold[p['qid']] if x['doc_part']==s} for s in SOURCES}
        def covered(sel):return all(support[s]<=set(sel['selected_doc_ids'][s]) for s in SOURCES)
        def eligibility(tl):
            universe=pack(tl,{s:[r['id'] for r in rows if r['action']=='read'] for s,rows in tl.items()})
            return covered(universe),{s:sorted(support[s]-set(universe['selected_doc_ids'][s])) for s in SOURCES}
        eligible,missing=eligibility(p['timeline']);known=None;proof={}
        if p['current_cache'] is not None:kind='actual_current_method_cache';known=covered(p['current_cache'])
        elif p['initial_failure']:kind='initial_failure_fallback';known=covered(p['baselines']['30']['equal_fixed_prefix'])
        elif sum(p['baseline_paid'].values())<8:kind='initial_short_stop_no_feedback';known=covered(pack(p['timeline'],p['checkpoint']))
        elif covered(pack(p['timeline'],p['checkpoint'])):kind='guaranteed_checkpoint_coverage';known=True
        elif not eligible:kind='fixed_eligibility_impossible';known=False;proof['missing_eligible_support']=missing
        else:kind='unresolved'
        current_result=dict(classification=kind,covered=known,proof=proof,
            actual_new_feedback_available=p['current_cache'] is not None,
            expected_paid_ids=p['checkpoint'] if kind=='unresolved' else None)
        extensions={};extension_eligible,extension_missing=eligibility(p['latest_timeline'])
        for b in ('40','50'):
            if p['recovery_cache'][b] is not None:cl='actual_recovery_cache';value=covered(p['recovery_cache'][b])
            elif covered(p['latest']):cl='guaranteed_paid_coverage';value=True
            elif not extension_eligible:cl='fixed_eligibility_impossible';value=False
            else:cl='unresolved';value=None
            extensions[b]=dict(classification=cl,covered=value,
                missing_eligible_support=extension_missing if cl=='fixed_eligibility_impossible' else {},
                historical_paid_counts=p['latest']['paid_counts'])
        baselines={}
        for b,methods in p['baselines'].items():
            baselines[b]={}
            for m,sel in methods.items():
                for s in SOURCES:
                    byid={r['id']:r for r in p['timeline'][s]};chosen=sel['details'][s]['read_ids']
                    assert len(chosen)==len(set(chosen))==sel['paid_counts'][s]
                    assert all(byid[i]['action']=='read' for i in chosen)
                    docs={byid[i]['doc_id'] for i in chosen}
                    docs|={r['doc_id'] for r in p['timeline'][s] if r['action']=='exact_alias' and r['representative'] in chosen}
                    assert docs==set(sel['selected_doc_ids'][s]);checks+=1
                assert sum(sel['paid_counts'].values())<=int(b)
                baselines[b][m]=dict(covered=covered(sel),paid_counts=sel['paid_counts'])
        results.append(dict(**{k:p[k] for k in ('qid','index','batch','question','initial_failure')},
            current_B30=current_result,historical_extension=extensions,baselines=baselines))
    def summarize(rows):
        counts=Counter(x['classification'] for x in rows)
        return dict(classifications=dict(counts),known_covered=sum(x['covered'] is True for x in rows),
            known_uncovered=sum(x['covered'] is False for x in rows),unknown=sum(x['covered'] is None for x in rows),
            coverage_lower=sum(x['covered'] is True for x in rows),coverage_upper=sum(x['covered'] is not False for x in rows))
    summary=dict(questions=131,new_model_calls=0,valid_initial_judgments=128,initial_failures_retained=3,
        current_B30=summarize([r['current_B30'] for r in results]),
        historical_extension={b:summarize([r['historical_extension'][b] for r in results]) for b in ('40','50')},
        baselines={b:{m:dict(covered=sum(r['baselines'][b][m]['covered'] for r in results),
            paid=sum(sum(r['baselines'][b][m]['paid_counts'].values()) for r in results)) for m in results[0]['baselines'][b]} for b in ('30','40','50')})
    # These task lists deliberately exclude gold labels, ranks and oracle quotas.
    pending_B30=[dict(**{k:r[k] for k in ('qid','index','batch','question')},
        checkpoint_ids=r['current_B30']['expected_paid_ids']) for r in results if r['current_B30']['classification']=='unresolved']
    pending_extensions=[dict(**{k:r[k] for k in ('qid','index','batch','question')},budget=int(b),
        historical_paid_counts=r['historical_extension'][b]['historical_paid_counts']) for r in results for b in ('40','50')
        if r['historical_extension'][b]['classification']=='unresolved']
    assert len(pending_B30)==summary['current_B30']['unknown']
    write(OUT/'pending-current-B30.json',pending_B30);write(OUT/'pending-historical-extension.json',pending_extensions)
    write(OUT/'results.json',results);write(OUT/'summary.json',summary)
    assert all(sha(p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    assert sha(OUT/'plans.json')==load(OUT/'selection-lock.json')['plans_sha256']
    write(OUT/'verification.json',dict(input_hashes_unchanged=True,selection_sealed_before_gold=True,
        unique_questions=len(ids),independent_source_checks=checks,initial_B30_quota_replays=initial_replays,
        new_model_calls=0,current_B30_pending_calls=len(pending_B30),extension_pending_calls=len(pending_extensions)))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
