"""Post-seal diagnostic attribution and independent bound verification."""
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit_mmqa_jump_budget131.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def main():
    out=a.OUT; results=a.load(out/'results.json');plans=a.load(out/'plans.json')
    summary=a.load(out/'summary.json');checks=0
    for r,p in zip(results,plans):
        assert r['qid']==p['qid']
        for kind in ('fresh_jump','fresh_prefix','resume_jump'):
            bound=r['bounds'][kind]
            if bound['total'] is None:continue
            fresh=kind.startswith('fresh')
            tl=p['initial_timeline'] if fresh else p['timeline']
            order=p[{'fresh_jump':'fresh_order','fresh_prefix':'prefix_order','resume_jump':'resume_order'}[kind]]
            counts=bound['required_paid']
            gold={s:{loc['doc_id'] for loc in bound['support_locations'] if loc['source']==s} for s in a.SOURCES}
            selected=a.pack(tl,{s:order[s][:counts[s]] for s in a.SOURCES})
            assert all(gold[s]<=set(selected['selected_doc_ids'][s]) for s in a.SOURCES);checks+=1
            for s in a.SOURCES:
                floor=2 if fresh else len(p['paid'][s])
                if counts[s]>floor:
                    lower=dict(counts);lower[s]-=1
                    cut=a.pack(tl,{k:order[k][:lower[k]] for k in a.SOURCES})
                    assert not all(gold[k]<=set(cut['selected_doc_ids'][k]) for k in a.SOURCES);checks+=1
        for method in r['outcomes']['30']:
            for lo,hi in [('30','40'),('40','50')]:
                for s in a.SOURCES:
                    assert set(p['plans'][lo][method]['details'][s]['read_ids'])<=set(p['plans'][hi][method]['details'][s]['read_ids'])
                assert not r['outcomes'][lo][method]['covered'] or r['outcomes'][hi][method]['covered'];checks+=1
    shortlist=[]
    preview=[]
    for r in results:
        bound=r['bounds']['resume_jump']
        if not r['latest_covered'] and bound['total'] is not None and 30<bound['total']<=50:
            shortlist.append(dict(batch=r['batch'],index=r['index'],qid=r['qid'],question=r['question'],
                already_planned=r['latest_paid'],minimum_with_existing_reads=bound['required_paid'],
                minimum_total=bound['total'],minimum_from_scratch=r['bounds']['fresh_jump']['required_paid'],
                native_support_ranks=r['raw_support_ranks'],
                source_positions=bound['support_locations'],
                fixed_schedules={b:{mode:r['outcomes'][b]['resume_jump_'+mode] for mode in ['balanced','initial_share']} for b in ['40','50']},
                caveat='Alternative text evidence was already read; missing the official text ID need not imply actual insufficiency.' if r['batch']=='aggregate30' and r['index']==10 else None))
        if not r['latest_covered'] and r['requires_preview_expansion_to50']:
            preview.append(dict(batch=r['batch'],index=r['index'],qid=r['qid'],question=r['question'],
                native_support_ranks=r['raw_support_ranks'],
                additional_existing_filter_blocks=[o for o in bound['obstacles'] if o['reason']!='outside_horizon']))
    interpretation=dict(
        conclusion_zh='131道独立题目中，保留既有读取后有11道未覆盖题在固定跳选顺序下需要31至40条；无题必须41至50条才首次可达。来源配额用标注求最小值，是诊断上限。10道旧题从头跳选在B30内本可覆盖，说明大部分是早期读取位置浪费而非内在总预算不足。',
        cohort={'total':131,'original64':64,'confirmation37':37,'new30':30,'pilot8_deduplicated':True,
                'cached_valid':128,'initial_failure_raw_fallback':3,'latest_plan_coverage':59,
                'ever_archived_any_method_coverage':61,
                'not_a_single_method_efficacy_estimate':'Latest archive mixes versions. Pilot8 overlays earlier37; no best-outcome method chosen per query. Earlier nested pools and offline256 are not additional comparable trials.'},
        no_new_llm_calls=True,metadata_horizon=36,
        evidence_metric='Official text/image support-ID coverage, with common table fixed. No answer accuracy measurement.',
        actual_misses=72,
        resume_order_oracle={'reachable_without_exceeding30':3,'need31_to40':11,'need41_to50':0,
            'note':'All previously selected records remain charged. Within-source priority order fixed; source quotas optimized with gold only for evaluation. Earlier stops are overridden for reachability diagnostics.'},
        deterministic_frozen_continuation={b:{mode:summary['deterministic_coverage'][b]['resume_jump_'+mode]
            for mode in ['balanced','initial_share']} for b in ['30','40','50']},
        deterministic_note='Two separate predeclared source schedules, not per-query best-of. Total includes already covered cases. Initial-share schedule extrapolates cached initial quotas; neither schedule is a fresh B40/B50 LLM judgment. The B30 rows force continuation of previous early stops.',
        candidate_cases=shortlist,
        allocation_example={'batch':'original64','index':61,'already_paid':{'text':5,'image':25},
            'needed':{'text':5,'image':26},'minimum_total':31,
            'finding':'Both frozen schedules miss even atB50 although one additional image would suffice. This is an allocation failure, not absence of reachable evidence. No case-specific fix applied.'},
        extra_preview_candidates=preview,
        preview_note='12 questions have all official supports within native top50 and at least one beyond36. Ten have no other currently visible filter block; two also have a text-low/image-near discard. Extending H36 toH50 has not been executed and does not establish B50 coverage.',
        validation={'independent_ledger_checks':summary['independent_source_ledger_checks'],
            'bound_minimality_and_monotonicity_checks':checks,'unit_tests_passed':2,
            'sealed_choices_before_labels':True,'original_artifacts_unchanged':True},
        recommendation_zh='优先把10道旧题作为固定的跳选回放诊断集，分开报告从头选择与保留既有读取的代价；避免把历史浪费归因于必须增加预算。B40足以覆盖目前固定顺序的全部可恢复上限，B50主要缓解不理想的配额。前36条之外的12题应单独进行候选范围扩展实验，不混入纯预算增益。')
    with (out/'interpretation.json').open('x') as f:
        json.dump(interpretation,f,ensure_ascii=False,indent=2);f.write('\n')
    cfg=ROOT/'configs/mmqa-current-workflow.json';w=a.load(cfg)
    w['latest_jump_budget131_audit']=str((out/'interpretation.json').relative_to(ROOT))
    w['latest_jump_budget131_status']='Complete zero-call offline131-question deduplicated B30/40/50 audit atH36. Latest archived plans59covered;11 misses require31..40 under fixed jump order and ideal source quotas,0 require41..50. Ten of11 fitB30 when jumping from scratch. Frozen balanced/initial-share continuation69/71 covered atB40,70/72 atB50;gold-allocation bound73.12additional native-top50 preview candidates are not evaluatedH50 coverage. No model tuning, no QA claim.'
    cfg.write_text(json.dumps(w,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(shortlist=len(shortlist),preview_candidates=len(preview),additional_checks=checks),ensure_ascii=False))


if __name__=='__main__':main()
