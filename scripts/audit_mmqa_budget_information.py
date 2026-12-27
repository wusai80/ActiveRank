"""Cost/benefit audit of frozen allocations, not a new information-gain model."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inspect_mmqa_library_structure import records, DEV, sha
from mmqa_need_guided import save

SOURCE=ROOT/'outputs/mmqa-text-image-budget-20261117'
RANKS=ROOT/'outputs/mmqa-allocation-suitability-20261117/rankings.json'
OUT=ROOT/'outputs/mmqa-budget-information-20261117'
LIBS=('text','image')


def load(path):return json.loads(Path(path).read_text())


def selected(rank,quota):
    return set(rank['text'][:quota['text']]+rank['image_clip'][:quota['image']])


def main():
    assert not OUT.exists()
    for name,digest in load(SOURCE/'delivery-manifest.json').items():assert sha(SOURCE/name)==digest,name
    save(OUT/'protocol.json',{
        'scope':'Posthoc structural and planned-context cost audit on the existing84 questions. Prior6/8 coverage counts already known. No new LLM calls or allocation algorithm.',
        'budget_units':{'answer_context':'Number of records intended for the answer reader. The old experiment actually ran no readers.',
                        'selector_preview':'Two full native texts plus two images per query already consumed by the selector.',
                        'unique_exposed_record_proxy':'Union of preview and intended reader records, max(2,k_text)+max(2,k_image). Not token, money, retrieval, or reasoning cost.',
                        'summed_processing_record_proxy':'4 preview records plus B reader records; repeated viewing counted twice, only a planned proxy.'},
        'metrics':['Paired actual annotation-ID coverage changes from6 to8','New/lost individual annotated supports, separately from all-support completeness','Hindsight budget frontier with per-source horizon8','Ranks until the next annotated support after preview2'],
        'no_false_information_claim':'A document absent from support annotations need not be useless. Full-support completeness is an AND threshold by construction and cannot itself prove semantic synergy or nonconcave information gain.',
        'oracle_boundary':'Depth labels used only for audit frontiers/slack, never passed to or substituted for the original LLM quotas. A support-complete oracle is not an answer-quality oracle.',
        'inputs':{str(p):sha(p) for p in [SOURCE/'delivery-manifest.json',SOURCE/'evaluation/results.json',RANKS,DEV,Path(__file__)]}})
    old=load(SOURCE/'evaluation/results.json');ranks=load(RANKS)
    gold={q['qid']:q for q in records(DEV)}
    rows=[]
    for row in old:
        qid=row['qid'];q=gold[qid];rank=ranks[qid]
        supports={lib:{s['doc_id'] for s in q['supporting_context'] if s['doc_part']==lib} for lib in LIBS}
        all_support=set().union(*supports.values())
        positions={lib:{d:i+1 for i,d in enumerate(rank['text' if lib=='text' else 'image_clip'])} for lib in LIBS}
        sr={lib:sorted(positions[lib][d] for d in supports[lib]) for lib in LIBS}
        assert [max(sr[lib]) for lib in LIBS]==row['depths']
        preview=selected(rank,{'text':2,'image':2})
        result={'qid':qid,'question':row['question'],'group':row['group'],'support_ranks':sr,
                'minimum_required_depths_audit_only':row['depths'],'budgets':{},'structural':{}}
        sets={}
        for budget in (6,8):
            quota=row['budgets'][str(budget)]['allocations']['llm_with_prior'];docs=selected(rank,quota);sets[budget]=docs
            assert len(docs)==budget
            covered=all_support<=docs
            assert covered==row['budgets'][str(budget)]['covered']['llm_with_prior']
            result['budgets'][str(budget)]={'quota':quota,'all_support':covered,'annotated_supports':len(docs & all_support),
                'unique_exposed_proxy':len(docs|preview),'preview_records_not_retained':len(preview-docs),
                'summed_processing_proxy':len(docs)+len(preview),
                'hindsight_context_slack_if_covered':budget-sum(row['depths']) if covered else None}
        result['transition_6_to_8']={'nested_context':sets[6]<=sets[8],
            'added_records':len(sets[8]-sets[6]),'removed_records':len(sets[6]-sets[8]),
            'new_annotated_supports':len((sets[8]-sets[6]) & all_support),
            'lost_annotated_supports':len((sets[6]-sets[8]) & all_support),
            'all_support_gain':not all_support<=sets[6] and all_support<=sets[8],
            'all_support_loss':all_support<=sets[6] and not all_support<=sets[8]}
        for lib in LIBS:
            unseen=[n for n in sr[lib] if n>2]
            nxt=min(unseen) if unseen else None
            result['structural'][lib]={'head_complete':max(sr[lib])<=2,
                'next_annotated_support_rank':nxt,'zero_next_step_but_later_annotation_by8':nxt is not None and 3<nxt<=8,
                'nonannotated_steps_before_next_support':nxt-3 if nxt is not None and nxt<=8 else None,
                'all_support_recoverable_by8':2<max(sr[lib])<=8}
        result['structural']['both_sources_incomplete_at2']=all(max(sr[lib])>2 for lib in LIBS)
        result['structural']['both_sources_incomplete_and_jointly_feasible_at8']=all(max(sr[lib])>2 for lib in LIBS) and sum(row['depths'])<=8
        rows.append(result)
    summary={'questions':84,'new_llm_calls':0,'answer_reader_calls':0,'budgets':{},'transition_6_to_8':{},'annotation_structure':{}}
    for b in (6,8):
        rr=[r['budgets'][str(b)] for r in rows]
        summary['budgets'][str(b)]={'planned_reader_records':84*b,'all_support_covered':sum(r['all_support'] for r in rr),
            'annotated_support_occurrences_covered':sum(r['annotated_supports'] for r in rr),
            'planned_unique_exposure_records':sum(r['unique_exposed_proxy'] for r in rr),
            'planned_summed_processing_records':sum(r['summed_processing_proxy'] for r in rr),
            'queries_preview_not_fully_retained':sum(r['preview_records_not_retained']>0 for r in rr),
            'preview_records_not_retained':sum(r['preview_records_not_retained'] for r in rr),
            'hindsight_slack_among_covered':sum(r['hindsight_context_slack_if_covered'] for r in rr if r['all_support']),
            'warning':'Hindsight slack is not validated safe savings: labels known after inference, unannotated records may help, and no answer readers ran.'}
    ts=[r['transition_6_to_8'] for r in rows]
    summary['transition_6_to_8']={k:sum(t[k] for t in ts) for k in ts[0]}
    summary['transition_6_to_8']['extra_planned_reader_records']=84*2
    net=summary['transition_6_to_8']['all_support_gain']-summary['transition_6_to_8']['all_support_loss']
    summary['transition_6_to_8']['extra_records_per_net_added_complete_query']=168/net if net>0 else None
    for lib in LIBS:
        rr=[r['structural'][lib] for r in rows]
        summary['annotation_structure'][lib]={'head_complete':sum(r['head_complete'] for r in rr),
            'recoverable_by8':sum(r['all_support_recoverable_by8'] for r in rr),
            'next_step_has_no_annotation_but_later_by8_does':sum(r['zero_next_step_but_later_annotation_by8'] for r in rr),
            'next_support_rank_histogram_within8':dict(Counter(r['next_annotated_support_rank'] for r in rr if r['next_annotated_support_rank'] is not None and r['next_annotated_support_rank']<=8))}
    summary['annotation_structure']['both_incomplete_at2']=sum(r['structural']['both_sources_incomplete_at2'] for r in rows)
    summary['annotation_structure']['both_incomplete_but_jointly_feasible_at8']=sum(r['structural']['both_sources_incomplete_and_jointly_feasible_at8'] for r in rows)
    frontiers=[]
    for b in range(2,17):
        lo,hi=max(1,b-8),min(8,b-1)
        static={k:sum(r['minimum_required_depths_audit_only'][0]<=k and r['minimum_required_depths_audit_only'][1]<=b-k for r in rows) for k in range(lo,hi+1)}
        best=max(static.values())
        oracle=sum(max(r['minimum_required_depths_audit_only'])<=8 and sum(r['minimum_required_depths_audit_only'])<=b for r in rows)
        frontiers.append({'budget':b,'per_source_horizon':8,'posthoc_best_static_covered':best,
                          'posthoc_best_static_text_quotas':[k for k,v in static.items() if v==best],
                          'oracle_covered':oracle,'allocation_headroom':oracle-best})
    save(OUT/'per-question-audit.json',rows);save(OUT/'summary.json',summary);save(OUT/'hindsight-frontiers.json',frontiers)
    save(OUT/'next-protocol.json',{
        'status':'Design specification, not executed; no new success claim.',
        'objective':'LLM chooses a joint prefix quota vector under a reader-context budget cap, using estimated task-specific benefit and uncertainty. No local quota override or exhaustive quota enumeration.',
        'joint_not_additive':'Use G(k_vector | question,E), where E contains only evidence retained for the answer reader. Separate-source U_s curves are conditional slices of G, not independent benefits to be summed. Prefix feasibility and source caps remain explicit.',
        'benefit_definition':'Expected reduction in downstream task loss or probability of resolving required evidence needs. Do not label an arbitrary weighted coverage formula as measured mutual information.',
        'abstract_forecast':'Head sufficiency probabilities, required information gaps, coarse depth-block recovery probabilities/uncertainty, and dependencies between needs. No pointwise reranking or invented exact future-document identities.',
        'stop_rule':'sum(cost_s(k_s)) <= B, not equality. Stopping must trade reduced cost against lost answer/evidence coverage. No arbitrary fixed confidence threshold chosen on these84 cases.',
        'cost_ledger':['reader context records as the first reproducible budget unit','selector preview records separately','selector and reader token usage and calls separately when actually run','modality-specific cost weights only if measured or explicitly declared; do not invent image-to-text equivalence'],
        'decision_owner':'LLM emits final quotas and optional unused budget. Statistical forecasts remain advisory; existing sigmoid/local-optimizer method is not silently reused as the decision maker.',
        'evaluation':['Same-budget paired answer quality and annotated-support coverage reported separately','Same-quality achieved cost using preregistered target quality/tolerance','Full sample, not only oracle-feasible queries','Probability scoring for head sufficiency versus conditional tail recovery separately','Do not infer genuine synergy from all-support AND thresholds','Count selector overhead, retries, invalid outputs and unsuccessful questions'],
        'comparators':['Strong fixed quota fit on separate document groups','Existing direct LLM budget chooser with the same preview and context cap','Any stop/curve variant must have equal information access and separately accounted inference cost'],
        'progression_gate':'First demonstrate useful held-out recovery/benefit forecasting. Current score-shape and simple tail-calibration tests did not pass that gate. Do not launch another expensive curve-prompt batch just because a utility equation is available.',
        'data_status':'These84 queries are exposed development data. A confirmatory experiment requires independent document groups not used for method selection. No additional dataset acquisition or model calls performed here.'})
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
