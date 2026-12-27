"""Continue after a semantic failure, without repairing/resampling the response.

All10 remain assigned. Report paired valid-subset and full-batch availability
separately. Frozen thresholds and original inference source remain unchanged.
"""
from mmqa_locked_filter_transfer10 import *
import mmqa_locked_filter_transfer10 as base
import mmqa_locked_filter_transfer10_resume as recovery

EVAL=OUT/'valid-subset'
AMENDMENT=OUT/'protocol-amendment-continue-semantic-failure.json'

def evaluate_valid(p):
    import numpy as np
    status('local_filter_evaluation',initials_ready=len(p['questions']),new_calls=len(list((OUT/'calls').glob('*/validated.json'))))
    matcher=LocalNeedMatcher()
    ranks,catalogs,receipts,tables=engine.resources()
    raw=load(engine.POOL/'image-embeddings.json');matrix=np.asarray(raw['image_embeddings'],dtype=np.float64)
    matrix/=np.linalg.norm(matrix,axis=1,keepdims=True)
    vectors={did:matrix[i] for i,did in enumerate(raw['image_ids'])}
    cfg=load(OUT/'allocator-config.json');cfg['metadata_horizon']=36
    selections=[];profiles=[]
    for q in p['questions']:
        qid=q['qid'];a=deepcopy(load(OUT/'initial'/(qid+'.json')));a['state']['total_candidate_budget']=30
        order={'text':ranks[qid]['text'],'image':ranks[qid]['image_clip']}
        preview=engine.app.make_preview(order,catalogs,{'text':2,'image':2},30,q['question'],tables[qid],horizon=36)
        a['preview']=engine.old.previous.prior.reuse.features({'cheap_metadata_preview':preview},a['state']['requirements'])
        a['plan']=plan_static(a['state'],a['parameters'],a['preview'],cfg)
        write(EVAL/'allocations-b30'/(qid+'.json'),a)
        records={s:[dict(id=('T' if s=='text' else 'I')+f'{k:02d}',rank=k,doc_id=did,title=catalogs[s][did]['title'],
                        **({'content':catalogs[s][did]['text']} if s=='text' else {}))
                    for k,did in enumerate(order[s][:36],1)] for s in order}
        ih={};iv={}
        for r in records['image']:
            source=receipts[r['doc_id']];path=engine.canonical_image(r['doc_id'],source['path'],source['sha256'])
            ih[r['id']]=sha(path);iv[r['id']]=vectors[r['doc_id']]
        notes=[dict(id='original_question',text=q['question'])]+[
            dict(id=r['id'],text=r.get('question_span','')+' '+r.get('relation',''))
            for r in a['state']['requirements'] if r['kind']!='computation' and 'text' in r['sources']]
        bound={title_key(t) for h in a['parameters']['hypotheses'].values() for params in h.values() for t in params['entity_titles']}
        protected_ranks={r['rank'] for r in a['preview']['text'] if r.get('table_match_count',0) or r.get('title_mentioned_in_question',False)
                         or r.get('same_title_as_observed') or title_key(r['title']) in bound}
        protected={r['id'] for r in records['text'] if r['rank'] in protected_ranks}
        details=[dict(id=r['id'],rank=r['rank'],per_need=matcher.score(r['content'],notes),protected=r['id'] in protected) for r in records['text']]
        scores={r['id']:max(r['per_need'].values()) for r in details};profiles.append(dict(**q,notes=notes,scores=details))
        for arm,quota in [('frozen_initial',a['plan']['quotas']),('uniform_15_15',dict(text=15,image=15))]:
            selections.append(dict(**q,arm=arm,policy='unfiltered',paid_counts=quota,
                selected_doc_ids={s:order[s][:quota[s]] for s in order},text_selection=None,image_selection=None))
            for policy,low in [('primary_0.30',.30),('secondary_0.35',.35)]:
                t=fill_text(records['text'],2,quota['text'],scores,protected,near=.95,low=low)
                i=fill_image_quota(records['image'],ih,iv,2,quota['image'],threshold=.995)
                selected={s:[order[s][int(eid[1:])-1] for eid in part['evidence_ids']] for s,part in [('text',t),('image',i)]}
                paid=dict(text=t['paid_count'],image=i['paid_count']);assert sum(paid.values())<=30
                selections.append(dict(**q,arm=arm,policy=policy,paid_counts=paid,selected_doc_ids=selected,
                                       text_selection=t,image_selection=i))
        print(json.dumps({'index':q['index'],'filter_selections_frozen':True}),flush=True)
    write(EVAL/'profiles.json',profiles);write(EVAL/'selections.json',selections)
    write(EVAL/'selection-lock.json',tree(EVAL))
    ids={q['qid'] for q in p['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q for line in f if (q:=json.loads(line))['qid'] in ids}
    baselines={(r['qid'],r['arm']):r for r in selections if r['policy']=='unfiltered'}
    results=[]
    for r in selections:
        gold={s:{e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part']==s} for s in ('text','image')}
        b=baselines[r['qid'],r['arm']];by_source={}
        for s in gold:
            picked=set(r['selected_doc_ids'][s]);old=set(b['selected_doc_ids'][s]);order=ranks[r['qid']]['image_clip' if s=='image' else s]
            part=r[s+'_selection'];decisions=part['decisions'] if part else []
            by_source[s]=dict(hits=len(picked&gold[s]),total=len(gold[s]),covered=gold[s]<=picked,
                gained_ranks=[order.index(d)+1 for d in sorted((picked-old)&gold[s])],
                lost_ranks=[order.index(d)+1 for d in sorted((old-picked)&gold[s])],
                discarded_support=[d for d in decisions if d['action'] in ('near_discard','low_match_discard') and order[d['rank']-1] in gold[s]],
                skips=sum(d['action']!='read' for d in decisions))
        results.append(dict(index=r['index'],qid=r['qid'],arm=r['arm'],policy=r['policy'],
            covered=all(v['covered'] for v in by_source.values()),
            baseline_covered=all(gold[s]<=set(b['selected_doc_ids'][s]) for s in gold),
            paid=sum(r['paid_counts'].values()),sources=by_source))
    summary={}
    for arm,policy in sorted({(r['arm'],r['policy']) for r in results}):
        part=[r for r in results if (r['arm'],r['policy'])==(arm,policy)]
        summary[arm+'/'+policy]=dict(n=len(part),covered=sum(r['covered'] for r in part),paid=sum(r['paid'] for r in part),
            wins=[r['index'] for r in part if r['covered'] and not r['baseline_covered']],
            losses=[r['index'] for r in part if not r['covered'] and r['baseline_covered']],
            sources={s:dict(hits=sum(r['sources'][s]['hits'] for r in part),total=sum(r['sources'][s]['total'] for r in part),
                skips=sum(r['sources'][s]['skips'] for r in part),
                support_discard_questions=[r['index'] for r in part if r['sources'][s]['discarded_support']]) for s in ('text','image')})
    write(EVAL/'results.json',results);write(EVAL/'summary.json',summary)
    for name,digest in load(EVAL/'selection-lock.json').items():assert sha(EVAL/name)==digest
    for name,digest in p['input_hashes'].items():assert sha(Path(name))==digest
    write(EVAL/'audit.json',dict(new_llm_calls=len(list((OUT/'calls').glob('*/validated.json'))),
        reused_gpt_initials=3,source_hashes_unchanged=True,selection_frozen_before_labels=True,
        calibration_question_overlap=0,all10_included=False,thresholds_reselected=False,
        fresh_dynamic_run=False,final_answer_accuracy_measured=False))
    status('valid_subset_evaluated',initials_ready=len(p['questions']),summary=summary)
    print(json.dumps(summary),flush=True)


def amend():
    assert not AMENDMENT.exists() and not EVAL.exists()
    p=load(OUT/'protocol.json')
    for f,h in p['input_hashes'].items(): assert sha(Path(f))==h
    failure=load(OUT/'failures/S32N.json')
    assert failure['error']=='Unanchored requirement'
    assert (OUT/'calls/S32N/validated.json').exists()
    assert not (OUT/'initial/79c749e50eba95f72ffaaba525e472a8.json').exists()
    write(AMENDMENT,dict(authorization='User requested continued execution after the prior run.',
        code_sha256=sha(Path(__file__)), original_protocol_sha256=sha(OUT/'protocol.json'),
        recovery_amendment_sha256=sha(recovery.AMENDMENT),
        failure_hashes={str(f.relative_to(OUT)):sha(f) for f in list((OUT/'failures').glob('*.json'))+list((OUT/'semantic-blocks').glob('*.json'))},
        original_semantic_response_sha256=sha(OUT/'calls/S32N/validated.json'),
        policy='Known or subsequent semantic initial failures are retained and skipped without new model calls for that question; continue untouched questions. Stop on transport failure. Do not substitute questions or repair outputs.',
        reporting='Paired filter effect uses all valid initial states, with denominator explicit. Assigned denominator stays10; failed pipelines contribute no successful pipeline coverage. Independently report uniform15+15 on all10. No proxy initial state fabricated.',
        max_total_cli_attempts_including_archived=15,threshold_changes=False,
        current_outcomes_read=False))
    status('ready_to_continue',initials_ready=5,semantic_failures=1)


def report_full_batch(p, valid, failed):
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q for line in f if (q:=json.loads(line))['qid'] in {q['qid'] for q in p['questions']}}
    baselines=load(EVAL/'full-batch-baseline-selections.json')
    baseline_rows=[]
    for r in baselines:
        gold={s:{x['doc_id'] for x in labels[r['qid']]['supporting_context'] if x['doc_part']==s} for s in ('text','image')}
        coverage={s:gold[s]<=set(r['selected_doc_ids'][s]) for s in gold}
        baseline_rows.append(dict(**r,covered=all(coverage.values()),source_covered=coverage))
    paired=load(EVAL/'summary.json');assigned=len(p['questions'])
    summary=dict(assigned_questions=assigned,valid_initials=len(valid),semantic_failures=failed,
        paired_valid_subset=paired,
        full_batch_pipeline={k:dict(assigned=assigned,successful_pipeline_covered=v['covered'],
                                    valid_initials=len(valid),failed_initials=len(failed)) for k,v in paired.items()},
        independent_uniform_baseline=dict(n=assigned,covered=sum(r['covered'] for r in baseline_rows),paid=30*assigned),
        thresholds=p['primary'],secondary=p['secondary_sensitivity_only'],new_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),
        total_cli_attempts=len(list((OUT/'calls').glob('*/started.json')))+len(list((OUT/'transport-attempt-archive').glob('*/started.json'))),
        valid_subset_is_completion_selected=True,final_answer_accuracy_measured=False)
    write(EVAL/'full-batch-baseline-results.json',baseline_rows)
    write(OUT/'summary.json',summary)
    for f,h in load(EVAL/'selection-lock.json').items(): assert sha(EVAL/f)==h
    status('complete_with_semantic_failures',assigned=assigned,initials_ready=len(valid),semantic_failures=len(failed),summary_file='summary.json')
    print(json.dumps(summary),flush=True)


def run():
    amendment=load(AMENDMENT);p=load(OUT/'protocol.json')
    assert sha(Path(__file__))==amendment['code_sha256']
    assert sha(OUT/'protocol.json')==amendment['original_protocol_sha256']
    assert sha(recovery.AMENDMENT)==amendment['recovery_amendment_sha256']
    for f,h in amendment['failure_hashes'].items(): assert sha(OUT/f)==h
    for f,h in p['input_hashes'].items(): assert sha(Path(f))==h
    for f,h in load(OUT/'prepared-lock.json').items(): assert sha(OUT/f)==h
    recover=load(recovery.AMENDMENT)
    assert sha(Path(recovery.__file__))==recover['code_sha256']
    assert tree(recovery.ARCHIVE)==recover['original_failure_hashes']
    recovery.eligible(recovery.ARCHIVE)
    native.call=recovery.call
    valid=[];failed=[];cfg=load(OUT/'allocator-config.json')
    try:
        for q in p['questions']:
            blocked=OUT/'semantic-blocks'/(q['qid']+'.json')
            if blocked.exists():
                failed.append(load(blocked));continue
            a=engine.initial(q,p,cfg)
            if a is None:
                assert blocked.exists()
                failed.append(load(blocked));continue
            valid.append(q)
        assert len(valid)+len(failed)==10
        write(EVAL/'assigned-outcomes-before-grading.json',dict(assigned=p['questions'],valid=valid,semantic_failures=failed,
              amendment_sha256=sha(AMENDMENT),initial_hashes={q['qid']:sha(OUT/'initial'/(q['qid']+'.json')) for q in valid}))
        ranks=load(OUT/'rankings.json')
        write(EVAL/'full-batch-baseline-selections.json',[dict(**q,selected_doc_ids=dict(text=ranks[q['qid']]['text'][:15],image=ranks[q['qid']]['image_clip'][:15])) for q in p['questions']])
        evaluate_valid(dict(p,questions=valid))
        report_full_batch(p,valid,failed)
    except Exception as exc:
        status('blocked',error=str(exc),initials_ready=len(list((OUT/'initial').glob('*.json'))),
               semantic_failures=len(list((OUT/'semantic-blocks').glob('*.json'))),valid_new_calls=len(list((OUT/'calls').glob('*/validated.json'))))
        print(json.dumps({'blocked':str(exc)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['amend','run'])
    args=parser.parse_args();base.bind();globals()[args.command]()

