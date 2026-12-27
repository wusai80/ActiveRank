"""Freeze new question order and calibrate a conventional fixed split on old131 only.

No LLM calls, no new-test support labels, no changes to the proposed method.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import prepare_mmqa_offline256 as inventory
from activeprobe.aggregate_once import pack
from mmqa_gpt_native_transport import write,sha

OUT=ROOT/'outputs/mmqa-expansion-validation-20261126'
SEED='mmqa-frozen-method-expansion-20261126-v1'
load=lambda p:json.loads(p.read_text())


def quota(cap,text_target,transfer):
    q={'text':min(text_target,cap['text']),'image':min(30-text_target,cap['image'])}
    if transfer:
        # Transfer only unusable slots, never based on labels or per-case tuning.
        for s in ('text','image'):
            q[s]+=min(30-sum(q.values()),cap[s]-q[s])
    return q


def main(n):
    assert not OUT.exists()
    inventory.OUT=OUT
    seen,texts,exposure_hashes=inventory.inventory()
    train=[dict(qid=q['qid'],question=q['question'],metadata={k:q['metadata'][k] for k in
        ('table_id','text_doc_ids','image_doc_ids','modalities','type')}) for q in inventory.records(ROOT/'data/mmqa/MMQA_train.jsonl.gz')]
    texts|={inventory.norm(q['question']) for q in train if q['qid'] in seen}
    eligible=[q for q in train if set(q['metadata']['modalities'])=={'text','image'}
        and q['metadata']['text_doc_ids'] and q['metadata']['image_doc_ids']
        and q['qid'] not in seen and inventory.norm(q['question']) not in texts]
    eligible.sort(key=lambda q:hashlib.sha256((SEED+':'+q['qid']).encode()).hexdigest())
    chosen=[];unique=set()
    for q in eligible:
        key=inventory.norm(q['question'])
        if key in unique:continue
        unique.add(key);chosen.append(dict(q,index=len(chosen)+1))
        if len(chosen)==n:break
    assert len(chosen)==n
    old_resources=set().union(*(inventory.resources(q) for q in train if q['qid'] in seen))
    OUT.mkdir()
    write(OUT/'questions.json',chosen)
    write(OUT/'inference-questions.json',[{k:q[k] for k in ('qid','index','question')} for q in chosen])
    write(OUT/'sample-lock.json',dict(seed=SEED,selected=n,eligible=len(eligible),registered_qids=len(seen),
        qids=[q['qid'] for q in chosen],unique_tables=len({q['metadata']['table_id'] for q in chosen}),
        shares_prior_resource=sum(bool(inventory.resources(q)&old_resources) for q in chosen),
        type_counts=dict(Counter(q['metadata']['type'] for q in chosen)),
        selection='Fixed hash order; exclude prior IDs and normalized questions including offline256; no label/rank/outcome or reachability filtering; keep all selected cases and failures.',
        qualification='Locally question-unseen official train subset, not resource-disjoint, official held-out test, or pretraining-clean.',
        questions_sha256=sha(OUT/'questions.json'),source_sha256=sha(ROOT/'data/mmqa/MMQA_train.jsonl.gz'),
        exposure_input_hashes=exposure_hashes,new_test_support_labels_read=False))
    source=ROOT/'outputs/mmqa-cache-reuse131-20261126/plans.json';old=load(source)
    plans=[]
    for row in old:
        tl=row['timeline'];cap={s:sum(r['action']=='read' for r in rows) for s,rows in tl.items()}
        selections={}
        for transfer in (False,True):
            for k in range(2,29):
                q=quota(cap,k,transfer)
                selections[f'{k}:{int(transfer)}']=pack(tl,{s:[r['id'] for r in tl[s] if r['action']=='read'][:q[s]] for s in tl})
        assert selections['15:0']==row['baselines']['30']['equal_fixed_prefix']
        plans.append(dict(qid=row['qid'],selections=selections))
    write(OUT/'old131-fixed-plans.json',plans)
    write(OUT/'old131-selection-lock.json',dict(plans_sha256=sha(OUT/'old131-fixed-plans.json'),source_sha256=sha(source)))
    ids={r['qid'] for r in old}
    gold={q['qid']:q['supporting_context'] for q in inventory.records(ROOT/'data/mmqa/MMQA_train.jsonl.gz') if q['qid'] in ids}
    scores=[]
    for transfer in (False,True):
        for k in range(2,29):
            score=0;paid=0
            for p in plans:
                sel=p['selections'][f'{k}:{int(transfer)}']
                score+=all(e['doc_id'] in sel['selected_doc_ids'][e['doc_part']] for e in gold[p['qid']] if e['doc_part'] in ('text','image'))
                paid+=sum(sel['paid_counts'].values())
            scores.append(dict(text_target=k,image_target=30-k,capacity_transfer=transfer,covered=score,planned_records=paid))
    best=min([s for s in scores if s['capacity_transfer']],key=lambda s:(-s['covered'],abs(s['text_target']-15),s['text_target']))
    write(OUT/'old131-fixed-calibration.json',dict(questions=131,scores=scores,selected_for_new_test=best,
        tie_break='Maximum old131 complete-support coverage, then nearest15+15, then fewer text slots.',
        scope='One global ratio selected on development questions only. Not per-query oracle, not a trained model. Full method unchanged. Report new100 results separately.',
        new_test_labels_used=False,new_model_calls=0))
    manifest=ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json'
    for p,h in load(manifest)['hashes'].items():assert sha(ROOT/p)==h,p
    write(OUT/'preparation-status.json',dict(status='sample_and_fixed_baseline_locked',questions=n,new_model_calls=0,
        inference_started=False,baseline_selected=best,frozen_method_manifest_sha256=sha(manifest),
        pending=['Seal external baseline implementations and input/cost contracts','Assemble common corpus/assets and rankings','Run same-model evaluation; score all cases after sealing selections']))
    print(json.dumps(dict(sample=load(OUT/'sample-lock.json')|{'exposure_input_hashes':'omitted'},best_fixed=best),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=100);main(p.parse_args().count)
