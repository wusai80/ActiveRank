"""Freeze all remaining directly resource-disjoint text/image questions.

Selection uses only question IDs/text and native modality/resource metadata.
No gold-support inspection, retrieval-outcome screening, or model calls.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import prepare_mmqa_offline256 as inventory_module

OUT=ROOT/'outputs/mmqa-confirmation37-preparation-20261125'
BASE=ROOT/'outputs/mmqa-offline256-pool-20261125'
SEED='mmqa-resource-disjoint-confirmation-20261125-v1'


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
    with gzip.open(p,'rt') as f:
        for line in f:yield json.loads(line)
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists()
    # Include the former256 pool in the conservative exposure inventory.
    inventory_module.OUT=OUT
    seen,texts,exposure_hashes=inventory_module.inventory()
    train=[dict(qid=q['qid'],question=q['question'],metadata={k:q['metadata'][k]
        for k in ('table_id','text_doc_ids','image_doc_ids','modalities')})
        for q in records(ROOT/'data/mmqa/MMQA_train.jsonl.gz')]
    texts|={inventory_module.norm(q['question']) for q in train if q['qid'] in seen}
    old_resources=set().union(*(inventory_module.resources(q) for q in train if q['qid'] in seen))
    unseen=[q for q in train if set(q['metadata']['modalities'])=={'text','image'}
        and q['qid'] not in seen and inventory_module.norm(q['question']) not in texts]
    eligible=[q for q in unseen if not inventory_module.resources(q)&old_resources]
    eligible.sort(key=lambda q:hashlib.sha256((SEED+':'+q['qid']).encode()).hexdigest())
    assert len(eligible)==37,'Inventory changed: audit population before freezing, never silently resize.'
    assert len({inventory_module.norm(q['question']) for q in eligible})==len(eligible)
    chosen=[dict(q,index=i+1) for i,q in enumerate(eligible)]
    for q in chosen:assert inventory_module.resources(q).isdisjoint(old_resources)
    OUT.mkdir()
    write('exposure-registry.json',dict(seen_qids=sorted(seen),normalized_questions=sorted(texts),input_hashes=exposure_hashes))
    write('questions.json',chosen)
    write('inference-questions.json',[{k:q[k] for k in ('index','qid','question')} for q in chosen])
    write('sample-lock.json',dict(seed=SEED,qids=[q['qid'] for q in chosen],selected_count=len(chosen),
        seen_qid_count=len(seen),question_unseen_count=len(unseen),common_table_count=len({q['metadata']['table_id'] for q in chosen}),
        labels_or_retrieval_scores_used=False,new_llm_calls=0,
        selection='All37 eligible cases; hash order affects execution order only. No evidence depth, coverage or method outcome filtering.',
        qualification='Question/text-disjoint and zero direct native metadata resource overlap with registered prior train questions. Not a claim of global transitive-component isolation, pretraining cleanliness or absence of corpus-wide document exposure. Several new questions share resources with each other.'))
    # Prepare catalog union with the existing256 corpus; do not rank or inspect
    # supporting labels at preparation time.
    text={r['id']:r for r in load(BASE/'text-catalog.json')}
    image={r['id']:r for r in load(BASE/'image-catalog.json')}
    old_t=set(text);old_i=set(image)
    needed_t={i for q in chosen for i in q['metadata']['text_doc_ids']}
    needed_i={i for q in chosen for i in q['metadata']['image_doc_ids']}
    for d in records(ROOT/'data/mmqa/MMQA_texts.jsonl.gz'):
        if d['id'] in needed_t and d['id'] not in text:
            text[d['id']]=dict(d,library='text',text=d['title']+'\n'+d['text'],entity_key=inventory_module.entity_key(d['title'],d['url']))
    for d in records(ROOT/'data/mmqa/MMQA_images.jsonl.gz'):
        if d['id'] in needed_i:image.setdefault(d['id'],d)
    assert needed_t<=text.keys() and needed_i<=image.keys()
    write('text-catalog.json',[text[k] for k in sorted(text)])
    write('image-catalog.json',[image[k] for k in sorted(image)])
    table_ids={q['metadata']['table_id'] for q in chosen}
    tables=[t for t in records(ROOT/'data/mmqa/MMQA_tables.jsonl.gz') if t['id'] in table_ids]
    assert {t['id'] for t in tables}==table_ids
    write('common-tables.json',tables)
    original=load(ROOT/'outputs/mmqa-wide64-dynamic-20261124/protocol.json')
    protocol=dict(status='prepared_not_running',n=37,budget=30,metadata_horizon=36,initial_paid=dict(text=2,image=2),
        source_queues='Original-query BM25 texts and CLIP images; same frozen rankings for all arms. Lock before evaluating support labels.',
        model=original['model'],effort=original['effort'],
        methods={
            'initial_llm_conditioned':'Reuse original v4: two fresh shared initial needs/parameter calls, deterministic B30/H36 rebase, then initial-only frozen allocator. This is NOT direct numeric top-k output by the LLM.',
            'dynamic_llm_conditioned':'Same shared initial state and original v4 allocator, at most2fresh feedback calls after2and6additional paid records; original filtering and irreversible ledger retained. Abandoned event-trigger policy excluded.',
            'simple_open_source_gate':'From same initial state, positive open-need source affinity becomes1 and absent demand0. Neutral if no open retrievable need. B30 proportional head, no graded need counts, no feedback, no extra calls.',
            'equal_reference':'15text+15image with same deterministic filters; respect retained capacity; report early-stop and selected-cost differences explicitly.'},
        common_config=original['config'],new_model_calls_so_far=0,
        future_call_bound=dict(shared_initial=74,additional_feedback_max=74,total_max=148,
                               verified_no_output_retries_max=4,attempts_max=152),
        scoring='All annotated text/image support selected. No answer accuracy claim and no final reader calls. Primary paired outcomes across all37; report both-open and one-open strata descriptively. Cost: actual calls/tokens and selected paid evidence, shared initial costs counted once.',
        failure_policy='Keep every assigned query. Initial contract failure gives all arms same raw15+15 fallback. Feedback contract failure retains last valid plan. No semantic repair/resampling; transport failure stops dispatch pending diagnosis.',
        inference_allowlist=['index','qid','question','public source evidence','native title/rank/source preview','shared original table','same-question prior valid model state'],
        forbidden_inputs=['answers','support labels','intermediate answers','pseudo-language question','wiki answer entities','gold depths','evaluation results'],
        status_limits='Catalogs and protocol prepared only. Additional images, embeddings, rankings and runner integration remain; no model invocation or new result exists. Backend availability not checked.',
        frozen_code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/mmqa_wide64_dynamic.py',
            ROOT/'activeprobe/source_importance_probe.py',ROOT/'activeprobe/source_depth_probe.py',ROOT/'configs/need-conditioned-dependencies-v4.json']})
    write('protocol.json',protocol)
    summary=dict(status='prepared_not_running',questions=37,question_unseen_pool=len(unseen),tables=len(tables),
        direct_prior_resource_overlaps=0,new_text_records=len(set(text)-old_t),new_image_records=len(set(image)-old_i),
        total_text_records=len(text),total_image_records=len(image),new_llm_calls=0,
        remaining=['Fetch and verify added original images','Encode added images and freeze original-query rankings',
                   'Integrate and validate three-arm runner against frozen methods','Execute bounded same-model experiment','Evaluate after inference lock'])
    write('summary.json',summary)
    write('preparation-lock.json',dict(hashes={p.name:sha(p) for p in sorted(OUT.glob('*.json'))},
        source_train_sha256=sha(ROOT/'data/mmqa/MMQA_train.jsonl.gz'),
        support_labels_used=False,all_selected_resource_checks_passed=True))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
