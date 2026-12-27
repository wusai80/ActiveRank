"""Freeze code, exposure exclusions, and a question-disjoint sample; no inference."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib, json, shutil, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import prepare_mmqa_offline256 as inv
OUT=ROOT/'outputs/ease-independent100-freeze-20261205'
SEED='ease-frozen-multimodal-independent100-20261205-v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')

def main():
    assert not OUT.exists(), 'Never replace an already frozen sample'
    inv.OUT=OUT
    seen,texts,oldhashes=inv.inventory()
    extra={p for p in (ROOT/'outputs').rglob('*.json') if
           p.name.lower() in {'inference-questions.json','sample.json','sample100.json','sample30.json','sample20.json','exposure-registry.json'}
           or (('question' in p.name.lower() or 'sample' in p.name.lower()) and p.parent.parent==ROOT/'outputs')}
    def walk(x):
        if isinstance(x,dict):
            if isinstance(x.get('qid'),str):seen.add(x['qid'])
            if isinstance(x.get('question'),str):texts.add(inv.norm(x['question']))
            for k,v in x.items():
                if k in ('qids','seen_qids') and isinstance(v,list):seen.update(y for y in v if isinstance(y,str))
                elif k in ('normalized_questions','normalized_question_texts') and isinstance(v,list):texts.update(y for y in v if isinstance(y,str))
                elif isinstance(v,(dict,list)):walk(v)
        elif isinstance(x,list):
            for v in x:walk(v)
    extra_hashes={}
    for p in sorted(extra):
        try: x=json.loads(p.read_text())
        except (ValueError,UnicodeError):continue
        walk(x);extra_hashes[str(p.relative_to(ROOT))]=sha(p)
    datasets={}
    for split in ['train','dev']:
        datasets[split]=[dict(qid=q['qid'],question=q['question'],metadata={k:q['metadata'][k] for k in
            ['table_id','text_doc_ids','image_doc_ids','modalities','type']}) for q in inv.records(ROOT/f'data/mmqa/MMQA_{split}.jsonl.gz')]
    allq=sum(datasets.values(),[])
    texts|={inv.norm(q['question']) for q in allq if q['qid'] in seen}
    def eligible(q):return (set(q['metadata']['modalities'])=={'text','image'} and q['metadata']['text_doc_ids']
        and q['metadata']['image_doc_ids'] and q['qid'] not in seen and inv.norm(q['question']) not in texts)
    candidates={s:[q for q in rows if eligible(q)] for s,rows in datasets.items()}
    assert len(candidates['train'])>=100
    OUT.mkdir()
    # Snapshot before choosing the sample. Includes the implementation and prompts,
    # not model weights or secrets. A future fresh-input adapter needs separate parity checks.
    files=set()
    for folder,pattern in [('activeprobe','*.py'),('scripts','*.py'),('prompts','*.txt')]:
        files.update((ROOT/folder).glob(pattern))
    for path in ['outputs/mmqa-best400-run-20261203/protocol.json',
                 'outputs/mmqa-validation300-run-20261130/protocol.json',
                 'outputs/mmqa-validation300-run-20261130/legacy-initial-config.json',
                 'outputs/mmqa-streaming-scan-limits400-20261204/protocol.json',
                 'outputs/mmqa-gme-baseline-input-pilot-20261127/frontend-contract.json',
                 'upstream/rag-baseline-sources-20261126/manifest.json']:
        files.add(ROOT/path)
    source_hashes={}
    for f in sorted(files):
        rel=f.relative_to(ROOT);target=OUT/'snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(f,target);source_hashes[str(rel)]=sha(target)
    old=json.loads((ROOT/'outputs/mmqa-best400-run-20261203/protocol.json').read_text())
    save('implementation-freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),files=source_hashes,
        config=old['config'],model=old['model'],effort=old['effort'],budget=30,scan_horizon=800,
        llm_metadata_horizon=36,initial_observation_per_source=2,feedback_checkpoint_records=8,
        quota_policy='Initial question-conditioned local quotas; no post-feedback quota revision',
        status='Frozen reference components, not an end-to-end fresh100 runner',
        transfer_gate='Fresh-input H800 orchestration must reproduce archived400 selections before running new questions; no policy tuning allowed'))
    save('exposure-registry.json',dict(seen_qids=sorted(seen),normalized_questions=sorted(texts),
        legacy_contributing_files=oldhashes,additional_scanned_files=extra_hashes,
        scope='Conservative available local task records, not proof of absence from every external interaction or model pretraining'))
    ordered=sorted(candidates['train'],key=lambda q:hashlib.sha256((SEED+':'+q['qid']).encode()).hexdigest())
    chosen=[];unique=set()
    for q in ordered:
        key=inv.norm(q['question'])
        if key in unique:continue
        unique.add(key);chosen.append(dict(q,index=len(chosen)+1))
        if len(chosen)==100:break
    assert len(chosen)==100 and not seen&{q['qid'] for q in chosen}
    prior=[q for q in allq if q['qid'] in seen or inv.norm(q['question']) in texts]
    prior_tables={q['metadata']['table_id'] for q in prior}
    prior_resources=set().union(*(inv.resources(q) for q in prior))
    save('sampling-metadata.json',chosen)
    save('inference-questions.json',[{k:q[k] for k in ['index','qid','question']} for q in chosen])
    summary=dict(selected=100,split='official_train',unregistered_train_candidates=len(candidates['train']),
        unregistered_dev_candidates=len(candidates['dev']),seed=SEED,
        unique_tables=len({q['metadata']['table_id'] for q in chosen}),
        questions_sharing_prior_table=sum(q['metadata']['table_id'] in prior_tables for q in chosen),
        questions_sharing_prior_metadata_resource=sum(bool(inv.resources(q)&prior_resources) for q in chosen),
        type_counts=dict(Counter(q['metadata']['type'] for q in chosen)),
        prior_qid_overlap=0,prior_normalized_question_overlap=0,new_llm_calls=0,
        qualification='Project-question-disjoint confirmation; not official test, resource-disjoint, pretraining-clean, or cross-benchmark generalization',
        selection='Exactly text+image native metadata; fixed SHA256 order; unique normalized questions; no gold supports, answers, ranks, performance or availability used to select; retain every question')
    save('summary.json',summary)
    save('sample-lock.json',dict(**summary,qids=[q['qid'] for q in chosen],
        files={n:sha(OUT/n) for n in ['implementation-freeze.json','exposure-registry.json','sampling-metadata.json','inference-questions.json']},
        raw_source_hashes={s:sha(ROOT/f'data/mmqa/MMQA_{s}.jsonl.gz') for s in ['train','dev']}))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
