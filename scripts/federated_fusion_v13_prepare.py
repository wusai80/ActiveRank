#!/usr/bin/env python3
"""Freeze a label-blind development sample before obtaining evaluation labels."""
from pathlib import Path
import csv,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/federated-fusion-v13'
RAW=Path('/private/tmp/activerank-feb4rag-v13-upstream')
REV='b0fe9e19eddac3586fd54d30aebbb5d3d0d72118'
SEED='activerank-v13-feb4rag-20261113'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def main():
    queries=[json.loads(s) for s in (RAW/'dataset/queries/requests.jsonl').read_text().splitlines()]
    mapping={s.split('\t')[0]:s.split('\t')[1:] for s in (RAW/'dataset/queries/rid_mapping.tsv').read_text().splitlines()}
    engines=list(csv.DictReader((RAW/'dataset/engines/engines.csv').open()))
    assert len(queries)==len(mapping)==790 and len(engines)==16
    assert {str(q['_id']) for q in queries}==set(mapping)
    sources=sorted(e['name'] for e in engines)
    assert set(x[0] for x in mapping.values())==set(sources)
    key=lambda qid:hashlib.sha256((SEED+':'+qid).encode()).hexdigest()
    sample=[qid for source in sources for qid in sorted((k for k,v in mapping.items() if v[0]==source),key=key)[:5]]
    assert len(sample)==80 and len(set(sample))==80
    OUT.mkdir(exist_ok=False)
    for name in ['dataset/queries/requests.jsonl','dataset/queries/rid_mapping.tsv','dataset/engines/engines.csv']:
        dest=OUT/'metadata'/Path(name).name;shutil.copyfile(RAW/name,dest) if dest.parent.exists() else (dest.parent.mkdir(parents=True),shutil.copyfile(RAW/name,dest))
    write(OUT/'sample.json',{'seed':SEED,'query_ids':sample,'strata':{s:[q for q in sample if mapping[q][0]==s] for s in sources},'selected_without_qrels':True})
    write(OUT/'config.json',{'upstream_commit':REV,'sources':sources,'queries':80,'per_source_candidates':10,'evaluation_k':[5,10],
         'phase':'retrieval preparation and ordinary baselines','llm_calls_authorized_in_this_phase':0})
    for name in ['docs/federated-fusion-v13-protocol.md','scripts/federated_fusion_v13_prepare.py']:
        dest=OUT/'snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    write(OUT/'sample-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Frozen 80 queries (5 per source), 16 sources, top 10 each; no labels used.')
if __name__=='__main__':main()
