"""Freeze public-only GME/MMR inputs and original Adaptive-k comparison."""
import hashlib,json,shutil,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_musique_quota30_20261204 as prior
OUT=ROOT/'outputs/musique-gme100-20261205'
load=prior.load;save=prior.save;sha=prior.sha
def main():
    assert not OUT.exists()
    payload=OUT/'payload';payload.mkdir(parents=True)
    samplepath=ROOT/'outputs/musique-full-ease100-20261205/sample.json'
    sample=load(samplepath);corpus,_,ranks=prior.resources()
    ids=set();qs=[]
    for q in sample:
        candidates={s:[corpus[int(i)]['doc_id'] for i in ranks[s][q['corpus_query_index']]] for s in prior.SOURCES}
        ids.update(v for queue in candidates.values() for v in queue)
        qs.append(dict(index=q['index'],qid=q['qid'],question=q['question'],candidates=candidates))
    docs=[dict(id=d['doc_id'],title=d['title'],content=d['text'],corpus_index=i) for i,d in enumerate(corpus) if d['doc_id'] in ids]
    save(payload/'questions.json',qs);save(payload/'documents.json',docs)
    old=ROOT/'outputs/mmqa-gme-common400-h800-20261204/payload'
    for n in ['gme_inference.py','official-model-tree.json']:shutil.copyfile(old/n,payload/n)
    shutil.copyfile(ROOT/'scripts/run_musique_gme100_remote_20261205.py',payload/'runner.py')
    shutil.copyfile(ROOT/'scripts/run_ease_mmr_cached_20261204.py',payload/'mmr.py')
    op=load(old/'protocol.json')
    p={k:op[k] for k in ['model','revision','remote_model_cache']}
    p.update(questions=100,horizon=800,budget=30,source_count=3,query='Original question only; default official instruction; no EASE needs, answers or labels.',
      documents='Original paragraph body, as in existing GME baseline. Title retained for provenance but not encoded.',
      selector='Global cosine Top30 total across the same 3x800 candidates. MMR same vectors and raw cosine, primary lambda .5, sensitivities .75 and .9. All results reported.',
      adaptive_k=dict(revision='fc86f12d7786cc68e7bd21885457c06e07c7a38c',strategy='largest_gap',buffer=5,ignored_tail=.1,cap=30,fill=False),
      max_length=1800,batch_size=4,truncation='Official truncation; report counts; no candidate exclusion.',
      sample_sha256=sha(samplepath),new_generation_calls=0,
      inputs={f.name:sha(f) for f in payload.iterdir() if f.is_file()})
    save(payload/'protocol.json',p)
    archive=Path('/private/tmp/activerank-musique-gme100-20261205.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for f in sorted(payload.iterdir()):tar.add(f,arcname=f.name)
    save(OUT/'preparation.json',dict(questions=len(qs),unique_documents=len(docs),archive=str(archive),archive_sha256=sha(archive),protocol_sha256=sha(payload/'protocol.json'),sample_sha256=sha(samplepath),script_sha256=sha(__file__)))
    print(json.dumps(load(OUT/'preparation.json')),flush=True)
if __name__=='__main__':main()
