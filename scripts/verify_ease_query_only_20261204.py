"""Independently reproduce ordinary controls without opening any LLM state.

Only public candidates/tables, deterministic image hashes, and frozen local
text embeddings are inputs to selection. Expected selected IDs are read only
after constructing each query's independent selections, for equality checks.
"""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),'/private/tmp/activerank-wide-eval-deps-20261124']
import numpy as np
from activeprobe.streaming_skip_probe import stream_source,text_feature
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.need_conditioned_online import entity_key,table_keys

OUT=ROOT/'outputs/ease-attribution400-20261204'
POOL=ROOT/'outputs/mmqa-validation300-pool-20261130'
INPUTS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_public(p):
    assert '/initial/' not in str(p) and '/profiles/' not in str(p) and '/plans/' not in str(p) and '/terminal/' not in str(p)
    INPUTS[str(p.relative_to(ROOT))]=sha(p);return json.loads(p.read_text())
@lru_cache(maxsize=None)
def encode(text):
    name=hashlib.sha256(text.encode()).hexdigest()+'.npy'
    for stem in ['mmqa-common400-deeper-initial-20261202','mmqa-streaming-scan-limits400-20261204','ease-attribution400-20261204']:
        p=ROOT/'outputs'/stem/'local-embedding-cache'/name
        if p.exists():
            INPUTS[str(p.relative_to(ROOT))]=sha(p);return np.load(p,allow_pickle=False)
    raise AssertionError('Query-only verification must need no new model inference')

def main():
    questions=read_public(ROOT/'outputs/mmqa-gme-common400-h800-20261204/payload/questions.json')
    cats={s:{d['id']:d for d in read_public(POOL/f'{s}-catalog.json')} for s in ['text','image']}
    tables={}
    for c in ['old100-common400','validation300']:tables.update(read_public(ROOT/f'outputs/mmqa-{c}-run-20261130/common-tables.json'))
    hashes=read_public(OUT/'canonical-image-hashes.json');passed=0;output_hashes={}
    for q in questions:
        qid=q['qid'];table=tables[qid];scope=table_keys(table)
        literal={title_key(c) for row in table['rows'] for c in row if isinstance(c,str) and len(title_key(c))>=3 and any(ch.isalpha() for ch in title_key(c))}
        seen=defaultdict(set);qkey=' '+title_key(q['question'])+' '
        for source,docs in q['candidates'].items():
            for did in docs[:2]:
                title=cats[source][did]['title']
                if len(title)<=160:seen[title_key(title)].add(source)
        allrows={};features={};predictions={}
        def records(source):
            for rank,did in enumerate(q['candidates'][source][:800],1):
                eid=('T' if source=='text' else 'I')+f'{rank:02}'
                allrows[eid]=dict(id=eid,rank=rank,doc_id=did,source=source)
                yield allrows[eid]
        for source in ['text','image']:
            it=records(source);next(it);next(it)
        def feature(eid):
            if eid not in features:
                r=allrows[eid];source=r['source'];d=cats[source][r['doc_id']];title=d['title'];key=title_key(title[:160]);ok=len(title)<=160
                cue=bool(ok and (key in literal or entity_key(title) in scope or (len(key)>=3 and ' '+key+' ' in qkey) or any(s!=source for s in seen.get(key,set()))))
                if source=='image':f=dict(source=source,hash=hashes[r['doc_id']],positive_cue=cue)
                else:
                    score=None if cue else float((encode(d['text'])@encode(q['question']).T).max())
                    f=dict(text_feature(d['text']),source=source,positive_cue=cue,protected=cue,need_score=score)
                features[eid]=f
            return features[eid]
        for name,mode in [('equal_prefix_query','screen_only'),('equal_jump_query','cue_defer')]:
            predictions[name]={s:stream_source(records(s),[('T' if s=='text' else 'I')+'01',('T' if s=='text' else 'I')+'02'],15,feature,dict(text_low=.2,text_near=.95),mode,scan_guard=800)['read_ids'] for s in ['text','image']}
        # Expected outputs are never selector inputs.
        fp=OUT/'selections'/f'{qid}.json';expected=json.loads(fp.read_text())
        for name,p in predictions.items():assert p==expected['methods'][name]['selected'],(qid,name);passed+=1
        output_hashes[qid]=hashlib.sha256(json.dumps(predictions,sort_keys=True).encode()).hexdigest()
    assert passed==800
    result=dict(questions=400,exact_method_question_reproductions=passed,selectors_received_no_llm_state=True,
        checkpoint_feedback_used=False,quota_fixed=dict(text=15,image=15),new_generation_calls=0,new_encoder_calls=0,
        script_sha256=sha(__file__),selection_lock_sha256=sha(OUT/'selection-lock.json'),public_inputs_and_embedding_hashes=INPUTS,independent_output_hashes=output_hashes)
    (OUT/'query-only-independent-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Independently reproduced800 ordinary-control selections,400 questions. No needs, model bindings, model quotas, feedback, stop states, or support labels opened.')

if __name__=='__main__':main()
