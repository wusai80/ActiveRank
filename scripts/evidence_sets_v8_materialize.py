#!/usr/bin/env python3
"""Build shared readouts and deterministic top3-per-modality before labels."""
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.data import sha256
from activeprobe.set_pilot_v8 import Encoder, MODEL_PATH, bm25, similarity
from activeprobe.utility_measurement import write_new
from scripts.utility_p0_run_readouts import verify_lock
from scripts.evidence_sets_v8_sample import OUT


def main():
    verify_lock(OUT,'sampling-lock.json')
    raw = json.loads((OUT/'online-examples.json').read_text()); readouts = {}
    for p in sorted((ROOT/'experiments/evidence-sets-v8').glob('image-readouts-*.json')):
        data=json.loads(p.read_text())
        if set(data)&set(readouts):raise ValueError('duplicate image readout')
        readouts.update(data)
    required={Path(c['img_path']).name for r in raw for c in r['candidates'] if c['modality']=='image'}
    if set(readouts)!=required:raise ValueError('readout coverage mismatch')
    model=Encoder(); states=[]; inventory=[]; embeddings={}; ranks={}; full_sources=[]
    for r in raw:
        all_c=[]; sources=[]; vec={'question':model.encode(r['question'])}
        for c in r['candidates']:
            content=c['text'] if c['modality']=='text' else readouts[Path(c['img_path']).name]
            item={'quote_id':c['quote_id'],'modality':c['modality'],'content':content,'page_id':c['page_id'],'layout_id':c['layout_id']};all_c.append(item)
            source=dict(item)
            if c['modality']=='image':source.update(path=c['img_path'],sha256=sha256(ROOT/'data/mmdocrag'/c['img_path']))
            sources.append(source);vec[c['quote_id']]=model.encode(content)
        text=[c for c in all_c if c['modality']=='text'];bm=bm25(r['question'],text)
        initial=min(text,key=lambda c:(-bm[c['quote_id']],c['quote_id']))
        semantic={c['quote_id']:similarity(vec['question']['vector'],vec[c['quote_id']]['vector']) for c in all_c}
        full_ranks={m:sorted([c['quote_id'] for c in all_c if c['modality']==m and c['quote_id']!=initial['quote_id']],key=lambda i:(-semantic[i],i)) for m in ('text','image')}
        selected={m:rank[:3] for m,rank in full_ranks.items()};pool=set(sum(selected.values(),[]))
        states.append({'q_id':r['q_id'],'question':r['question'],'observations':[{'quote_id':initial['quote_id'],'content':initial['content']}],
                       'candidates':sorted([c for c in all_c if c['quote_id'] in pool],key=lambda c:c['quote_id'])})
        q=str(r['q_id']);ranks[q]=selected;embeddings[q]=vec;full_sources.append({'q_id':r['q_id'],'question':r['question'],'sources':sources})
        inventory.append({'q_id':r['q_id'],'initial_id':initial['quote_id'],'initial_bm25_scores':bm,'semantic_scores':semantic,'full_rankings':full_ranks,'selected_rankings':selected})
        print(r['q_id'],'E',initial['quote_id'],'pool',selected,flush=True)
    write_new(OUT/'states-without-answers.json',states);write_new(OUT/'rankings.json',ranks)
    write_new(OUT/'embeddings.json',embeddings);write_new(OUT/'retrieval.json',inventory);write_new(OUT/'full-sources.json',full_sources)
    write_new(OUT/'encoder-lock.json',{'path':str(MODEL_PATH),'files':{str(p.relative_to(MODEL_PATH)):sha256(p) for p in sorted(MODEL_PATH.rglob('*')) if p.is_file()},
              'packages':{n:importlib.metadata.version(n) for n in ('torch','sentence-transformers','transformers','numpy')},'device':'cpu','threads':2,'pooling':'exact-token chunks; token-weighted mean then L2 normalization'})
    write_new(OUT/'retrieval-lock.json',{name:sha256(OUT/name) for name in ('sampling.json','online-examples.json','states-without-answers.json','rankings.json','embeddings.json','retrieval.json','full-sources.json','encoder-lock.json')})
    print('Retrieval frozen before loading any selected reference answers or gold IDs.')


if __name__=='__main__':main()
