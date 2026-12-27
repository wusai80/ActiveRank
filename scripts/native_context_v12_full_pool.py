#!/usr/bin/env python3
"""Promote every original candidate; never repair pools using reference labels."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_prepare import sha,read,write
from activeprobe.set_pilot_v8 import bm25,similarity
from activeprobe.evidence_sets_v8 import action_space,select
PREP=ROOT/'outputs/native-context-v12-preparation'
OUT=ROOT/'outputs/native-context-v12-full-pool'


def main():
    for name,h in read(PREP/'preparation-lock.json').items():
        assert sha(ROOT/name)==h,name
    OUT.mkdir(exist_ok=False)
    shutil.copyfile(ROOT/'docs/native-context-v12-full-pool.md',OUT/'PROTOCOL.md')
    shutil.copyfile(Path(__file__),OUT/'build-snapshot.py')
    packets=[]
    for old in read(PREP/'packets.json'):
        cid=old['case_id'];sources=read(PREP/'cases'/cid/'public-pool.json')
        vectors=read(PREP/'cases'/cid/'embeddings.json');initial=old['initial_observations'][0]
        candidates=sorted([s for s in sources if s['quote_id']!=initial['quote_id']],key=lambda s:s['quote_id'])
        ranks={}
        for modality in ['text','image']:
            group=[s for s in candidates if s['modality']==modality]
            if group:
                scores=bm25(old['question'],group)
                ranks[modality]=sorted(scores,key=lambda i:(-scores[i],i))
        actions=action_space(candidates,ranks,2)
        bm=bm25(old['question'],candidates)
        rr={i:1/n for seq in ranks.values() for n,i in enumerate(seq,1)}
        jr={i:1/n for n,i in enumerate(sorted(bm,key=lambda i:(-bm[i],i)),1)}
        sem={s['quote_id']:similarity(vectors['question']['vector'],vectors[s['quote_id']]['vector']) for s in candidates}
        layout={s['quote_id']:jr[s['quote_id']]+(.25/(1+abs(s['layout_id']-initial['layout_id'])) if s['page_id']==initial['page_id'] else 0) for s in candidates}
        scores={m:{a:sum(v[i] for i in ids) for a,ids in actions.items()} for m,v in {'bm25':bm,'rank':rr,'semantic':sem,'layout':layout}.items()}
        packets.append({'case_id':cid,'question':old['question'],'initial_observations':[initial],
                        'candidates':candidates,'within_modality_rankings':ranks,'actions':actions,
                        'ordinary':{m:{'scores':v,'choice':select(v,actions)} for m,v in scores.items()},
                        'raw_image_root':str(ROOT/'outputs/composition-prevalence-v10-assets'),
                        'raw_images_transmitted':False,'has_new_answer':False})
    write(OUT/'packets.json',packets)
    write(OUT/'summary.json',{'cases':len(packets),'candidate_counts':{p['case_id']:len(p['candidates']) for p in packets},
          'legal_pair_counts':{p['case_id']:len(p['actions']) for p in packets},
          'primary_ordinary_baseline':'bm25','new_task_calls':0,'source_preparation_lock_sha256':sha(PREP/'preparation-lock.json'),
          'uses_reference_labels':False,'preserves_all_original_sources':True,'effect_experiment_complete':False})
    write(OUT/'input-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('Complete candidate pools prepared for',len(packets),'unchanged cases.')


if __name__=='__main__':main()
