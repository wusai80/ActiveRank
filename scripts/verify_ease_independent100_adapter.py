"""Reference-visible implementation parity on old400, never the new100 labels."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
from ease_h800_adapter import first200,continue_h800
OUT=ROOT/'outputs/ease-independent100-parity-20261205'
RUN=ROOT/'outputs/mmqa-best400-run-20261203';DEEP=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
REF=ROOT/'outputs/mmqa-streaming-scan-limits400-20261204'
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Cached:
    @lru_cache(maxsize=4096)
    def encode(self,text):
        key=hashlib.sha256(text.encode()).hexdigest()+'.npy'
        for folder in [DEEP/'local-embedding-cache',REF/'local-embedding-cache']:
            if (folder/key).exists():return np.load(folder/key,allow_pickle=False)
        raise RuntimeError('Missing reference embedding cache '+key)
    def score(self,text,notes):
        d=self.encode(text);return max(float((d@self.encode(n['text']).T).max()) for n in notes)
def main():
    OUT.mkdir(exist_ok=True);start=time.time();cfg=load(RUN/'protocol.json')['config'];matcher=Cached()
    cats={s:{r['id']:r for r in load(ROOT/f'outputs/mmqa-validation300-pool-20261130/{s}-catalog.json')} for s in ['text','image']}
    hashes=load(REF/'canonical-image-hashes.json');inputs={};sources={}
    for cohort in ['old100-common400','validation300']:
        sources[cohort]=(load(ROOT/f'outputs/mmqa-{cohort}-pool-20261130/rankings.json'),load(ROOT/f'outputs/mmqa-{cohort}-run-20261130/common-tables.json'))
    results=[]
    for f in sorted((RUN/'terminal').glob('*.json')):
        t=load(f);p=load(RUN/'plans'/f.name);expected=load(REF/'selections'/f.name)['methods']['800'];cohort=p['cohort']
        inputs[str(f.relative_to(ROOT))]=sha(f)
        if expected['preserved']:
            actual={s:t['methods']['ease']['details'][s]['read_ids'] for s in ['text','image']}
            assert actual==expected['selected'];mode='preserved_stop_or_fallback'
        else:
            oldrun=ROOT/f'outputs/mmqa-{cohort}-run-20261130';a=load(oldrun/'initial'/f.name);profile=load(oldrun/'profiles'/f.name)
            ranks,tables=sources[cohort];rank=ranks[t['qid']];order=dict(text=rank['text'],image=rank['image_clip'])
            score={r['id']:max(r['per_need'].values()) for r in profile['scores']}
            prefix,score=first200(p['question'],order,cats,tables[t['qid']],a['parameters'],score,profile['notes'],matcher,cfg)
            # First200 text decisions/cues are the frozen preprocessor, not only endpoint parity.
            oldprefix=load(DEEP/'selections'/f.name)['timeline']
            for s in ['text','image']:
                keys=['id','rank','doc_id','scope_match','question_match','cross_source_match']+(['action','reason','representative'] if s=='text' else [])
                for x,y in zip(prefix[s],oldprefix[s]):assert all(x.get(k)==y.get(k) for k in keys),(t['qid'],s,x['id'],'prefix mismatch')
            positive={d['id'] for d in t['response']['candidate_decisions'] if d['decision']=='prioritize'}
            actual=continue_h800(p['question'],order,cats,tables[t['qid']],a['parameters'],profile['notes'],prefix,score,p['checkpoint'],p['initial_quotas'],positive,hashes.__getitem__,matcher,cfg)
            for key in ['selected','scans','traces']:assert actual[key]==expected[key],(t['qid'],key)
            actual=actual['selected'];mode='recomputed_h800'
        assert {'T01','T02'}<=set(actual['text']) and {'I01','I02'}<=set(actual['image'])
        assert sum(map(len,actual.values()))<=30
        results.append(dict(qid=t['qid'],mode=mode,passed=True))
        if len(results)%25==0:print(json.dumps(dict(verified=len(results),seconds=round(time.time()-start))),flush=True)
    assert len(results)==400
    summary=dict(passed=True,questions=400,recomputed=sum(r['mode']=='recomputed_h800' for r in results),
                 preserved=sum(r['mode']!='recomputed_h800' for r in results),new_llm_calls=0,
                 adapter_sha256=sha(ROOT/'scripts/ease_h800_adapter.py'),seconds=round(time.time()-start))
    (OUT/'cases.json').write_text(json.dumps(results,indent=2)+'\n');(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
