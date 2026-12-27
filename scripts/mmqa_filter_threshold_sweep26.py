"""Frozen exploratory threshold grid; source quotas/rankings remain fixed."""
from functools import cache
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/activerank-threshold-mpl')
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.text_read_filter import fill_text
from activeprobe.image_redundancy import fill_image_quota
import mmqa_single_grok_scale36 as engine

SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
TEXT = ROOT / 'outputs/mmqa-text-filter-audit26-20261124'
IMAGE = ROOT / 'outputs/mmqa-image-redundancy-audit26-20261124'
OUT = ROOT / 'outputs/mmqa-filter-threshold-sweep26-20261124'
load, write, sha, tree = engine.load, engine.write, engine.sha, engine.tree
LOW = [None, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .60]
SIM = [None, .995, .98, .95, .90, .85, .80, .75, .70, .60, .50]
NEAR = [None, .99, .95, .90, .85, .80, .70, .60]


def key(value):
    return 'off' if value is None else str(value)


def main():
    OUT.mkdir(exist_ok=False)
    for folder in (TEXT, IMAGE):
        for name, digest in load(folder / 'selection-lock.json').items():
            assert sha(folder / name) == digest
    p = load(SOURCE / 'protocol.json'); ranks = load(SOURCE / 'rankings.json')
    profiles = {r['qid']: r for r in load(TEXT / 'profiles.json')}
    catalogs = {s: {r['id']: r for r in load(engine.POOL / (s+'-catalog.json'))} for s in ('text','image')}
    receipts = load(engine.POOL / 'image-receipts.json')['files']
    embedded = load(engine.POOL / 'image-embeddings.json')
    matrix = np.asarray(embedded['image_embeddings'], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    vectors = {did: matrix[i] for i,did in enumerate(embedded['image_ids'])}
    files = [Path(__file__), ROOT/'activeprobe/text_read_filter.py', ROOT/'activeprobe/image_redundancy.py',
             SOURCE/'protocol.json', SOURCE/'rankings.json', TEXT/'profiles.json', TEXT/'selections.json',
             IMAGE/'selections.json', engine.POOL/'image-embeddings.json', engine.POOL/'image-receipts.json']
    files += [engine.POOL/(s+'-catalog.json') for s in ('text','image')]
    files += list((SOURCE/'initial').glob('*.json'))
    hashes = {str(f):sha(f) for f in files}
    write(OUT/'protocol.json', dict(budget=30,horizon=36,text_low_thresholds=LOW,image_similarity_thresholds=SIM,
        text_near_thresholds=NEAR,input_hashes=hashes,new_llm_calls=0,new_encoder_calls=0,
        scope='Same26 exposed cases. Exploratory sensitivity sweep, not held-out optimization or a recommended deployment threshold.',
        semantics='Higher text-low threshold skips MORE. Lower image/near-duplicate threshold skips MORE. Exact aliases retain original source metadata. Approximate matches never earn evidence-alias credit.',
        allocation='Frozen initial quotas and uniform15+15. First2 each irrevocably read. Scan through rank36, no transfer of unused source slots, no new dynamic model response.',
        joint='Cartesian text-low/image-near grid. Text near containment fixed0.95. Text-near sensitivity separately with low-match disabled.',
        endpoints='Modality support hits, baseline support gains/losses, scanned-path support discards, all-support question coverage, paid counts, skips. No final answer accuracy.'))

    @cache
    def canonical_hash(did):
        r=receipts[did];assert sha(Path(r['path']))==r['sha256']
        with Image.open(r['path']) as im:
            rgba=ImageOps.exif_transpose(im).convert('RGBA')
            rgb=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB')
            stream=io.BytesIO();rgb.save(stream,format='PNG')
            return hashlib.sha256(stream.getvalue()).hexdigest()

    parts={}; manifest=[]; baseline={}
    for q in p['questions']:
        order={'text':ranks[q['qid']]['text'],'image':ranks[q['qid']]['image_clip']}
        records={s:[dict(id=('T' if s=='text' else 'I')+f'{k:02d}',rank=k,doc_id=did,
                         title=catalogs[s][did]['title'],**({'content':catalogs[s][did]['text']} if s=='text' else {}))
                    for k,did in enumerate(order[s][:36],1)] for s in order}
        ih={r['id']:canonical_hash(r['doc_id']) for r in records['image']}
        iv={r['id']:vectors[r['doc_id']] for r in records['image']}
        scores={r['id']:r['max_need_similarity'] for r in profiles[q['qid']]['scores']}
        protected={r['id'] for r in profiles[q['qid']]['scores'] if r['protected']}
        a=load(SOURCE/'initial'/(q['qid']+'.json'))
        for arm,quotas in [('frozen_initial',a['plan']['quotas']),('uniform_15_15',dict(text=15,image=15))]:
            prefix=f"{q['index']}/{arm}"
            baseline[prefix]=dict(**q,arm=arm,quotas=quotas,
                                  selected={s:order[s][:quotas[s]] for s in order})
            def save_part(s, suffix, result):
                name=prefix+'/'+s+'/'+suffix
                assert name not in parts
                assert len(result['paid_ids'])==len(set(result['paid_ids']))==result['paid_count']<=quotas[s]
                assert result['paid_ids'][:2]==[('T' if s=='text' else 'I')+'01',('T' if s=='text' else 'I')+'02']
                assert set(result['paid_ids'])<=set(result['evidence_ids'])
                assert all(x['representative'] in result['paid_ids'] for x in result['aliases'])
                parts[name]=dict(**q,arm=arm,source=s,requested_quota=quotas[s],
                    selected_doc_ids=[order[s][int(eid[1:])-1] for eid in result['evidence_ids']],**result)
                return name
            text_keys={};image_keys={}
            for low in LOW:
                text_keys[key(low)]=save_part('text','low_'+key(low),fill_text(records['text'],2,quotas['text'],scores,protected,.95,low))
            for sim in SIM:
                image_keys[key(sim)]=save_part('image','sim_'+key(sim),fill_image_quota(records['image'],ih,iv,2,quotas['image'],sim))
            for near in NEAR:
                name=save_part('text','near_'+key(near),fill_text(records['text'],2,quotas['text'],scores,protected,near,None))
                manifest.append(dict(**q,arm=arm,kind='text_near',near_threshold=near,
                                     text_part=name,image_part=None,baseline_key=prefix))
            for low,sim in itertools.product(LOW,SIM):
                manifest.append(dict(**q,arm=arm,kind='joint',text_low=low,image_similarity=sim,
                                     text_part=text_keys[key(low)],image_part=image_keys[key(sim)],baseline_key=prefix))
    write(OUT/'part-selections.json',parts);write(OUT/'selection-manifest.json',manifest)
    write(OUT/'baseline-selections.json',baseline)
    write(OUT/'selection-lock.json',tree(OUT))

    ids={q['qid'] for q in p['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q for line in f if (q:=json.loads(line))['qid'] in ids}
    supports={qid:{s:{r['doc_id'] for r in q['supporting_context'] if r['doc_part']==s} for s in ('text','image')}
              for qid,q in labels.items()}
    part_eval={}
    for name,r in parts.items():
        s=r['source'];gold=supports[r['qid']][s];selected=set(r['selected_doc_ids'])
        base=set(baseline[f"{r['index']}/{r['arm']}"]['selected'][s])
        order=ranks[r['qid']]['image_clip' if s=='image' else 'text']
        discarded=[d for d in r['decisions'] if d['action'] in ('near_discard','low_match_discard')]
        lost=[d for d in discarded if order[d['rank']-1] in gold]
        part_eval[name]=dict(index=r['index'],qid=r['qid'],arm=r['arm'],source=s,
            hits=len(selected&gold),total=len(gold),covered=gold<=selected,
            gained_ranks=[order.index(x)+1 for x in sorted((selected-base)&gold)],
            lost_ranks=[order.index(x)+1 for x in sorted((base-selected)&gold)],
            discarded_support=lost,missing_ranks=sorted(order.index(x)+1 for x in gold-selected),
            paid=r['paid_count'],scan_depth=r['scanned_depth'],
            exact_aliases=len(r['aliases']),skips=sum(d['action']!='read' for d in r['decisions']))
    results=[]
    for r in manifest:
        t=part_eval[r['text_part']];b=baseline[r['baseline_key']];gold=supports[r['qid']]
        i=part_eval[r['image_part']] if r['image_part'] else dict(hits=len(set(b['selected']['image'])&gold['image']),
            total=len(gold['image']),covered=gold['image']<=set(b['selected']['image']),gained_ranks=[],lost_ranks=[],
            discarded_support=[],paid=b['quotas']['image'],skips=0)
        baseline_covered=all(gold[s]<=set(b['selected'][s]) for s in gold)
        results.append(dict(**r,covered=t['covered'] and i['covered'],baseline_covered=baseline_covered,
                            text=t,image=i,paid=t['paid']+i['paid']))
    summaries={}
    for r in results:
        name=(r['arm']+'/joint/'+key(r['text_low'])+'/'+key(r['image_similarity']) if r['kind']=='joint'
              else r['arm']+'/text_near/'+key(r['near_threshold']))
        summaries.setdefault(name,[]).append(r)
    aggregate={}
    for name,rows in summaries.items():
        out=dict(n=len(rows),covered=sum(r['covered'] for r in rows),paid=sum(r['paid'] for r in rows),
            wins=[r['index'] for r in rows if r['covered'] and not r['baseline_covered']],
            losses=[r['index'] for r in rows if not r['covered'] and r['baseline_covered']])
        for s in ('text','image'):
            out[s]=dict(hits=sum(r[s]['hits'] for r in rows),total=sum(r[s]['total'] for r in rows),
                skips=sum(r[s]['skips'] for r in rows),gains=sum(len(r[s]['gained_ranks']) for r in rows),
                losses=sum(len(r[s]['lost_ranks']) for r in rows),
                support_discard_count=sum(len(r[s]['discarded_support']) for r in rows),
                support_discard_questions=[r['index'] for r in rows if r[s]['discarded_support']])
        aggregate[name]=out
    write(OUT/'part-evaluation.json',part_eval);write(OUT/'results.json',results);write(OUT/'summary.json',aggregate)
    # Reproduce previously reported experiments, rather than trusting the new sweep.
    prior_t=load(TEXT/'summary.json');prior_i=load(IMAGE/'summary.json')
    for arm in ('frozen_initial','uniform_15_15'):
        for low in (.15,.25):
            value=aggregate[arm+'/joint/'+key(low)+'/off'];old=prior_t[arm+'/near_0.95_low_'+key(low)]
            assert value['covered']==old['covered'] and value['text']['skips']==old['low_discards']+old['exact_aliases']
        for sim,policy in [(None,'exact_pixels'),(.995,'cosine_0.995'),(.9,'cosine_0.90')]:
            value=aggregate[arm+'/joint/off/'+key(sim)];old=prior_i[arm+'/'+policy]
            assert value['covered']==old['covered'] and value['image']['skips']==old['exact_aliases']+old['approximate_discards']
    assert all(sha(Path(f))==h for f,h in hashes.items())
    for f,h in load(OUT/'selection-lock.json').items():assert sha(OUT/f)==h
    write(OUT/'audit.json',dict(new_llm_calls=0,new_encoder_calls=0,part_selections=len(parts),
        combined_selections=len(manifest),previous_experiments_reproduced=True,
        frozen_source_and_selection_hashes_unchanged=True,final_answer_accuracy_tested=False))
    plot(aggregate)
    print('TEXT_LOW_FIXED_IMAGE_0995',flush=True)
    for low in LOW: print(key(low),json.dumps(aggregate['frozen_initial/joint/'+key(low)+'/0.995']),flush=True)
    print('IMAGE_SIM_FIXED_TEXT_025',flush=True)
    for sim in SIM: print(key(sim),json.dumps(aggregate['frozen_initial/joint/0.25/'+key(sim)]),flush=True)
    print('TEXT_NEAR_ONLY',flush=True)
    for near in NEAR: print(key(near),json.dumps(aggregate['frozen_initial/text_near/'+key(near)]),flush=True)


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    for ax,values,source,make_key,title in [
        (axs[0,0],LOW,'text',lambda v:'frozen_initial/joint/'+key(v)+'/0.995','Text low-match threshold: higher = more filtering'),
        (axs[0,1],SIM,'image',lambda v:'frozen_initial/joint/0.25/'+key(v),'Image similarity threshold: lower = more filtering')]:
        rows=[summary[make_key(v)] for v in values];xx=np.arange(len(values))
        ax.plot(xx,[r[source]['hits'] for r in rows],'-o',color='#1764ab',label='Support evidence retained')
        ax.set_ylim(0,30);ax.set_ylabel('Annotated support hits');ax.set_xticks(xx,[key(v) for v in values],rotation=45)
        ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.2)
        twin=ax.twinx();twin.plot(xx,[r[source]['skips'] for r in rows],'--s',color='#ce6c21',label='Candidates skipped')
        twin.set_ylabel('Candidates skipped',color='#ce6c21');twin.set_ylim(bottom=0)
        ax.legend(loc='lower left',fontsize=8);twin.legend(loc='upper left',fontsize=8)
    for ax,field,title,vmax in [(axs[1,0],'hits','Combined support evidence retained (out of55)',55),
                               (axs[1,1],'covered','Questions with all annotated support (out of26)',26)]:
        z=np.array([[((r:=summary['frozen_initial/joint/'+key(low)+'/'+key(sim)])['text']['hits']+r['image']['hits'])
                     if field=='hits' else summary['frozen_initial/joint/'+key(low)+'/'+key(sim)]['covered']
                     for sim in SIM] for low in LOW])
        im=ax.imshow(z,vmin=0,vmax=vmax,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(len(SIM)),[key(v) for v in SIM],rotation=45)
        ax.set_yticks(range(len(LOW)),[key(v) for v in LOW]);ax.set_xlabel('Image similarity threshold');ax.set_ylabel('Text low-match threshold')
        ax.set_title(title,fontsize=11)
        for y in range(z.shape[0]):
            for x in range(z.shape[1]):ax.text(x,y,str(z[y,x]),ha='center',va='center',fontsize=7,color='white' if z[y,x]>.6*vmax else 'black')
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('B30 / scan horizon36 / same26 exposed questions / frozen initial source quotas',fontsize=14)
    fig.supxlabel('Offline sensitivity only: no new LLM calls; no cross-source quota transfer; coverage is not answer accuracy.',fontsize=10)
    fig.savefig(OUT/'threshold-coverage.png',dpi=170)
    fig.savefig(OUT/'threshold-coverage.pdf')
    plt.close(fig)


if __name__=='__main__':main()
