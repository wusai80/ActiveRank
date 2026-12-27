"""Reconstruct coverage, scoring, input visibility, and historical artifact seals."""
import hashlib
import json
from pathlib import Path
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parent))
from mmqa_fusion_v16 import ROOT,OUT,read,write,sha,ranking,roundrobin,normalized_merge
sys.path.insert(0,'/private/tmp/activerank-mmqa-v16-deps')
sys.path.insert(0,str(ROOT/'upstream/multimodalqa-v16'))
from evaluate import list_em,list_f1


def main():
    qids=read(OUT/'sample-lock.json')['qids']
    manifest=read(OUT/'source-manifest.json')
    expected={'dev':'7b268187629fe10e2f7678b039baf49c50b29e80','texts':'debfcc4389f2ddd84647f8b6a2bde3ef41431343',
              'images':'4a389fe5be9cd4ceabb00191590fda7af2bb9959','tables':'c2a8c4add0f12c60cdedd91ab193483bfe0ffa6f'}
    for n,receipt in manifest['raw_files'].items():
        b=Path(receipt['path']).read_bytes()
        assert sha(b)==receipt['sha256']
        assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==expected[n]
    assert manifest['protocol_sha256']==sha((ROOT/'docs/mmqa-fusion-v16-protocol.md').read_bytes())
    for name,blob in [('evaluate.py','109d79f370154599464bafa9df91189647e94238')]:
        b=(ROOT/'upstream/multimodalqa-v16'/name).read_bytes()
        assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==blob
    images=read(OUT/'image-receipts.json')
    assert not images['errors'] and len(images['files'])==636
    for receipt in images['files'].values():
        b=Path(receipt['path']).read_bytes()
        assert sha(b)==receipt['sha256'] and len(b)==receipt['size'] and zlib.crc32(b)==receipt['crc']
    rows=read(OUT/'coverage-details.json');assert len(rows)==84*6*3
    pool_complete=0;budget_upper={k:0 for k in (2,4,6)}
    for p in (OUT/'requests').glob('*.json'):
        req=read(p);labels=read(OUT/'labels'/p.name);base=read(OUT/'baselines'/p.name)
        gold=set(labels['support_ids']);cs={c['id']:c for c in req['candidates']}
        assert gold<=set(cs);pool_complete+=1
        for k in budget_upper:budget_upper[k]+=len(gold)<=k
        sc=base['local_scores'];br,dr,ir,tr=[ranking(sc[n]) for n in ['text_bm25','text_dense','image_clip','image_bm25']]
        mix={c:1/(61+br.index(c))+1/(61+dr.index(c)) for c in br}
        rerun={'title_roundrobin':roundrobin(br,tr),'bm25_clip_roundrobin':roundrobin(br,ir),
               'dense_clip_roundrobin':roundrobin(dr,ir),'hybrid_clip_roundrobin':roundrobin(ranking(mix),ir)}
        for kind in ['minmax','zscore']:rerun['bm25_clip_'+kind]=normalized_merge([sc['text_bm25'],sc['image_clip']],kind)
        assert rerun==base['rankings']
        for method,rank in base['rankings'].items():
            assert len(rank)==len(cs) and set(rank)==set(cs)
            for k in [2,4,6]:
                r=next(r for r in rows if r['qid']==req['qid'] and r['method']==method and r['k']==k)
                selected=rank[:k];ss=set(selected)
                assert len(selected)==k and r['selected_ids']==selected
                assert r['all_support']==(gold<=ss) and abs(r['support_recall']-len(ss&gold)/len(gold))<1e-12
    for s in read(OUT/'coverage-summary.json'):
        rr=[r for r in rows if r['method']==s['method'] and r['k']==s['k']]
        assert len(rr)==s['n']==84 and sum(r['all_support'] for r in rr)==s['all_support_count']
        for key in ['support_recall','text_recall','image_recall','words','images']:
            assert abs(sum(r[key] for r in rr)/84-s[key])<1e-12
    scores=read(OUT/'direct-scores.json');assert len(scores)==18
    selection_rows=[]
    for i,qid in enumerate(qids,1):
        gold=read(OUT/'labels'/f'{qid}.json');refs=[str(a['answer']) for a in gold['answers']]
        req=read(OUT/'requests'/f'{qid}.json');cs={c['id']:c for c in req['candidates']}
        for phase in ['baseline','pool','oracle']:
            p=OUT/'packets'/phase/f'case-{i}'/'manifest.json';m=read(p)
            assert m['prompt_sha256']==sha((p.parent/'input.txt').read_bytes())
            for path,digest in m['sheets'].items():assert sha(Path(path).read_bytes())==digest
            ans=read(OUT/'direct-answers'/phase/f'{qid}.json')
            assert ans['input_manifest_sha256']==sha(p.read_bytes())
            r=next(r for r in scores if r['qid']==qid and r['condition']==phase)
            assert r['em']==list_em(ans['answer'],refs) and r['f1']==list_f1(ans['answer'],refs)
            ids=ans['selected_ids'] if phase=='pool' else m['selected_ids']
            assert len(ids)==len(set(ids)) and set(ids)<=set(cs)
            if phase!='oracle':assert len(ids)<=4
            for alias in ans['citations']:
                assert alias=='TABLE' or m['alias_to_id'][alias] in ids
            gs=set(gold['support_ids'])
            selection_rows.append({'qid':qid,'case':i,'condition':phase,'n_selected':len(ids),
                   'all_support':gs<=set(ids),'support_recall':len(gs&set(ids))/len(gs),
                   'text_words':sum(len(cs[c].get('text','').split()) for c in ids),
                   'images':sum(cs[c]['modality']=='image' for c in ids),'n_seen_candidates':len(m['selected_ids'])})
    # File time ordering is a secondary local record, not a cryptographic external timestamp.
    for before,after in [('baseline','pool'),('pool','oracle')]:
        latest=max((OUT/'direct-answers'/before/f'{q}.json').stat().st_mtime_ns for q in qids)
        earliest=min((OUT/'packets'/after/f'case-{i}'/'manifest.json').stat().st_mtime_ns for i in range(1,7))
        assert latest<earliest
    assert max((OUT/'direct-answers/oracle'/f'{q}.json').stat().st_mtime_ns for q in qids)<(OUT/'direct-scores.json').stat().st_mtime_ns
    old={}
    for version in ['v14','v15']:
        seal=read(ROOT/f'outputs/herb-fusion-{version}/delivery-seal.json')
        for path,digest in seal['artifact_files'].items():assert sha((ROOT/path).read_bytes())==digest,path
        old[version]=len(seal['artifact_files'])
    write(OUT/'audit.json',{'source_files_verified':4,'image_bytes_verified':636,'questions':84,
          'ordinary_selections_verified':len(rows),'answer_records_verified':18,
          'old_sealed_artifacts_unchanged':old,'pool_all_support_count':pool_complete,
          'budget_label_coverage_upper_count':budget_upper,'direct_selection_details':selection_rows,
          'independent_model_answers':0,'external_model_api_calls':0,
          'warning':'This audit verifies artifacts, not independent contexts or causal superiority.'})
    print(json.dumps({'verified_selections':len(rows),'verified_images':636,'verified_answers':18,'pool_all_support':pool_complete,'budget_upper':budget_upper,'old_artifacts_unchanged':old}))


if __name__=='__main__':main()
