"""Build all131 frozen candidate pools; no labels in remote encoding payloads."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from mmqa_gpt_native_transport import sha,write
from prepare_rag_baseline_adapter_pilot import POOLS,RUNS

OUT=ROOT/'outputs/mmqa-gme-baseline131-20261127'
PILOT=ROOT/'outputs/mmqa-gme-baseline-input-pilot-20261127'
load=lambda p:json.loads(p.read_text())


def signature(p):
    return (p['question'],sorted((r['id'],r['doc_id'],r['library'],r.get('content'),r.get('image_sha256')) for r in p['records']))


def main():
    assert not OUT.exists();OUT.mkdir()
    payload=OUT/'payload';payload.mkdir();(payload/'images').mkdir();(payload/'packets').mkdir()
    plans=load(ROOT/'outputs/mmqa-cache-reuse131-20261126/plans.json')
    assert len(plans)==len({q['qid'] for q in plans})==131
    pins={}
    for p in [ROOT/'outputs/mmqa-cache-reuse131-20261126/plans.json',ROOT/'outputs/mmqa-cached19-completion-20261126/results131.json',
              ROOT/'outputs/mmqa-expansion-validation-20261126/questions.json',PILOT/'frontend-contract.json',PILOT/'encoder-results.json',Path(__file__)]:pins[str(p)]=sha(p)
    resources={};images={};texts={};cases=[];counts=Counter();table_groups={};old_packets={}
    for p in (PILOT/'packets').glob('*.json'):
        d=load(p);old_packets[d['qid']]=d
    previous={p['qid']:p for p in load(PILOT/'encoder-results.json')['cases']};reused=[]
    for n,q in enumerate(plans,1):
        batch=q['batch']
        if batch not in resources:
            pool=ROOT/'outputs'/POOLS[batch];tables=ROOT/'outputs'/RUNS[batch]/'common-tables.json'
            paths=[pool/'text-catalog.json',pool/'image-receipts.json',tables]
            for p in paths:pins[str(p)]=sha(p)
            resources[batch]=({r['id']:r for r in load(paths[0])},load(paths[1])['files'],load(tables))
        catalog,receipts,tables=resources[batch];records=[]
        table_groups[q['qid']]=hashlib.sha256(json.dumps(tables[q['qid']],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        for lib in ('text','image'):
            for r in q['timeline'][lib]:
                if r['action']!='read':continue
                row={k:r[k] for k in ('id','doc_id','title','rank')};row['library']=lib;counts[lib]+=1
                if lib=='text':
                    row['content']=catalog[r['doc_id']]['text']
                    if r['doc_id'] in texts:assert texts[r['doc_id']]==row['content']
                    texts[r['doc_id']]=row['content']
                else:
                    receipt=receipts[r['doc_id']];original=Path(receipt['path'])
                    dest=payload/'images'/f"{r['doc_id']}.png"
                    if r['doc_id'] not in images:
                        assert sha(original)==receipt['sha256'];pins[str(original)]=receipt['sha256']
                        old=PILOT/'images'/dest.name
                        if old.exists():shutil.copyfile(old,dest)
                        else:
                            with Image.open(original) as im:
                                rgba=ImageOps.exif_transpose(im).convert('RGBA')
                                Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB').save(dest)
                        images[r['doc_id']]=dict(source_sha256=receipt['sha256'],canonical_sha256=sha(dest))
                    assert images[r['doc_id']]['source_sha256']==receipt['sha256']
                    row.update(image_path=str(dest.relative_to(payload)),image_sha256=images[r['doc_id']]['canonical_sha256'])
                records.append(row)
        packet=dict(case_n=n,qid=q['qid'],batch=batch,index=q['index'],question=q['question'],records=records)
        write(payload/'packets'/f'P{n:03}.json',packet)
        if q['qid'] in previous:
            assert signature(packet)==signature(old_packets[q['qid']])
            write(payload/'reuse'/f"{q['qid']}.json",previous[q['qid']]);reused.append(q['qid'])
        cases.append({k:packet[k] for k in ('case_n','qid','batch','index')})
        if n%25==0:print(json.dumps(dict(prepared=n,images=len(images))),flush=True)
    for name in ('gme_inference.py','official-model-tree.json'):shutil.copyfile(PILOT/name,payload/name)
    shutil.copyfile(ROOT/'scripts/run_gme_baseline_scale.py',payload/'runner.py')
    frontend=load(PILOT/'frontend-contract.json')
    proto=dict(model=frontend['encoder'],revision=frontend['revision'],questions=131,cases=cases,
        remote_model_cache='/home/ws/ActiveRank-gme-pilot-20261127/hf-cache',
        selection='All existing131; no exclusions, new labels or outcome-based choices. Reuse4 exact-query-and-candidate pilot scores.',
        score_policy=frontend['score_policy'],max_length=1800,source_normalization=False,training=False,generation_calls=0,
        inputs={str(p.relative_to(payload)):sha(p) for p in payload.rglob('*') if p.is_file()})
    write(payload/'protocol.json',proto)
    write(OUT/'evaluation-contract.json',dict(questions=131,context_cap=30,metadata_horizon=36,
        baseline_methods=['gme_adaptive_k','gme_fixed_top30'],adaptive_parameters=dict(buffer=5,ignored_tail=.1),
        denominator='All131, including3 prior initial failures; no answer-generation reruns.',
        coverage='All annotated text andimage supporting documents acquired, exact aliases inherited from frozen timelines; shared table fixed background.',
        label_boundary='Seal every selection before loading official evidence annotations. Aliases evaluator-side only.',
        uncertainty='Paired query bootstrap and sensitivity resampling exact shared-table groups;10000 draws,seed20261127. Descriptive old development set;table groups do not capture all shared-document dependence.',
        table_groups=table_groups,reused_qids=reused,
        interpretation='Embedding frontend adaptation; compare pipelines to frozenours, and identical-GME fixedtop30 to isolate the cutoff. Coverage is not answer accuracy. No LANCER results yet.',
        input_hashes=pins,original_frontend=frontend))
    write(OUT/'preparation-summary.json',dict(questions=131,candidate_appearances=dict(counts),unique_text_ids=len(texts),unique_image_ids=len(images),
        four_case_scores_reused=len(reused),prior_initial_failures=sum(q['initial_failure'] for q in plans),shared_table_groups=len(set(table_groups.values())),
        payload_bytes=sum(p.stat().st_size for p in payload.rglob('*') if p.is_file()),remote_inputs_contain_labels=False))
    archive=Path('/tmp/activerank-gme131-20261127.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(payload.rglob('*')):
            if p.is_file():tar.add(p,arcname=str(p.relative_to(payload)))
    write(OUT/'transfer-manifest.json',dict(remote_host='dbpruner-remote',remote_directory='/home/ws/ActiveRank-gme131-20261127',archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,protocol_sha256=sha(payload/'protocol.json')))
    print(json.dumps(load(OUT/'preparation-summary.json')),flush=True)


if __name__=='__main__':main()
