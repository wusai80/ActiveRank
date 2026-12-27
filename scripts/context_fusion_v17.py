"""Prepare score-aware fusion inputs from frozen v16; apply real decisions later."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.context_fusion_v17 import VARIANTS,make_request,prompt,materialize,reader_prompt,digest

PREV=ROOT/'outputs/mmqa-fusion-v16'
OUT=ROOT/'outputs/context-fusion-v17'


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def save_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:f.write(text+'\n')


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_images(candidates):
    for c in candidates:
        if c['modality']=='image' and sha(c['image_path'])!=c['image_sha256']:
            raise ValueError('image no longer matches frozen source bytes')


def prepare():
    if OUT.exists():raise FileExistsError('use a new version rather than overwriting preparation')
    seal=read(PREV/'delivery-seal.json')
    for path,h in seal['artifact_files'].items():
        if sha(ROOT/path)!=h:raise ValueError('v16 artifact changed: '+path)
    copies=read(PREV/'persistent-image-copies.json'); tasks=[]
    for p in sorted((PREV/'requests').glob('*.json')):
        source=read(p);base=read(PREV/'baselines'/p.name);cs=[]
        for original in source['candidates']:
            c={k:original[k] for k in ['id','modality','title']};c['library']=c['modality']
            if c['modality']=='text':c['text']=original['text']
            else:
                im=copies[original['doc_id']];c.update(image_path=im['persistent_copy'],image_sha256=im['sha256'])
            cs.append(c)
        verify_images(cs)
        retrievers={name:{'library':'image' if name.startswith('image_') else 'text','scores':scores}
                    for name,scores in base['local_scores'].items()}
        initial=base['rankings']['bm25_clip_minmax'][:4]
        for variant in VARIANTS:
            req=make_request(source['qid'],source['question'],cs,retrievers,initial,4,source['common_table'],variant)
            folder=OUT/'selector-inputs'/variant/source['qid']
            write(folder/'request.json',req);save_text(folder/'prompt.txt',prompt(req))
            attachments=[{'candidate_id':c['id'],'path':c['image_path'],'sha256':c['image_sha256']}
                         for c in req['candidates'] if c['modality']=='image']
            write(folder/'image-attachments.json',attachments)
            tasks.append({'qid':source['qid'],'variant':variant,'request_id':req['request_id'],
                          'request_file':str(folder/'request.json'),'status':'not_submitted',
                          'needs_image_delivery':len(attachments),
                          'source_request_sha256':sha(p),'source_baseline_sha256':sha(PREV/'baselines'/p.name)})
        byid={c['id']:c for c in cs}
        context={'qid':source['qid'],'question':source['question'],'common_table':source['common_table'],
                 'evidence':[byid[c] for c in initial]}
        write(OUT/'ordinary-reader-inputs'/source['qid']/'context.json',context)
        save_text(OUT/'ordinary-reader-inputs'/source['qid']/'prompt.txt',reader_prompt(context))
    write(OUT/'tasks.json',tasks)
    write(OUT/'manifest.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'source_seal_sha256':sha(PREV/'delivery-seal.json'),
          'questions':84,'selector_requests':len(tasks),'ordinary_reader_inputs':84,
          'primary_baseline':'bm25_clip_minmax','primary_budget':4,'variants':list(VARIANTS),
          'protocol_sha256':sha(ROOT/'docs/context-fusion-v17-protocol.md'),
          'implementation_sha256':sha(ROOT/'activeprobe/context_fusion_v17.py'),
          'builder_sha256':sha(__file__),'external_model_api_calls':0,
          'model_decisions_completed':0,'reader_answers_completed':0,
          'status':'inputs_ready_inference_not_run','prior_exposure':'v16 development labels used; six direct cases and shared sources exposed',
          'notes':'No score/weight retrieval was recomputed, no labels loaded by this builder, no LLM decisions synthesized.'})
    print('Prepared',len(tasks),'selector requests,84 ordinary reader contexts;0 model calls.')


def apply(qid,variant,decision_path):
    reqfile=OUT/'selector-inputs'/variant/qid/'request.json'
    req=read(reqfile);decision=read(decision_path)
    context,delta=materialize(req,decision);verify_images(context['evidence'])
    folder=OUT/'applied-decisions'/variant/qid
    if folder.exists():raise FileExistsError('decision already recorded; do not overwrite')
    write(folder/'decision.json',decision);write(folder/'context.json',context)
    save_text(folder/'reader-prompt.txt',reader_prompt(context))
    write(folder/'receipt.json',{'request_sha256':sha(reqfile),'decision_file_sha256':sha(decision_path),
          'context_digest':digest(context),'delta':delta,'recorded_utc':datetime.now(timezone.utc).isoformat(),
          'independent_reader_executed':False,'decision_provenance':'imported; provider trace must be recorded separately'})
    print('Validated selection and materialized original-only reader context:',folder)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare');a=sub.add_parser('apply');a.add_argument('--qid',required=True);a.add_argument('--variant',choices=VARIANTS,required=True);a.add_argument('--decision',type=Path,required=True)
    args=p.parse_args()
    if args.action=='prepare':prepare()
    else:apply(args.qid,args.variant,args.decision)
