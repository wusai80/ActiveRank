#!/usr/bin/env python3
"""Blind source-grounded grading packets; rules fixed before revision outputs."""
from pathlib import Path
import hashlib,json,shutil,tempfile,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT as PHASE1,JUDGES,SEED,read,write,sha,lockcheck,public_source,make_job
from scripts.native_context_v12_revision_prepare import DEST as PREP
from activeprobe.native_cursor_v12 import image_receipt

GRADE=('Independently evaluate every anonymous answer against the frozen required units and its OWN available_sources. '
       'Full reference sources are provided to verify truth, not to give an answer evidence it never received. '
       'For a source marked text or ocr in an answer, use ONLY its supplied content string for that answer support; '
       'do not import facts, colors, cell positions or labels from that source image. For pixels_and_ocr, the image '
       'and OCR are available. Unsupported remembered facts earn no credit. The earlier model answer is not a source. '
       'A credit of 1 means correct, complete and supported by that answer\'s available evidence; 0.5 means correct '
       'and supported but materially incomplete; 0 means absent, wrong or unsupported. Abstention earns 0 for missing '
       'facts but is not an extra error. Record additional independent material errors separately; do NOT double-count '
       'an error already penalized within a required unit. Harmless verbosity is not an error. '
       'Frozen source hints may be wrong: verify against original source pixels. If the reference question/criteria '
       'cannot be consistently scored, mark reference_status unresolved for the WHOLE case, explain the source defect, '
       'and use null for ALL unit credits of ALL answers. Do not mark a case unresolved merely because some answers '
       'lack evidence. If required_units is empty, retain the preexisting unresolved status and give diagnostic reasons, '
       'empty credits objects, and no invented scoring units. Do not infer model or method identity. Identical answers '
       'with identical available evidence must have identical grades. No forced agreement with another judge. '
       'Return only JSON {"reference_status":"scorable or unresolved","reference_reason":"source-grounded explanation",'
       '"grades":[{"answer_id":"answer_001","credits":{"unit_id":0},"extra_material_errors":[],"reason":"concise justification"}]}. '
       'Every supplied answer and unit exactly once; extra_material_errors is a list of distinct material-error descriptions.\n')


def grade_check(value,packet):
    if not isinstance(value,dict) or set(value)!={'reference_status','reference_reason','grades'}:raise ValueError('invalid grade object')
    status=value['reference_status'];units={u['unit_id'] for u in packet['required_units']}
    if status not in ['scorable','unresolved'] or (not units and status!='unresolved'):raise ValueError('invalid reference status')
    if not isinstance(value['reference_reason'],str) or not value['reference_reason'].strip():raise ValueError('missing reference reason')
    if not isinstance(value['grades'],list):raise ValueError('invalid grades list')
    wanted={a['answer_id'] for a in packet['answers']};seen=set()
    for g in value['grades']:
        if not isinstance(g,dict) or set(g)!={'answer_id','credits','extra_material_errors','reason'}:raise ValueError('invalid grade row')
        aid=g['answer_id']
        if not isinstance(aid,str) or aid not in wanted or aid in seen:raise ValueError('unknown/duplicate answer grade')
        seen.add(aid)
        if not isinstance(g['credits'],dict) or set(g['credits'])!=units:raise ValueError('incorrect grade units')
        for v in g['credits'].values():
            if status=='unresolved':
                if v is not None:raise ValueError('unresolved case must have null credits throughout')
            elif type(v) not in (int,float) or v not in (0,.5,1):raise ValueError('invalid unit credit')
        if not isinstance(g['extra_material_errors'],list) or any(not isinstance(e,str) or not e.strip() for e in g['extra_material_errors']):raise ValueError('invalid extra errors')
        if not isinstance(g['reason'],str) or not g['reason'].strip():raise ValueError('missing grade reason')
    if seen!=wanted:raise ValueError('missing answer grade')
    equivalent={}
    by_id={a['answer_id']:a for a in packet['answers']}
    for g in value['grades']:
        a=by_id[g['answer_id']];key=json.dumps([a['answer'],a['available_sources']],sort_keys=True,ensure_ascii=False)
        score=(g['credits'],bool(g['extra_material_errors']))
        if key in equivalent and equivalent[key]!=score:raise ValueError('inconsistent grades for identical answer and evidence')
        equivalent[key]=score


def ordering(name):return hashlib.sha256((SEED+':grading:'+name).encode()).hexdigest()


def prepare(stage):
    lockcheck(stage/'answer-lock.json')
    dest=stage/'grading-preparation';dest.mkdir(exist_ok=False)
    cases=read(PHASE1/'packets.json');states=read(PHASE1/'states.json');rubric={r['case_id']:r for r in read(PHASE1/'rubric.json')['cases']}
    specs={r['name']:r for r in read(PREP/'branches.json')};answers=read(stage/'answers.json')
    workspace=Path(tempfile.mkdtemp(prefix='activerank-v12-grading-',dir='/private/tmp'))
    jobs=[];packets={};private={}
    for c in cases:
        cid=c['case_id'];folder=workspace/ordering(cid)[:24];folder.mkdir();receipts=[];sources=[]
        for s in c['initial_observations']+c['candidates']:
            path=None
            if s['modality']=='image':
                origin=Path(c['raw_image_root'])/s['img_path'];assert sha(origin)==s['image_sha256']
                path=folder/(s['quote_id']+origin.suffix);shutil.copyfile(origin,path);receipts.append(image_receipt(path))
            sources.append(public_source(s,path))
        e=[{'quote_id':s['quote_id'],'representation':'text'} for s in c['initial_observations']]
        rows=[]
        for s in states:
            if s['case_id']==cid and s['status']=='ok':
                rows.append({'private':'initial-'+cid+'-'+s['target'],'answer':s['initial_answer'],'available_sources':e})
        by_id={s['quote_id']:s for s in c['candidates']}
        for a in answers:
            spec=specs[a['name']]
            if spec['case_id']!=cid or a['status']!='ok':continue
            available=e+[{'quote_id':qid,'representation':('text' if by_id[qid]['modality']=='text' else 'pixels_and_ocr' if spec['mode']=='pixels' else 'ocr')} for qid in spec['additional_ids']]
            rows.append({'private':a['name'],'answer':a['answer'],'available_sources':available})
        rows.sort(key=lambda r:ordering(r['private']))
        public=[]
        for n,r in enumerate(rows,1):
            aid='answer_'+str(n).zfill(3);private[cid+':'+aid]=r['private']
            public.append({'answer_id':aid,'answer':r['answer'],'available_sources':r['available_sources']})
        rub=rubric[cid]
        packet={'question':c['question'],'required_units':rub['units'],'source_hints':rub['source_hints'],
                'preexisting_reference_issues':rub['preexisting_issues'],'full_reference_sources':sources,'answers':public}
        packets[cid]=packet
        for judge,model in JUDGES.items():
            job=make_job('grade-'+cid+'-'+judge,model,GRADE,packet,receipts,folder,'grading',[])
            job['prompt']=job['prompt'].replace('Use supplied OCR as a fallible aid; image pixels control when available.',
                 'Pixels control the full-source reference; each answer must be evaluated only against its own listed source representations.')
            jobs.append(job)
    jobs.sort(key=lambda j:ordering(j['name']))
    write(dest/'packets.json',packets);write(dest/'private-map.json',private);write(dest/'jobs.json',jobs)
    write(dest/'input-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()})
    return jobs
