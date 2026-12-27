#!/usr/bin/env python3
"""Prepare paired counterfactual answers after all selections are frozen; no API calls."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import shutil
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT,MODELS,MODES,SEED,ANSWER,read,write,sha,lockcheck,public_source,make_job
from activeprobe.native_cursor_v12 import image_receipt
DEST=ROOT/'outputs/native-context-v12-revision-preparation'
REVISION=('Reconsider and revise your initial answer using the initial observations and the supplied additional evidence. '
          'The initial answer may be wrong; the observations determine support. '+ANSWER)


def order_key(name):return hashlib.sha256((SEED+':'+name).encode()).hexdigest()


def branches(cases,states,selections):
    case_map={c['case_id']:c for c in cases}
    choices={(r['case_id'],r['target'],r['mode'],r['selector']):r for r in selections}
    result=[];mapping=[]
    for s in states:
        cid,target=s['case_id'],s['target'];c=case_map[cid]
        if s['status']!='ok':
            mapping.append({'case_id':cid,'target':target,'status':'initial_dependency_failed'});continue
        base={'case_id':cid,'target':target,'initial_answer':s['initial_answer']}
        blank=f'revise-{cid}-{target}-blank'
        result.append(dict(base,name=blank,mode='none',role='blank_control',additional_ids=[]))
        for mode in MODES:
            full=f'revise-{cid}-{target}-{mode}-full'
            result.append(dict(base,name=full,mode=mode,role='full_pool_reference',additional_ids=sorted(x['quote_id'] for x in c['candidates'])))
            methods={m:v['choice'] for m,v in c['ordinary'].items()}
            missing=[]
            for selector in MODELS:
                r=choices[cid,target,mode,selector]
                if r['status']=='ok':methods['selector_'+selector]=r['choice']
                else:missing.append('selector_'+selector)
            # Canonical sets, independent of selector ranking/order or method names.
            grouped={}
            for method,choice in methods.items():
                key=tuple(sorted(c['actions'][choice]));grouped.setdefault(key,[]).append(method)
            linked={}
            for ids in sorted(grouped):
                suffix=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
                name=f'revise-{cid}-{target}-{mode}-{suffix}'
                result.append(dict(base,name=name,mode=mode,role='budget_two',additional_ids=list(ids)))
                for method in grouped[ids]:linked[method]=name
            mapping.append({'case_id':cid,'target':target,'mode':mode,'status':'prepared',
                            'method_to_branch':linked,'missing_methods':missing,'blank_control':blank,'full_pool_reference':full})
    if len({r['name'] for r in result})!=len(result):raise ValueError('branch ID collision')
    if len(result)>720:raise ValueError('revision cap exceeded')
    return sorted(result,key=lambda r:order_key(r['name'])),mapping


def prepare():
    for n in ['input-lock.json','source-lock.json','initial-lock.json','normalization-amendment-lock.json','selection-lock.json']:lockcheck(OUT/n)
    if not read(OUT/'phase1-audit.json')['passed']:raise ValueError('phase-one audit required')
    cases=read(OUT/'packets.json');states=read(OUT/'states.json');selected=read(OUT/'selections.json')
    specs,mapping=branches(cases,states,selected);by_case={c['case_id']:c for c in cases}
    DEST.mkdir(exist_ok=False)
    workspace=Path(tempfile.mkdtemp(prefix='activerank-v12-revisions-',dir='/private/tmp'))
    jobs=[]
    for b in specs:
        c=by_case[b['case_id']];sources={x['quote_id']:x for x in c['candidates']}
        # File paths shown to models must not disclose branch role or method.
        folder=workspace/order_key('workspace:'+b['name'])[:24];folder.mkdir()
        observations=[public_source(x) for x in c['initial_observations']];extra=[];receipts=[]
        for qid in b['additional_ids']:
            s=sources[qid];path=None
            if b['mode']=='pixels' and s['modality']=='image':
                source=Path(c['raw_image_root'])/s['img_path']
                if sha(source)!=s['image_sha256']:raise ValueError('changed source')
                path=folder/(qid+source.suffix);shutil.copyfile(source,path);receipts.append(image_receipt(path))
            extra.append(public_source(s,path))
        payload={'question':c['question'],'initial_observations':observations,'initial_answer':b['initial_answer'],
                 'additional_observations':extra}
        # No selector, method, selector rationale, full-pool label or unselected evidence.
        job=make_job(b['name'],MODELS[b['target']],REVISION,payload,receipts,folder,'revision',
                     [x['quote_id'] for x in observations+extra])
        jobs.append(job)
    write(DEST/'branches.json',specs);write(DEST/'method-map.json',mapping);write(DEST/'jobs.json',jobs)
    config={'status':'prepared_not_executed','planned_revision_requests':len(jobs),'revision_request_cap':720,
            'source_selection_lock_sha256':sha(OUT/'selection-lock.json'),'workspace_root':str(workspace),
            'branch_role_counts':dict(Counter(b['role'] for b in specs)),
            'initial_dependency_failures':sum(s['status']!='ok' for s in states),
            'ordering':'sha256(seed + colon + branch name)','seed':SEED,'actual_revision_requests':0,
            'deduplicate_same_sets':True,'method_labels_and_selector_reasons_hidden':True}
    write(DEST/'config.json',config)
    snapshot=DEST/'snapshot';snapshot.mkdir()
    for name in ['scripts/native_context_v12_revision_prepare.py','activeprobe/native_cursor_v12_normalized.py',
                 'scripts/native_context_v12_run.py','docs/native-context-v12-run-protocol.md',
                 'docs/native-context-v12-normalization-amendment.md','docs/native-context-v12-execution-deviations.md']:
        shutil.copyfile(ROOT/name,snapshot/Path(name).name)
    write(DEST/'input-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(DEST.rglob('*')) if p.is_file()})
    print(json.dumps(config,ensure_ascii=False,indent=2))


if __name__=='__main__':prepare()
