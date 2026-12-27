#!/usr/bin/env python3
"""Verify actual prepared revision payloads and method links without model calls."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.native_context_v12_run import OUT,read,write,lockcheck,public_source,MODELS
from scripts.native_context_v12_revision_prepare import DEST,order_key
from activeprobe.native_cursor_v12 import image_receipt
import json


def main():
    lockcheck(OUT/'selection-lock.json');lockcheck(DEST/'input-lock.json')
    specs=read(DEST/'branches.json');jobs=read(DEST/'jobs.json');mapping=read(DEST/'method-map.json')
    assert len(jobs)==len(specs)<=720
    assert [order_key(b['name']) for b in specs]==sorted(order_key(b['name']) for b in specs)
    assert [j['name'] for j in jobs]==[b['name'] for b in specs]
    cases={c['case_id']:c for c in read(OUT/'packets.json')}
    states={(s['case_id'],s['target']):s for s in read(OUT/'states.json')}
    selections={(r['case_id'],r['target'],r['mode'],r['selector']):r for r in read(OUT/'selections.json')}
    by_name={s['name']:s for s in specs};pixels=0
    for spec,job in zip(specs,jobs):
        c=cases[spec['case_id']];state=states[spec['case_id'],spec['target']]
        assert state['status']=='ok' and spec['initial_answer']==state['initial_answer']
        assert job['model']==MODELS[spec['target']] and job['kind']=='revision'
        payload=json.loads(job['prompt'].split('\nINPUT:\n',1)[1])
        assert set(payload)=={'question','initial_observations','initial_answer','additional_observations'}
        assert payload['question']==c['question'] and payload['initial_answer']==state['initial_answer']
        assert payload['initial_observations']==[public_source(s) for s in c['initial_observations']]
        sources={s['quote_id']:s for s in c['candidates']}
        assert [s['quote_id'] for s in payload['additional_observations']]==spec['additional_ids']
        folder=Path(job['workspace']);assert folder.name==order_key('workspace:'+spec['name'])[:24]
        expected_paths=[]
        for s in payload['additional_observations']:
            source=sources[s['quote_id']]
            if spec['mode']=='pixels' and source['modality']=='image':
                path=folder/(s['quote_id']+Path(source['img_path']).suffix);expected_paths.append(str(path))
                assert s==public_source(source,path)
                assert image_receipt(path)['sha256']==source['image_sha256']
            else:assert s==public_source(source)
        assert [r['path'] for r in job['expected_images']]==expected_paths
        assert all(image_receipt(r['path'])==r for r in job['expected_images'])
        assert {str(p) for p in folder.iterdir()}==set(expected_paths)
        assert set(job['allowed_ids'])=={s['quote_id'] for s in payload['initial_observations']+payload['additional_observations']}
        pixels+=len(expected_paths)
        if spec['role']=='budget_two':assert len(spec['additional_ids'])==2
        elif spec['role']=='blank_control':assert spec['additional_ids']==[] and spec['mode']=='none'
        else:assert spec['role']=='full_pool_reference' and set(spec['additional_ids'])==set(sources)
    for row in mapping:
        key=row['case_id'],row['target'];c=cases[row['case_id']]
        if row['status']=='initial_dependency_failed':assert states[key]['status']!='ok';continue
        assert states[key]['status']=='ok'
        for method,name in row['method_to_branch'].items():
            spec=by_name[name];assert (spec['case_id'],spec['target'],spec['mode'])==(*key,row['mode'])
            if method.startswith('selector_'):
                sel=selections[key+(row['mode'],method.split('_')[1])];assert sel['status']=='ok';ids=sel['selected_ids']
            else:ids=c['actions'][c['ordinary'][method]['choice']]
            assert set(spec['additional_ids'])==set(ids)
        for method in row['missing_methods']:
            assert selections[key+(row['mode'],method.split('_')[1])]['status']!='ok'
        assert by_name[row['blank_control']]['role']=='blank_control'
        assert by_name[row['full_pool_reference']]['role']=='full_pool_reference'
    result={'passed':True,'prepared_jobs':len(jobs),'prepared_image_reads':pixels,'model_calls':0,
            'all_payloads_source_matched':True,'all_method_links_verified':True,'opaque_workspace_paths':True,
            'unselected_images_absent_from_each_workspace':True,'hash_order_verified':True}
    if (DEST/'audit.json').exists():assert read(DEST/'audit.json')==result
    else:write(DEST/'audit.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
