"""Thin, pinned upstream selectors. No source-quota policy or label access.

Adaptive-k receives one common-space cosine list. LANCER keeps its original
subquestion/answerability prompts and aggregation, with explicit native images.
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path

REVISIONS={'adaptivek':'fc86f12d7786cc68e7bd21885457c06e07c7a38c',
           'lancer':'75be2d19c921a0805c64029055c967dd1dd4754d'}


class Upstream:
    def __init__(self, source_root):
        self.root=Path(source_root)
        self.receipts=json.loads((self.root/'manifest.json').read_text())
        expected=json.loads((Path(__file__).resolve().parents[1]/'outputs/mmqa-expansion-validation-20261126/source-audit/source-manifest.json').read_text())
        assert {(r['repo'],r['file'],r['git_blob']) for r in self.receipts}=={(r['repo'],r['file'],r['git_blob']) for r in expected}
        for r in self.receipts:
            key='adaptivek' if r['repo'].endswith('adaptive-k-retrieval') else 'lancer'
            assert r['revision']==REVISIONS[key]
            p=self.root/key/r['file'];data=p.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==r['git_blob']
        self.qg=self._module('qg');self.aj=self._module('aj');self.ca=self._module('ca')

    def _module(self,name):
        path=self.root/'lancer/src/lancer'/f'{name}.py'
        spec=importlib.util.spec_from_file_location('upstream_lancer_'+name,path)
        obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

    def adaptive_selector(self):
        import numpy as np
        import torch
        path=self.root/'adaptivek/adaptive-k-retrieval/retriever.py'
        tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Retriever')
        keep={'_is_ascending','_is_descending','find_threshold_largest_gap','find_threshold','adaptive_retrieve'}
        cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in keep]
        unit=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cls],type_ignores=[])
        ns={'np':np,'torch':torch};exec(compile(ast.fix_missing_locations(unit),str(path),'exec'),ns)
        obj=ns['Retriever']();obj.strategy='largest_gap';obj.ignore_below_median=False
        obj.ignore_extreme=0.;obj.ignore_extreme_tail=.1;obj.retrieve_more=5
        return obj


def adaptive_k(upstream, records, *, score_space, cap=30):
    """Original single-list largest-gap policy; disclosed final-context cap only."""
    import torch
    if type(cap) is not int or cap<0:raise ValueError('Nonnegative integer cap required')
    if not score_space:raise ValueError('Explicit common cosine-space provenance required')
    if len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate candidate IDs')
    for r in records:
        if r['score_space']!=score_space:raise ValueError('Mixed score spaces')
        if not math.isfinite(r['score']) or not -1.00001<=r['score']<=1.00001:raise ValueError('Not finite cosine similarity')
    ordered=sorted(records,key=lambda r:(-r['score'],r['id']))
    gap=None
    if len(ordered)<2:
        natural=len(ordered) # Explicit boundary adapter; upstream raises on singleton.
    else:
        obj=upstream.adaptive_selector();scores=torch.tensor([r['score'] for r in ordered],dtype=torch.float64)
        gap=int(obj.find_threshold(scores))
        with contextlib.redirect_stdout(io.StringIO()):
            rows=obj.adaptive_retrieve(scores,list(range(len(ordered))),[r['id'] for r in ordered])
        natural=len(rows)
        assert [r['chunk'] for r in rows]==[r['id'] for r in ordered[:natural]]
    return dict(method='Adaptive-k',selected_ids=[r['id'] for r in ordered[:min(natural,cap)]],
        natural_k=natural,cap=cap,largest_gap_index=gap,ordered_ids=[r['id'] for r in ordered],
        score_space=score_space,buffer=5,ignored_tail_fraction=.1,
        policy='Original largest-gap kernel; count is inclusive gap index+1+5; clip to cap, never fill.',
        selection_llm_calls=0)


def common_payload(question, table):
    return {'question':question,'documents':[dict(id='C01',library='table',title=table['title'],content=table['content'])],'images':[]}


def query_packet(upstream,question,table,n=2):
    # Query and shared table are the only inputs; no archived needs or candidates.
    prompt=upstream.qg.prompt_with_example(question,user_background='',title='',n=n)
    return prompt,common_payload(question,table),{}


def rating_packet(upstream,question,subquestion,record,table):
    data=common_payload(question,table);files={}
    if record['library']=='text':
        context={'title':record['title'],'text':record['content']}
        data['documents'].append({k:record[k] for k in ('id','library','title')})
    elif record['library']=='image':
        path=Path(record['image_path'])
        if not path.is_file():raise FileNotFoundError(path)
        filename=record['id']+'.png'
        context=record['title']+'\nThe original image is supplied as native attachment '+filename+'. Judge its visible content.'
        data['images']=[dict(id=record['id'],library='image',title=record['title'],file=filename)]
        files[filename]=str(path)
    else:raise ValueError('Expected text or image')
    return upstream.aj.prompt_rating_gen(question+'\n'+subquestion,context),data,files


def run_lancer(upstream,question,table,records,invoke,*,cap=30,n_subquestions=2,max_calls,aggregation='sum'):
    """Invoke(job,prompt,payload,files)->{'text': raw upstream response}.

    Caller owns immutable call receipts/resume and a no-retry transport. This
    function never reads labels, invents ratings or batches multiple judgments.
    """
    if type(cap) is not int or cap<0:raise ValueError('Invalid cap')
    if type(n_subquestions) is not int or n_subquestions<1:raise ValueError('Invalid subquestion count')
    if len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate candidate IDs')
    if aggregation not in ('sum','greedy-sum','greedy-alpha','greedy-coverage','rrf'):raise ValueError('Unknown upstream aggregation')
    if max_calls<1+len(records)*n_subquestions:raise ValueError('Insufficient declared call cap before dispatch')
    calls=0
    def call(job,packet):
        nonlocal calls
        if calls>=max_calls:raise RuntimeError('Call cap reached')
        calls+=1;response=invoke(job,*packet)
        if set(response)!={'text'} or not isinstance(response['text'],str):raise ValueError('Transport envelope must contain only text')
        return response['text']
    raw=call('QG',query_packet(upstream,question,table,n_subquestions))
    needs=upstream.qg.extract_subtopics(raw,n_subquestions)
    if len(needs)!=n_subquestions:raise ValueError('Wrong generated subquestion count; no semantic retry')
    ratings=[];raw_ratings=[]
    for record in records:
        row=[];raw_row=[]
        for j,need in enumerate(needs):
            output=call(f"{record['id']}_S{j+1}",rating_packet(upstream,question,need,record,table))
            # Keep original parser and preserve -1 invalid sentinel. Out-of-range
            # outputs fail this run rather than silently repair numerical ratings.
            rating=upstream.aj.str2int(output)
            if not -1<=rating<=5:raise ValueError('Out-of-range upstream rating')
            row.append(rating);raw_row.append(output)
        ratings.append(row);raw_ratings.append(raw_row)
    ordered,_=upstream.ca.coverage_based_aggregation([r['id'] for r in records],ratings,aggregation) if records else ([],{})
    return dict(method='LANCER',aggregation=aggregation,subquestions=needs,raw_subquestions=raw,
        ratings=ratings,raw_ratings=raw_ratings,ordered_ids=ordered,selected_ids=ordered[:cap],
        selection_calls=calls,unique_candidate_inspections=len(records),candidate_exposures=len(records)*n_subquestions,
        native_image_exposures=sum(r['library']=='image' for r in records)*n_subquestions,
        final_context_cap=cap,actual_selected=len(ordered[:cap]),
        adaptation='Same upstream prompts/parser/aggregation; shared table background and native images added; transport envelope only.')
