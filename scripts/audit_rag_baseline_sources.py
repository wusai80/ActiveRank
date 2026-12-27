"""Offline source smoke checks. No model/network calls; no benchmark inputs."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random
import types

ROOT=Path(__file__).resolve().parents[1]
SRC=Path('/tmp/activerank-rag-source-review-20261126')
OUT=ROOT/'outputs/mmqa-expansion-validation-20261126/source-audit'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    import numpy as np
    import torch
    receipts=json.loads((SRC/'manifest.json').read_text())
    for r in receipts:
        data=Path(r['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==r['sha256']
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==r['git_blob']
    path=SRC/'adaptivek/adaptive-k-retrieval/retriever.py'
    tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Retriever')
    keep={'_is_ascending','_is_descending','find_threshold_largest_gap','find_threshold','adaptive_retrieve'}
    # Extract unmodified function ASTs to avoid whole-app config/model initialization.
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in keep]
    unit=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cls],type_ignores=[])
    ns={'np':np,'torch':torch};exec(compile(ast.fix_missing_locations(unit),str(path),'exec'),ns)
    obj=ns['Retriever']();obj.strategy='largest_gap';obj.ignore_below_median=False
    obj.ignore_extreme=0.;obj.ignore_extreme_tail=.1;obj.retrieve_more=5
    rng=random.Random(261126);checks=0
    for n in [2,3,8,10,36,72]:
        for _ in range(20):
            scores=torch.tensor(sorted([rng.random() for _ in range(n)],reverse=True),dtype=torch.float64)
            diffs=[float(scores[i]-scores[i+1]) for i in range(n-1)]
            end=n-1-int((n-1)*.1);expected=max(range(end),key=lambda i:diffs[i])
            assert int(obj.find_threshold(scores))==expected
            with contextlib.redirect_stdout(io.StringIO()):
                rows=obj.adaptive_retrieve(scores,list(range(n)),[f'doc{i}' for i in range(n)])
            assert len(rows)==min(n,expected+1+5)
            assert [int(r['psg_id']) for r in rows]==list(range(len(rows)))
            checks+=1
    try:obj.find_threshold([.5])
    except ValueError:small='raises ValueError; adapter must handle <=1 candidates explicitly'
    else:raise AssertionError('Unexpected singleton behavior')
    flat=int(obj.find_threshold(torch.ones(36)))
    ca=module('source_lancer_ca',SRC/'lancer/src/lancer/ca.py')
    aj=module('source_lancer_aj',SRC/'lancer/src/lancer/aj.py')
    qg=module('source_lancer_qg',SRC/'lancer/src/lancer/qg.py')
    ids=['A','B','C','D'];ratings=[[5,0],[4,0],[0,3],[0,0]]
    orders={}
    for method in ['sum','greedy-sum','greedy-coverage','greedy-alpha','rrf']:
        order,scores=ca.coverage_based_aggregation(ids,ratings,method)
        assert len(order)==len(ids) and set(order)==set(ids)
        assert list(scores)==order
        assert list(scores.values())==[1/(i+1) for i in range(4)]
        orders[method]=order
    assert orders['sum'][:2]==['A','B']
    assert orders['greedy-sum'][:2]==['A','C']
    assert orders['greedy-alpha'][:2]==['A','C']
    assert orders['greedy-coverage'][:2]==['C','B'] # tied first-step gain follows upstream NumPy sort
    class FakeLLM:
        def generate_questions(self,prompts):
            self.q_prompts=prompts;return ['<START OF LIST>\n- Need A?\n- Need B?\n<END OF LIST>']
        def generate_ratings(self,prompts):
            self.rating_prompts=prompts;return ['5','0','0','4','2','2']
    fake=FakeLLM();queries={'Q':'Question?'}
    subs=qg.question_generation(fake,queries,n_subquestions=2)
    assert subs=={'Q':['Need A?','Need B?']}
    docs={'Q':[{'title':'D1','text':'body1'},{'title':'D2','text':'body2'},{'title':'D3','text':'body3'}]}
    with contextlib.redirect_stderr(io.StringIO()):r=aj.answerability_judment(fake,subs,docs,queries)
    assert r=={'Q':[[5,0],[0,4],[2,2]]}
    assert len(fake.rating_prompts)==6 and all('body' in p for p in fake.rating_prompts)
    parser={s:aj.str2int(s) for s in ['5','invalid','10','6','-1']}
    assert parser=={'5':5,'invalid':-1,'10':1,'6':6,'-1':-1}
    assert 'image' not in aj.prompt_rating_gen('Q',{'title':'T','text':'body','image_url':'hidden-image-marker'})
    report=dict(status='offline_kernel_checks_complete',source_files_hash_verified=len(receipts),
        adaptivek=dict(source='Unmodified AST of five selected methods; whole package was not initialized.',score_vectors_checked=checks,
            largest_gap_and_buffer_match=True,flat36_gap_index=flat,flat36_return_count=min(36,flat+1+5),singleton=small),
        lancer=dict(source='Unmodified ca.py/aj.py/qg.py modules; fake LLM only.',aggregation_orders=orders,
            fake_query_generation_prompts=1,fake_judgment_prompts=6,rating_matrix_shape=[3,2],parser_edge_cases=parser,
            output_scores='Aggregation wrapper returns reciprocal-rank values, not original utility; preserve returned order.',
            native_image_transport=False,subquestion_input_mutated_by_concat=True),
        environment=dict(numpy=np.__version__,torch=torch.__version__),
        real_llm_calls=0,new_test_questions_read=False,full_package_install_or_end_to_end_reproduction=False)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'kernel-checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (OUT/'source-manifest.json').write_text(json.dumps(receipts,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
