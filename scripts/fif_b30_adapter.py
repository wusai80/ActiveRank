"""FiF-B30: author agents/loop with explicit budget and metadata-graph adapters.

The original diagnostic and its snapshots remain unchanged. No labels are loaded.
"""
from collections import OrderedDict
from dataclasses import replace
import difflib
import hashlib
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
import types

import fif_pilot_adapter as prior
from mmqa_gpt_native_transport import write, sha

ROOT, REPO, POOL = prior.ROOT, prior.REPO, prior.POOL
OLD = prior.OUT
OUT = ROOT / 'outputs/fif-b30-pilot-20261206'
load = prior.load
MARKER = re.compile(r'<acquisition-record id="([a-z]+:[a-f0-9]+)"/>')


class PilotStop(BaseException):
    pass


class Budget:
    def __init__(self, allowed, limit=30):
        self.allowed=set(allowed)
        self.limit=limit
        self.paid=OrderedDict()
        self.events=[]

    @property
    def remaining(self): return self.limit-len(self.paid)

    def filter(self, keys, k=None):
        result=[]; new=set()
        for key in keys:
            if key not in self.allowed: continue
            if key not in self.paid and key not in new:
                if len(new)>=self.remaining: continue
                new.add(key)
            result.append(key)
            if k is not None and len(result)>=k:break
        return result

    def commit(self, keys, stage):
        keys=list(dict.fromkeys(keys))
        assert set(keys)<=self.allowed
        new=[k for k in keys if k not in self.paid]
        if len(new)>self.remaining: raise PilotStop('budget_guard_rejected_oversized_prompt')
        repeat=[k for k in keys if k in self.paid]
        for key in new:self.paid[key]=stage
        self.events.append(dict(stage=stage,shown=keys,new=new,repeated=repeat,
            cumulative=len(self.paid),remaining=self.remaining))


def graph_projection():
    """Retain source membership; expose original page titles in native document IDs."""
    from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
    folder=OUT/'graph';folder.mkdir(parents=True,exist_ok=True)
    oldmap=load(OLD/'record-to-node.json');renames={}
    for p in sorted((OLD/'graph').glob('*.json')):
        d=load(p)
        title=re.sub(r'[^\w .()-]', '_', d['title'])[:110].strip() or 'untitled'
        name=title+'__'+p.stem[:16]+'.json';renames[p.name]=name
        if not (folder/name).exists(): write(folder/name,d)
        else: assert load(folder/name)==d
    mapping={k:(renames[n[0]],n[1]) for k,n in oldmap.items()}
    ds=types.SimpleNamespace(image_components_dir='')
    artifacts=types.SimpleNamespace(multimodal_documents_path=str(folder),subimage_components_path='',image_summaries_path=str(OUT/'no-summaries'))
    graph=LayeredComponentGraph(ds,artifacts);graph.generate_from_files()
    return graph,mapping


def budgeted_author_class():
    import src.algorithm.fif.failure_is_feedback.fif_retriever as native
    source=Path(native.__file__).read_text()
    edits={
        'full_component_search(query_vec=query_vec, top_k=30)': 'full_component_search(query_vec=query_vec, top_k=10)',
        'max_eval_nodes = 30': 'max_eval_nodes = 10',
        'for _ in range(max(0, max_iters - 1)):\n': 'for _ in range(max(0, max_iters - 1)):\n            if self._budget.remaining == 0:\n                break\n',
    }
    modified=source
    for before,after in edits.items():
        assert modified.count(before)==1,before
        modified=modified.replace(before,after)
    patch=''.join(difflib.unified_diff(source.splitlines(True),modified.splitlines(True),fromfile='author/fif_retriever.py',tofile='adapter/fif_retriever.py'))
    p=OUT/'budget-loop.patch'
    if p.exists(): assert p.read_text()==patch
    else:p.write_text(patch)
    namespace=dict(native.__dict__)
    exec(compile(modified,'<FiF-B30-author-loop>','exec'),namespace)
    return namespace['ProStraRetriever']


class Scores:
    def __init__(self,q,mapping,budget):
        self.q=q; self.mapping=mapping;self.reverse={v:k for k,v in mapping.items()};self.budget=budget
        self.folder=OUT/'retrieval'/q['qid'];self.folder.mkdir(parents=True,exist_ok=True)
        self.cache={}

    def get(self,query):
        digest=hashlib.sha256(query.encode()).hexdigest()
        if digest in self.cache:return self.cache[digest]
        local=self.folder/digest;local.mkdir(exist_ok=True)
        target=local/f"scores-{self.q['index']:03}.json"
        first=load(OLD/f"scores-{self.q['index']:03}.json")
        if query==first['query']:
            data=first
        elif target.exists():data=load(target)
        else:
            request=local/f"plan-{self.q['index']:03}.json"
            if not request.exists():write(request,dict(qid=self.q['qid'],index=self.q['index'],tasks=[query]))
            remote='/home/ws/ActiveRank-fif-b30-20261206/'+self.q['qid']+'/'+digest
            ssh=['ssh','-x','-o','BatchMode=yes','dbpruner-remote']
            subprocess.run(ssh+['mkdir','-p',remote],check=True,capture_output=True,timeout=30)
            subprocess.run(['scp','-q',str(request),'dbpruner-remote:'+remote+'/'],check=True,capture_output=True,timeout=30)
            cmd=f'USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=4 /home/ws/ActiveRank-m3doc-20261116/.venv/bin/python /home/ws/ActiveRank-fif-pilot-20261206/score.py {remote}'
            proc=subprocess.run(ssh+[cmd],capture_output=True,text=True,timeout=300)
            (local/'encoder.log').write_text(proc.stdout+'\n'+proc.stderr)
            if proc.returncode:raise PilotStop('query_encoder_failed: '+str(local/'encoder.log'))
            subprocess.run(['scp','-q',f'dbpruner-remote:{remote}/{target.name}',str(target)],check=True,capture_output=True,timeout=30)
            data=load(target)
        assert data['query']==query and data['qid']==self.q['qid']
        assert {r['key'] for r in data['scores']}==self.budget.allowed
        rows=sorted(data['scores'],key=lambda r:(-r['score'],r['key']))
        self.cache[digest]=rows
        return rows

    def encode_online(self,enc_input,parameters):
        # The index adapter uses the exact query string as its handle; score computation
        # uses the pinned GME encoder, never placeholder similarity values.
        self.get(enc_input.text)
        return types.SimpleNamespace(tensors=None),None

    def full_component_search(self,query_vec,top_k):
        keys=self.budget.filter([r['key'] for r in self.get(query_vec)],top_k)
        return [self.mapping[k] for k in keys]

    def document_search(self,query_vec,top_k,depth=1):
        scores={}
        for row in self.get(query_vec):
            doc=self.mapping[row['key']][0]
            scores[doc]=max(scores.get(doc,float('-inf')),row['score'])
        return sorted(scores.items(),key=lambda r:(-r[1],r[0]))[:top_k]

    def component_search(self,nids,depth,query_vec_list,top_k):
        assert len(query_vec_list)==1
        allowed={self.reverse[tuple(n)] for n in nids if tuple(n) in self.reverse}
        rows=[r for r in self.get(query_vec_list[0]) if r['key'] in allowed]
        keys=self.budget.filter([r['key'] for r in rows],top_k)
        bykey={r['key']:r['score'] for r in rows}
        return [(self.mapping[k],bykey[k]) for k in keys]


class Transport:
    _model_name='gpt-6-astra'
    def __init__(self,q,budget,pathkeys):
        self.q=q;self.budget=budget;self.pathkeys=pathkeys;self.seq=0

    def infer(self,gen_input,parameters):
        self.seq+=1
        if self.seq>20:raise PilotStop('pilot_call_cap_20_per_question')
        stage=f'b30-{self.seq:03}'
        keys=MARKER.findall(gen_input.text_prompt)
        for path in gen_input.image_paths or []:
            assert str(Path(path).resolve()) in self.pathkeys,'Unmapped image attachment'
            key=self.pathkeys[str(Path(path).resolve())]
            assert key in keys,'Image lacks record provenance marker'
        self.budget.commit(keys,stage)
        clean=replace(gen_input,text_prompt=MARKER.sub('',gen_input.text_prompt))
        native=prior.NativeLLM(self.q,stage,list(self.budget.paid))
        prior.OUT=OUT
        try:
            result=native.infer(clean,parameters)
        except Exception as exc:
            raise PilotStop('transport_failed_without_retry: '+str(exc)) from exc
        event=self.budget.events[-1]
        event['prompt_sha256']=hashlib.sha256(clean.text_prompt.encode()).hexdigest()
        p=OUT/'ledger'/self.q['qid']/f'{self.seq:03}.json'
        if p.exists():assert load(p)==event
        else:write(p,event)
        print(json.dumps(dict(qid=self.q['qid'],call=self.seq,new=len(event['new']),paid=len(self.budget.paid))),flush=True)
        return result


def run():
    from src.algorithm.fif.failure_is_feedback.agent._base_agent import BaseAgent
    from src.algorithm.fif.failure_is_feedback.agent.subquery_planner import SubqueryPlanner
    from src.algorithm.fif.failure_is_feedback.agent.orchestrator import Orchestrator
    from src.algorithm.fif.failure_is_feedback.agent.multistrategy_retriever import MultiStrategyRetriever
    from src.algorithm.fif.failure_is_feedback.agent.evaluator import RetrievalEvaluator
    from src.algorithm.fif.failure_is_feedback.agent.reranker import Reranker
    from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import Subtask,SubtaskPrediction
    from src.algorithm.fif.data_structure.query.query import Query
    Native=budgeted_author_class()
    protocol=load(OUT/'protocol.json')
    for p,h in protocol['hashes'].items():assert sha(ROOT/p)==h,p
    questions=load(POOL/'inference-questions.json')[:2]
    graph,mapping=graph_projection()
    # Preserve source prompts: render provenance markers for the ledger, then strip
    # them before submission. No acquired content may bypass this instrumentation.
    pathkeys={}
    for key,nid in mapping.items():
        comp=graph.get_node_by_nid(*nid).get_component()
        original=comp.serialize_into_prompt
        if key.startswith('image:'):
            _,images,_=original(1)
            assert len(images)==1
            pathkeys[str(Path(images[0]).resolve())]=key
        def wrapped(index,_f=original,_key=key):
            text,images,next_index=_f(index)
            return f'<acquisition-record id="{_key}"/>'+text,images,next_index
        comp.serialize_into_prompt=wrapped
    # Replace encoder/client interfaces only; preserve native retrieval decisions.
    def query_handle(self,subtask):
        self._embedder.get(subtask)
        return subtask
    BaseAgent._embed_query_vector=query_handle
    original_filter=BaseAgent._filter_with_tree_indexer
    def budget_filter(self,neighbors,query_vec,k,depth=1):
        index=self._tree_indexer
        valid=[n for n in neighbors if index.reverse.get(n.get_nid()) in index.budget.allowed]
        result=original_filter(self,valid,query_vec,k,depth=depth)
        bykey={index.reverse[n.get_nid()]:n for n in result}
        return [bykey[key] for key in index.budget.filter(list(bykey),k)]
    BaseAgent._filter_with_tree_indexer=budget_filter
    for q in questions:
        terminal=OUT/'terminal'/f"P{q['index']:03}.json"
        if terminal.exists():continue
        oldscores=load(OLD/f"scores-{q['index']:03}.json")
        budget=Budget([r['key'] for r in oldscores['scores']])
        scores=Scores(q,mapping,budget);llm=Transport(q,budget,pathkeys)
        r=Native.__new__(Native);r._budget=budget;r._lcg=graph
        r._tree_indexer=scores;r._embedder=scores
        r._embed_query_vector=lambda text: (scores.get(text) and text)
        r._parameters=types.SimpleNamespace(num_iterations=8)
        r._output_directory=str(OUT/'native');r._details_dir=str(OUT/'native/details');r._run_name='fif-b30'
        Path(r._details_dir).mkdir(parents=True,exist_ok=True)
        r._subtask_updater=SubqueryPlanner(llm=llm,reasoning_effort='high')
        cached=load(OLD/f"plan-{q['index']:03}.json")
        def initial(query,subtask_list,_cached=cached):
            subtask_list.set_subtasks([Subtask(retrieval_subtask=t) for t in _cached['tasks']])
            return SubtaskPrediction(retrieval_subtasks=_cached['tasks'],parsed_output=_cached['parsed_output'])
        r._subtask_updater.initial_split=initial
        r._orchestrator=Orchestrator(llm=llm,reasoning_effort='high')
        r._gradual_retriever=MultiStrategyRetriever(graph=graph,tree_indexer=scores,embedder=scores,llm=llm,reasoning_effort='high',component_char_limit=2048)
        r._evaluator=RetrievalEvaluator(llm=llm,reasoning_effort='high',component_char_limit=2048)
        r._reranker=Reranker(llm=llm,reasoning_effort='high',component_char_limit=2048)
        try:
            r.retrieve(q['index'],Query(q['qid'],q['question'],None,[]))
            status='complete'
        except PilotStop as exc:status=str(exc)
        write(terminal,dict(qid=q['qid'],index=q['index'],status=status,
            acquired=list(budget.paid),paid=len(budget.paid),remaining=budget.remaining,
            new_calls=min(llm.seq,20),initial_planner_reused=True,
            initial_planner_source=str(OLD/f"plan-{q['index']:03}.json"),
            protocol_sha256=sha(OUT/'protocol.json')))
        if status!='complete':raise RuntimeError(status)


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    budgeted_author_class()
    files=[Path(__file__),ROOT/'scripts/fif_pilot_adapter.py',ROOT/'scripts/mmqa_gpt_native_transport.py',ROOT/'scripts/score_fif_pilot_remote.py']
    files+=list((REPO/'src/algorithm/fif').rglob('*.py'))
    obj=dict(name='FiF-B30 metadata-graph adaptation',questions=2,initial_batch=10,total_acquisition_budget=30,
        qids=[q['qid'] for q in load(POOL/'inference-questions.json')[:2]],
        max_new_calls_per_question=20,max_iterations=8,cached_planner_calls=2,
        backend='gpt-6-astra/high; GME-Qwen2-VL-2B pinned existing encoder',
        candidate_pool='same frozen H800 text + H800 image per question',
        document_score='maximum GME score of eligible child components; no subcomponents',
        corpus='existing source-URL groups; original titles in document filenames; no fabricated hyperlinks',
        budget='all records whose content is supplied to any LLM call, including rejected candidates; repeated records count once but all tokens counted',
        metadata='titles and vector scores uncharged; no generated summaries',
        stopping='author Stop or8iterations; additional acquisition stop atB30; final reranker sees only paid records',
        early_diagnostic_outcomes_exposed=True,parameter_tuning=False,
        hashes={str(p.relative_to(ROOT)):sha(p) for p in files})
    if (OUT/'protocol.json').exists():assert load(OUT/'protocol.json')==obj
    else:write(OUT/'protocol.json',obj)


if __name__=='__main__':
    prior.bootstrap()
    {'freeze':freeze,'run':run}[sys.argv[1]]()
