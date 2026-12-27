"""Interface-only adapters for an author-code FiF initial-step diagnostic.

Uses a URL-grouped projection of the existing corpus, no invented hyperlinks.
This is not the authors' native graph/encoder configuration or a full FiF run.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'upstream/failure_is_feedback'
OUT = ROOT / 'outputs/fif-author-pilot-20261206'
POOL = ROOT / 'outputs/ease-independent100-pool-20261205'
load = lambda p: json.loads(Path(p).read_text())


def bootstrap():
    sys.path.insert(0, str(REPO))
    env = types.ModuleType('env')
    env.WORK_DIRECTORY = str(REPO)
    env.CONFIG_DIR = 'config'
    env.MNT_DIRECTORY = str(OUT / 'mount')
    sys.modules['env'] = env
    # Inject only the backend registry, avoiding eager imports of unused providers.
    # All FiF agents, prompts, data structures and retrieval logic remain upstream.
    from src.model.mllm.base_mllm import BaseMLLM
    from src.model.embedder.base_embedder import BaseEmbedder
    module = types.ModuleType('src.model.registry')
    module.BaseMLLM = BaseMLLM
    module.BaseEmbedder = BaseEmbedder
    module.MODEL_REGISTRY = {}
    sys.modules[module.__name__] = module
    module = types.ModuleType('src.model.embedder.registry')
    module.EMBEDDER_REGISTRY = {}
    sys.modules[module.__name__] = module


def prepare_graph():
    from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
    from src.dataset.utils import MMDocConstants
    from mmqa_gpt_native_transport import write, sha
    folder = OUT / 'graph'
    folder.mkdir(exist_ok=True)
    receipts = load(POOL / 'image-receipts.json')['files']
    documents, mapping = {}, {}
    for modality in ['text', 'image']:
        for row in load(POOL / f'{modality}-catalog.json'):
            if modality == 'image' and row['id'] not in receipts:
                continue
            # Existing page membership only, never evidence labels or q-specific co-occurrence.
            url = row.get('url') or ('isolated:' + modality + ':' + row['id'])
            name = hashlib.sha256(url.encode()).hexdigest() + '.json'
            d = documents.setdefault(name, dict(title=row['title'], hierarchy={},
                text={}, image={}, table={}, sentence={}, table_segment={}, subimage={}))
            cid = modality + '_' + row['id']
            if modality == 'text':
                d['text'][cid] = {'text': row['text'], 'edges': []}
            else:
                d['image'][cid] = {'filename': receipts[row['id']]['path'], 'caption': {'text': ''}, 'edges': []}
            d['hierarchy'].setdefault(MMDocConstants.COMPONENTS.value, []).append(cid)
            mapping[modality + ':' + row['id']] = [name, cid]
    for name, value in documents.items():
        path = folder / name
        if path.exists():
            assert load(path) == value
        else:
            write(path, value)
    dataset = types.SimpleNamespace(image_components_dir='')
    artifacts = types.SimpleNamespace(multimodal_documents_path=str(folder),
        subimage_components_path='', image_summaries_path=str(OUT / 'no-image-summaries'))
    graph = LayeredComponentGraph(dataset, artifacts)
    graph.generate_from_files()
    # Exercise native image serialization for every image, not just title matching.
    checked = 0
    for key, (name, cid) in mapping.items():
        if key.startswith('image:'):
            _, images, _ = graph.get_node_by_nid(name, cid).get_component().serialize_into_prompt(0)
            assert len(images) == 1 and Path(images[0]).is_file(), key
            checked += 1
    for name, value in [('record-to-node.json', mapping), ('graph-validation.json', dict(
        documents=len(documents), components=len(mapping), images_serialized=checked,
        navigation_edges=0, grouping='exact existing source URL; isolated record if URL absent',
        fabricated_edges=False, support_labels_used=False, llm_calls=0,
        shared_tables='query-provided context; not globally searchable graph evidence'))]:
        path = OUT / name
        if not path.exists(): write(path, value)
        else: assert load(path) == value
    return graph, mapping


class NativeLLM:
    _model_name = 'gpt-6-astra'

    def __init__(self, q, stage, records=None):
        self.q, self.stage, self.records = q, stage, records or []

    def infer(self, gen_input, parameters):
        from PIL import Image
        import mmqa_gpt_native_transport as transport
        from src.model.mllm.data_structure.output import GenerationOutput, GenMetadata, APIUsage
        transport.OUT = OUT
        job = f"P{self.q['index']:03}-{self.stage}"
        workspace = OUT / 'inputs' / job
        workspace.mkdir(parents=True, exist_ok=True)
        attachments = []
        for i, path in enumerate(gen_input.image_paths or []):
            name = f'image-{i:03}.png'
            target = workspace / name
            if not target.exists():
                with Image.open(path) as image:
                    image.convert('RGB').save(target)
            attachments.append({'file': name})
        metadata = {r['qid']: r for r in load(POOL / 'questions.json')}
        tid = metadata[self.q['qid']]['metadata']['table_id']
        table = next(t for t in load(POOL / 'common-tables.json') if t['id'] == tid)
        data = {'question': self.q['question'], 'shared_table_context': table,
                'documents': [], 'images': attachments}
        if not (workspace / 'input.json').exists(): transport.write(workspace / 'input.json', data)
        assert load(workspace / 'input.json') == data
        assert len(set(self.records)) <= 30
        ledger = {'qid': self.q['qid'], 'stage': self.stage, 'acquired_records': self.records,
                  'unique_record_count': len(set(self.records)), 'image_attachments': len(attachments),
                  'shared_table_charged': False, 'all_llm_inspected_candidates_charged': True}
        if not (workspace / 'acquisition-ledger.json').exists():
            transport.write(workspace / 'acquisition-ledger.json', ledger)
        prompt = gen_input.system_prompt + '\n' + gen_input.text_prompt
        result = transport.call(job, workspace, prompt)
        usage = result['usage']
        return GenerationOutput(text=json.dumps(result['response'])), GenMetadata(api_usage=APIUsage(
            model=transport.MODEL, input_tokens=usage.get('input_tokens', 0),
            output_tokens=usage.get('output_tokens', 0), cached_input_tokens=usage.get('cached_input_tokens', 0)))


def plan():
    from src.algorithm.fif.failure_is_feedback.agent.subquery_planner import SubqueryPlanner
    from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import SubtasksList
    from mmqa_gpt_native_transport import write
    qs = load(POOL / 'inference-questions.json')[:2]
    for q in qs:
        target = OUT / f"plan-{q['index']:03}.json"
        if target.exists(): continue
        subtasks = SubtasksList()
        prediction = SubqueryPlanner(llm=NativeLLM(q, 'plan'), reasoning_effort='high').initial_split(q['question'], subtasks)
        assert prediction.retrieval_subtasks
        write(target, dict(qid=q['qid'], index=q['index'], tasks=prediction.retrieval_subtasks,
                           parsed_output=prediction.parsed_output))


def evaluate():
    import torch
    from src.algorithm.fif.failure_is_feedback.fif_retriever import ProStraRetriever
    from src.algorithm.fif.failure_is_feedback.agent.evaluator import RetrievalEvaluator
    from src.algorithm.fif.failure_is_feedback.data_structure.subtasks import Subtask, SubtasksList
    from mmqa_gpt_native_transport import write
    graph, mapping = prepare_graph()
    for q in load(POOL / 'inference-questions.json')[:2]:
        target = OUT / f"initial-result-{q['index']:03}.json"
        if target.exists(): continue
        scores = load(OUT / f"scores-{q['index']:03}.json")
        plan = load(OUT / f"plan-{q['index']:03}.json")
        assert scores['qid'] == q['qid'] and scores['query'] == plan['tasks'][0]
        top = sorted(scores['scores'], key=lambda r: (-r['score'], r['key']))[:30]
        ids = [r['key'] for r in top]
        assert len(ids) == len(set(ids)) == 30
        nodes = [tuple(mapping[key]) for key in ids]
        class CachedIndexer:
            def full_component_search(self, query_vec, top_k):
                assert top_k == 30
                return nodes
        retriever = ProStraRetriever.__new__(ProStraRetriever)
        # The score file is an exact GME evaluation of this same first subtask.
        retriever._embed_query_vector = lambda text: (torch.zeros(1) if text == scores['query'] else (_ for _ in ()).throw(ValueError('Unscored query')))
        retriever._tree_indexer = CachedIndexer()
        retriever._lcg = graph
        retriever._evaluator = RetrievalEvaluator(llm=NativeLLM(q, 'initial-evaluation', ids),
            reasoning_effort='high', component_char_limit=2048)
        subtasks = SubtasksList()
        subtasks.set_subtasks([Subtask(retrieval_subtask=t) for t in plan['tasks']])
        result = retriever._initial_vector_retrieval(q['question'], plan['tasks'][0], subtasks)
        write(target, dict(qid=q['qid'], acquired_records=ids, acquired_count=30,
            status=result.final_status, subtasks=[s.to_dict() for s in subtasks.get_subtasks()],
            evaluator_output=result.evaluator_result.parsed_output,
            budget_remaining=0, further_acquisition_blocked=True,
            full_fif_run=False, graph_navigation_tested=False,
            note='Exact author initial step under matched GME/GPT backends; B30 exhausted before traversal.'))


if __name__ == '__main__':
    bootstrap()
    {'graph': prepare_graph, 'plan': plan, 'evaluate': evaluate}[sys.argv[1]]()
