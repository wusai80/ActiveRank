"""Prepare new Multi-News inputs without reading evaluation labels or calling models."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();s=a.source;o=a.output
    if (o/'manifest.json').exists():
        raise SystemExit('Frozen manifest already exists; verify it or use a new output directory')
    assert sha(s/'multi-queries.jsonl')=='404914a12ad85ad96aef65b4f35563186e734bd7e8c7abec97777346be675fa1'
    queries={x['id']:x['request'] for x in map(json.loads,(s/'multi-queries.jsonl').read_text().splitlines())}
    assert len(queries)==100
    oldroot=Path('/private/tmp/activerank-lancer-reproduction/LANCER/data')
    old_queries={}
    for path,idkey,textkey in [('crux-mds-duc04.request.jsonl','id','request'),('neuclir24-test-request.jsonl','request_id','problem_statement')]:
        for line in (oldroot/path).read_text().splitlines():
            x=json.loads(line);old_queries[str(x[idkey])]=x[textkey]
    norm=lambda text:re.sub(r'\s+',' ',text).strip().lower()
    assert not (set(queries)&set(old_queries))
    assert not ({norm(q) for q in queries.values()} & {norm(q) for q in old_queries.values()})
    definitions={'bm25':'bm25.default.crux-mds-multi_news.trec','splade':'splade-v3.crux-mds-multi_news.trec','qwen3':'qwen3-embedding-8b.crux-mds-multi_news.trec'}
    tree=json.loads(Path('/private/tmp/activerank-paper-increments/DylanJoo__crux-tree.json').read_text())
    expected={x['path']:x['sha'] for x in tree['tree']['tree'] if x['type']=='blob'}
    runs={};sources=[]
    for name,filename in definitions.items():
        path=s/'runs'/filename;b=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected['runs/'+filename]
        rows=defaultdict(list)
        for line in b.decode().splitlines():
            q,_,d,rank,score,_=line.split()
            if int(rank)<=100:rows[q].append({'id':d,'rank':int(rank),'score':float(score)})
        assert set(rows)==set(queries)
        for q,rs in rows.items():
            assert [r['rank'] for r in rs]==list(range(1,101))
            assert len({r['id'] for r in rs})==100
        runs[name]=dict(rows);sources.append({'path':str(path),'sha256':sha(path),'git_blob_sha1':expected['runs/'+filename]})
    gate={};rrf={};rankmaps={}
    for q in queries:
        rankmaps[q]={name:{r['id']:r['rank'] for r in runs[name][q]} for name in runs}
        own={r['id'] for r in runs['qwen3'][q][:10]}
        others=[{r['id'] for r in runs[name][q][:10]} for name in ['bm25','splade']]
        gate[q]=sum(1-len(own&t)/len(own|t) for t in others)/2
        candidates=[r['id'] for r in runs['qwen3'][q]]
        scores={d:sum(1/(60+ranks[d]) for ranks in rankmaps[q].values() if d in ranks) for d in candidates}
        rrf[q]={'scores':scores,'ordered_ids':sorted(candidates,key=lambda d:-scores[d])}
    order=sorted(queries,key=lambda q:(-gate[q],hashlib.sha256(q.encode()).hexdigest()))
    routed=order[:20]
    random_routed=sorted(queries,key=lambda q:hashlib.sha256(('activerank-confirmation-random-20261115:'+q).encode()).hexdigest())[:20]
    # Freeze population and gate before opening even a corpus text, let alone gold labels.
    population={'dataset':'DylanJHJ/crux','revision':'7c2ab688c9f164410978e81cafad4124185e5b3a',
        'subset':'crux-mds-multi_news official small100','query_ids':sorted(queries),
        'gate_selected':routed,'random_selected':random_routed,'gate_features':gate,
        'candidate_source':'qwen3 top100; no pool union','default':'RRF k60, three top100 rankings, restricted to Qwen3 pool',
        'original_query_file_sha256':sha(s/'multi-queries.jsonl'),
        'old_query_id_overlap':0,'old_normalized_exact_query_overlap':0,
        'leakage_limit':'No exact query/id overlap; not a guarantee of disjoint source events, semantic topics or model pretraining data.',
        'sources':sources,'new_model_calls':0}
    write(o/'population-lock.json',population)
    needed={r['id'] for rs in runs['qwen3'].values() for r in rs};docs={}
    for entry in json.loads((s/'collections-tree').read_text()):
        path=s/'corpus'/Path(entry['path']).name
        assert sha(path)==entry['lfs']['oid']
        sources.append({'path':str(path),'sha256':sha(path),'revision':'7c5015616b0527e0707f776bac8c7310b4e5b989'})
        with path.open() as f:
            for line in f:
                item=json.loads(line)
                if item['id'] in needed:
                    assert item['id'] not in docs
                    docs[item['id']]=item['contents']
    missing=needed-set(docs)
    assert not missing, ('missing corpus documents',len(missing))
    sizes=[];doc_chars=[]
    for q in sorted(queries):
        candidates=[]
        for r in runs['qwen3'][q]:
            d=r['id'];text=docs[d]
            candidates.append({'id':d,'text':text,'source_ranks':{name:ranks.get(d) for name,ranks in rankmaps[q].items()},'rrf_score':rrf[q]['scores'][d]})
            doc_chars.append(len(text))
        value={'query_id':q,'request':queries[q],'candidates':candidates,
            'default_selected_ids':rrf[q]['ordered_ids'][:10],
            'disagreement_gate_selected':q in routed,'random_gate_selected':q in random_routed,
            'selection_count':10,'evaluation_labels_included':False}
        path=o/'inputs'/f'{q}.json';write(path,value);sizes.append(path.stat().st_size)
    schema={'status':'configuration_required_no_network_calls','base_url':None,'api_key_env':None,
        'reranker_model':None,'answer_model':None,'blind_evaluation_model':None,
        'total_cost_limit_usd':None,'per_arm_cost_limit_usd':None,
        'input_usd_per_million':None,'cached_input_usd_per_million':None,'output_usd_per_million':None,
        'price_source_and_date':None,'request_options':{},'allow_unknown_usage':False,
        'allow_automatic_retries':False,'max_concurrent_requests':1,
        'note':'No real keys belong in this file. Use named local environment variables; exact endpoints/prices and limits must be supplied before a paid run.'}
    write(o/'runtime.template.json',schema)
    protocol={'status':'population_and_inputs_frozen_runtime_and_quality_protocol_pending',
        'primary_question':'Do LLM judgments improve final answers at matched measured cost compared with existing ordinary fusion and simpler LLM ranking?',
        'conditions':['ordinary_rrf','pointwise_llm_disagreement_gate','lancer_style_disagreement_gate','lancer_style_random_gate'],
        'fresh_population':100,'top_documents_per_query':100,'answer_selection_k':10,
        'routing_count_each':20,'all_other_queries_use':'identical RRF context',
        'calibration':'Use only prior exposed DUC04 material to check API format and usage, not these 100 confirmation queries.',
        'readers':'same exact reader model/prompt/content allowance; identical requests can share one recorded response with explicit per-arm cost attribution',
        'selection_methods':'Freeze precise prompts after endpoint capabilities and budget are known, before requesting any confirmation outcome.',
        'cost_fairness':'Compare matched measured total cost; equal 20-query routing alone is NOT an equal-cost test. The final cost caps and schedule remain unresolved.',
        'quality':'No final answer outcome is scored in this preparation. Primary final-answer metric, blind judge, practical effect threshold and sample adequacy remain to be fixed.',
        'label_separation':'Only query, original candidate text, source ranks, RRF scores and default IDs enter inputs. Gold reports/subquestions/judgments are evaluation-only.',
        'new_model_calls':0}
    write(o/'protocol.json',protocol)
    summary={'status':'inputs_prepared_no_model_experiment_run','fresh_queries':100,'candidate_records':10000,'unique_candidate_documents':len(docs),
        'all_candidates_have_original_text':True,'disagreement_queries':20,'random_queries':20,'union_routed_queries':len(set(routed)|set(random_routed)),
        'input_files':100,'input_bytes_total':sum(sizes),'max_query_input_bytes':max(sizes),'max_document_characters':max(doc_chars),
        'new_model_calls':0,'new_quality_scores_computed':0,'runtime_credentials_detected':False,
        'pending':['model endpoint and model names','usage-reporting compatibility','total and matched per-arm spending limits','price verification','final-answer evaluator and prespecified quality threshold'],
        'source_files':sources,'script_sha256':sha(Path(__file__))}
    write(o/'summary.json',summary)
    manifest={str(path.relative_to(o)):sha(path) for path in sorted(o.rglob('*.json')) if path.name!='manifest.json'}
    write(o/'manifest.json',manifest)
    print(json.dumps({k:v for k,v in summary.items() if k!='source_files'},indent=2))


if __name__=='__main__':main()
