"""Read-only post-hoc LLM-use audit. No model calls or policy changes."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys

from mmqa_gpt_native_transport import ROOT, sha, parse_events, command

FIF = ROOT/'outputs/fif-b30-independent100-20261206'
PILOT = ROOT/'outputs/fif-b30-pilot-20261206'
OLD = ROOT/'outputs/fif-author-pilot-20261206'
EASE = ROOT/'outputs/ease-independent100-run-20261205'
EVAL = ROOT/'outputs/ease-independent100-evaluation-20261206'
POOL = ROOT/'outputs/ease-independent100-pool-20261205'
OUT = FIF/'llm-audit'
load = lambda p: json.loads(p.read_text())


def kind(prompt):
    if 'You are a helpful assistant that decomposes' in prompt:
        return 'replan' if 'You are a retrieval-plan revision assistant.' in prompt else 'initial_plan'
    for needle, label in [('You are a planning controller', 'orchestrator'),
                          ('You are a reranker', 'reranker'),
                          ('You are a judge', 'evaluator'),
                          ('You are a component selector', 'component_selector')]:
        if needle in prompt: return label
    raise ValueError(prompt[:200])


def main():
    OUT.mkdir(exist_ok=True)
    for name, digest in load(FIF/'selection-lock.json')['files'].items():
        assert sha(ROOT/name) == digest
    erows = {r['qid']: r for r in load(EVAL/'results100.json')}
    frows = load(FIF/'results100.json')
    qs = {q['qid']: q for q in load(POOL/'inference-questions.json')}
    cats = {s: {r['id']: r for r in load(POOL/f'{s}-catalog.json')} for s in ('text','image')}
    rankings = load(POOL/'rankings.json')
    candidates = {q['qid']:q['candidates'] for q in load(ROOT/'outputs/ease-independent100-gme-20261205/payload/questions.json')}
    stages = defaultdict(Counter)
    types = Counter()
    table_fields = Counter()
    model_configs = Counter()
    rows = []
    all_text_images = Counter()
    for fr in frows:
        qid, index = fr['qid'], fr['index']
        base = PILOT if index <= 2 else FIF
        gold = {s+':'+did for s, ids in erows[qid]['support_ids'].items() for did in ids}
        terminal = load(base/'terminal'/f'P{index:03}.json')
        ledger = [load(p) for p in sorted((base/'ledger'/qid).glob('*.json'))]
        stages_by_seq = {}
        calls = sorted((base/'calls').glob(f'P{index:03}-*/validated.json'))
        if index <= 2: calls.append(OLD/'calls'/f'P{index:03}-plan'/'validated.json')
        for f in calls:
            receipt, request = load(f), load(f.parent/'request.json')
            stage = kind(request['core_prompt'])
            stages[stage]['calls'] += 1
            stages[stage].update(receipt['usage'])
            stages[stage]['image_exposures'] += receipt['opened_images']
            model_configs[(request['model'],request['effort'])] += 1
            table = json.loads(request['input_text'])['shared_table_context']
            for key in table: table_fields[key] += 1
            if '-b30-' in f.parent.name: stages_by_seq[int(f.parent.name.rsplit('-',1)[1])] = stage
        paid = set(); first_hit = {}; initial = None; repeats = 0
        for event in ledger:
            seq = int(event['stage'].rsplit('-',1)[1])
            paid.update(event['new']); repeats += len(event['repeated'])
            for key in event['new']:
                all_text_images[key.split(':')[0]] += 1
                first_hit[key] = dict(call=seq,stage=stages_by_seq[seq],paid=event['cumulative'])
            if event['new'] and initial is None: initial = set(paid)
        assert paid == set(terminal['acquired'])
        allowed={s+':'+d for s,ds in candidates[qid].items() for d in ds}
        assert paid <= allowed
        native=load(base/'native/details'/f'{index}.json')
        actions=[a for step in native['memory']['tool_usage'] for a in step['action_decisions']]
        searches=[dict(query=a['retrieval_task'],action=a['next_action'],
                       document_mode=a['document_search_mode'],component_mode=a['component_search_mode']) for a in actions]
        queryscores = [load(p) for p in (base/'retrieval'/qid).glob('*/scores-*.json')]
        if index <= 2: queryscores.append(load(OLD/f'scores-{index:03}.json'))
        first_query = native['memory']['tool_usage'][0]['retrieval_result']['subquery_task']
        first_scores = next(d for d in queryscores if d['query']==first_query)
        initial30 = {r['key'] for r in sorted(first_scores['scores'],key=lambda r:(-r['score'],r['key']))[:30]}
        evidence = []
        missing_ease = {s+':'+d for s,ds in erows[qid]['details']['E_ease']['missing'].items() for d in ds}
        for key in sorted(gold):
            s, did = key.split(':')
            ranklist = rankings[qid]['text' if s=='text' else 'image_clip']
            qranks=[]
            for d in queryscores:
                order=sorted(d['scores'],key=lambda r:(-r['score'],r['key']))
                pos=next((i for i,r in enumerate(order,1) if r['key']==key),None)
                qranks.append(dict(query=d['query'],rank=pos))
            evidence.append(dict(key=key,title=cats[s][did]['title'],ease_missed=key in missing_ease,
                original_source_rank=ranklist.index(did)+1 if did in ranklist else None,
                first_hit=first_hit.get(key),query_ranks=qranks))
        er=erows[qid]
        rows.append(dict(index=index,qid=qid,question=qs[qid]['question'],fif=fr['complete_coverage'],ease=er['outcomes']['E_ease'],
            fif_initial10=gold<=initial,first_subquery_top30_offline=gold<=initial30,
            calls=fr['calls_including_reused'],fif_paid=len(paid),ease_paid=er['details']['E_ease']['paid'],
            repeated_record_call_pairs=repeats,unique_encoded_queries=len({d['query'] for d in queryscores}),
            ease_failure=er['failure'],ease_stop=er['feedback_stop'],
            source_complete={s:set(er['support_ids'][s])<={k.split(':')[1] for k in paid if k.startswith(s+':')} for s in ('text','image')},
            actions=searches,evidence=evidence))
    easeusage=Counter();easeimages=0;eseen=defaultdict(set);ecalls=Counter()
    for f in sorted((EASE/'calls').glob('*/validated.json')):
        req=load(f.parent/'request.json');receipt=load(f);data=json.loads(req['input_text'])
        workspace=EASE/'inputs'/f.parent.name
        # Existing EASE workspaces are named by their transport job.
        if not workspace.exists(): workspace=Path(req['command'][req['command'].index('-C')+1])
        verified=parse_events(f.parent/'stdout.jsonl')
        assert sha(workspace/'input.json')==req['input_sha256']
        assert (workspace/'input.json').read_text()==req['input_text']
        assert [d['file'] for d in data['images']]==req['attachment_order']
        for name,digest in req['image_hashes'].items(): assert sha(workspace/name)==digest
        expected=command(workspace,[workspace/name for name in req['attachment_order']])
        actual=req['command']
        assert actual[:len(expected)-1]==expected[:-1] and actual[-1]=='-'
        extra=actual[len(expected)-1:-1]
        assert len(extra)%2==0
        for flag,setting in zip(extra[::2],extra[1::2]):
            assert flag=='-c' and (setting.startswith('model_providers.openai_https.') or setting=='model_provider="openai_https"')
        assert verified['trace_sha256']==receipt['trace_sha256']
        assert verified['usage']==receipt['usage'] and verified['tools_used']==0
        easeusage.update(receipt['usage']);easeimages+=receipt['opened_images']
        model_configs[(req['model'],req['effort'])]+=1
        ecalls['feedback' if f.parent.name.startswith('A') else 'initial']+=1
        for d in data['documents']+data['images']:
            if d.get('library') in ('text','image'): eseen[data['question']].add(d['id'])
    wins=[r for r in rows if r['fif'] and not r['ease']]
    losses=[r for r in rows if r['ease'] and not r['fif']]
    for row in rows:
        row['ease_distinct_records_supplied_to_llm']=len(eseen[row['question']])
    n=len(wins)+len(losses)
    p=min(1,2*sum(math.comb(n,k) for k in range(min(len(wins),len(losses))+1))/2**n)
    fusage=load(FIF/'summary100.json')['usage_including_reused_pilot']
    ft=fusage['input_tokens']+fusage['output_tokens'];et=easeusage['input_tokens']+easeusage['output_tokens']
    summary=dict(questions=100,additional_llm_calls=0,
        configs={str(k):v for k,v in model_configs.items()},stages={k:dict(v) for k,v in stages.items()},
        fif_calls=sum(s['calls'] for s in stages.values()),ease_calls=sum(ecalls.values()),ease_stage_calls=dict(ecalls),
        fif_total_tokens=ft,ease_total_tokens=et,token_ratio=ft/et,
        fif_uncached_input_plus_output=ft-fusage['cached_input_tokens'],
        ease_uncached_input_plus_output=et-easeusage['cached_input_tokens'],
        fif_image_exposures=sum(s['image_exposures'] for s in stages.values()),ease_image_exposures=easeimages,
        fif_distinct_records=sum(r['fif_paid'] for r in rows),ease_selected_records=sum(r['ease_paid'] for r in rows),
        ease_distinct_records_supplied_to_llm=sum(r['ease_distinct_records_supplied_to_llm'] for r in rows),
        fif_records_per_1k_tokens=1000*sum(r['fif_paid'] for r in rows)/ft,
        ease_records_per_1k_tokens=1000*sum(r['ease_paid'] for r in rows)/et,
        fif_initial10_coverage=sum(r['fif_initial10'] for r in rows),
        first_subquery_top30_offline_coverage=sum(r['first_subquery_top30_offline'] for r in rows),
        full_fif_coverage=sum(r['fif'] for r in rows),
        full_only_vs_first_subquery_top30=sum(r['fif'] and not r['first_subquery_top30_offline'] for r in rows),
        first_subquery_top30_only_vs_full=sum(r['first_subquery_top30_offline'] and not r['fif'] for r in rows),
        fif_only=len(wins),ease_only=len(losses),mcnemar_exact_two_sided=p,
        fif_only_covered_at_initial10=sum(r['fif_initial10'] for r in wins),
        fif_only_covered_by_first_subquery_top30=sum(r['first_subquery_top30_offline'] for r in wins),
        fif_only_ease_stopped=sum(bool(r['ease_stop']) for r in wins),
        fif_only_ease_failure=sum(bool(r['ease_failure']) for r in wins),
        fif_source_complete={s:sum(r['source_complete'][s] for r in rows) for s in ('text','image')},
        encoded_queries_total=sum(r['unique_encoded_queries'] for r in rows),
        action_counts=dict(Counter(a['action'] for r in rows for a in r['actions'])),
        fif_shared_table_top_fields=dict(table_fields),
        source_ranking=load(POOL/'ranking-protocol.json'),
        caution='Post-hoc descriptive replay; initial-query Top30 reuses scores only, not new LLM decisions. McNemar assumes independent questions; shared resources weaken that assumption.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    (OUT/'questions.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('source_ranking','fif_shared_table_top_fields')},indent=2))


if __name__=='__main__':main()
