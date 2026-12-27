"""Check sealed inference observations and selection accounting without gold."""
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent),
              '/private/tmp/activerank-wide-eval-deps-20261124']
from run_musique_quota30_20261204 import ROOT, AUDIT, OUT, SOURCES, EQUAL, native, command, verify, load, save, sha, resources


def main():
    p=verify();native.OUT=OUT;native.command=command
    assert sha(ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl')==load(AUDIT/'protocol.json')['data_sha256']
    lock=load(OUT/'selection-lock.json');assert lock['protocol_sha256']==sha(OUT/'protocol.json')
    for f,h in {**lock['files'],**lock['judgments']}.items():assert sha(f)==h
    corpus,_,ranks=resources();sample=load(OUT/'sample.json');assert len(sample)==30
    observed_calls=list((OUT/'calls').glob('*/started.json'));assert len(observed_calls)<=30
    calls=0;method_checks=0;valid=0;source_checks=0
    for q in sample:
        job=f"M{q['index']:02}";workspace=OUT/'inputs'/job
        data=load(workspace/'input.json');request=load(OUT/'calls'/job/'request.json')
        assert request['core_prompt']==p['prompt'] and request['model']==p['model'] and request['effort']==p['effort']
        receipt=native.validate_trace(OUT/'calls'/job/'stdout.jsonl',workspace,False)
        assert receipt['tools_used']==0 and receipt['opened_images']==0;calls+=1
        assert receipt['trace_sha256']==load(OUT/'calls'/job/'validated.json')['trace_sha256']
        assert len(data['documents'])==6 and data['budget']==30 and data['initial_paid_counts']=={s:2 for s in SOURCES}
        assert data['question']==q['question']
        for i,s in enumerate(SOURCES):
            order=ranks[s][q['corpus_query_index']].tolist()
            for rank,d in enumerate([d for d in data['documents'] if d['source']==s],1):
                assert d['title']==corpus[order[rank-1]]['title'] and d['text']==corpus[order[rank-1]]['text']
                assert d['rank']==rank and d['id']==f'{s}R{rank:03}'
            preview=data['metadata_preview'][s];assert len(preview)==36
            for rank,d in enumerate(preview,1):
                assert set(d)=={'id','rank','title'} and d['title']==corpus[order[rank-1]]['title']
                assert d['rank']==rank
        result=load(OUT/'selections'/f'{job}.json');judgment=load(OUT/'judgments'/f'{job}.json')
        assert result['initial_valid']==judgment['valid'];valid+=int(judgment['valid'])
        for name,m in result['methods'].items():
            assert sum(m['quotas'].values())==30 and m['paid']<=30
            assert m['paid']==sum(len(ds) for ds in m['docs'].values());method_checks+=1
            if name!='llm_jump_needs':assert m['quotas']==EQUAL
            for s,ds in m['docs'].items():
                order=ranks[s][q['corpus_query_index']].tolist()
                assert ds[:2]==order[:2] and set(ds)<=set(order)
                assert len(ds)==len(set(ds)) and len(ds)<=m['quotas'][s];source_checks+=1
        if judgment['valid']:
            assert result['methods']['llm_jump_needs']['quotas']==judgment['response']['quotas']
        else:
            assert result['methods']['llm_jump_needs']==result['methods']['equal_jump_query']==result['methods']['equal_jump_needs']
    obj=dict(passed=True,questions=30,no_tool_model_traces=calls,valid_contracts=valid,
             paired_method_budget_checks=method_checks,source_selection_checks=source_checks,
             initial_observation_records_per_question=6,metadata_titles_per_source=36,
             new_llm_calls=0,gold_loaded=False,protocol_sha256=sha(OUT/'protocol.json'))
    save(OUT/'final-verification.json',obj);print(json.dumps(obj,indent=2))


if __name__=='__main__':main()
