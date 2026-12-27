"""Audit recorded controller usage only; no model calls or pricing assumptions."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import re
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/mmqa-validation100-run-20261127'
OUT=ROOT/'outputs/mmqa-token-analysis-20261129'
FIELDS=('input_tokens','cached_input_tokens','cache_write_input_tokens','output_tokens','reasoning_output_tokens')
STAGES={'N':'Requirement planning','P':'Source parameterization','F':'Evidence feedback'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    reference=json.loads((RUN/'summary.json').read_text())
    groups=defaultdict(list);questions=defaultdict(Counter);hashes={};per_call=[]
    for path in sorted((RUN/'calls').glob('*/validated.json')):
        job=path.parent.name;m=re.fullmatch(r'(?:W(\d+)([NP])|A(\d+)(F))',job)
        assert m,job
        index=int(m[1] or m[3]);stage=m[2] or m[4]
        assert 1<=index<=100
        raw=json.loads(path.read_text());usage=raw['usage']
        assert set(usage)==set(FIELDS)
        assert all(type(usage[k]) is int and usage[k]>=0 for k in FIELDS)
        assert usage['cached_input_tokens']<=usage['input_tokens']
        assert usage['reasoning_output_tokens']<=usage['output_tokens']
        row=dict(index=index,job=job,stage=stage,usage=usage,image_exposures=raw['opened_images'])
        groups[stage].append(row);per_call.append(row);questions[index].update(usage)
        questions[index]['calls']+=1
        hashes[str(path.relative_to(ROOT))]=digest(path)
    assert len(per_call)==297 and {s:len(rows) for s,rows in groups.items()}=={'N':100,'P':100,'F':97}
    total=Counter()
    stats=[]
    for code,label in STAGES.items():
        rs=groups[code];u=Counter()
        for row in rs:u.update(row['usage'])
        total.update(u)
        combined=u['input_tokens']+u['output_tokens']
        stats.append(dict(stage=code,label=label,calls=len(rs),totals=dict(u),combined_tokens=combined,
            mean_input_per_question=u['input_tokens']/100,mean_output_per_question=u['output_tokens']/100,
            mean_combined_per_question=combined/100,mean_combined_per_valid_call=combined/len(rs),
            image_exposures=sum(r['image_exposures'] for r in rs)))
    assert dict(total)==reference['usage']
    assert stats[2]['totals']==reference['feedback_usage']
    assert {k:stats[0]['totals'][k]+stats[1]['totals'][k] for k in FIELDS}==reference['initial_usage']
    assert sum(s['image_exposures'] for s in stats)==reference['native_image_repeat_exposures']
    assert set(questions)==set(range(1,101))
    combined=total['input_tokens']+total['output_tokens']
    for row in stats:row['share_combined_percent']=100*row['combined_tokens']/combined
    qrows=[dict(index=i,**u,combined_tokens=u['input_tokens']+u['output_tokens']) for i,u in sorted(questions.items())]
    distributions={}
    for name in ['input_tokens','output_tokens','combined_tokens']:
        values=[r[name] for r in qrows]
        distributions[name]=dict(mean=float(np.mean(values)),median=float(np.median(values)),p90=float(np.percentile(values,90)),minimum=min(values),maximum=max(values))
    initial=stats[0]['combined_tokens']+stats[1]['combined_tokens'];feedback=stats[2]['combined_tokens']
    result=dict(questions=100,valid_calls=297,attempts=reference['attempts'],incremental_llm_calls=0,
        totals=dict(total),combined_tokens=combined,stages=stats,per_question=distributions,
        input_share_percent=100*total['input_tokens']/combined,
        cached_share_of_input_percent=100*total['cached_input_tokens']/total['input_tokens'],
        reasoning_share_of_output_percent=100*total['reasoning_output_tokens']/total['output_tokens'],
        uncached_input_tokens=total['input_tokens']-total['cached_input_tokens'],
        feedback_increment_over_initial_percent=100*feedback/initial,
        mean_initial_tokens_per_question=initial/100,mean_feedback_tokens_per_question=feedback/100,
        coverage_context=dict(initial_fixed_percent=36,ease_percent=43,metric='complete annotated-evidence coverage, not answer accuracy'),
        accounting=['Cached input is a subset of input; reasoning output is a subset of output. Do not add either again.',
                    'All means per question divide by 100, including 3 questions that omit feedback.',
                    'Two failed attempts have unknown server-side usage and are excluded from reported token totals.',
                    'The trace ledger does not separate text from image input tokens or prompt from evidence tokens.',
                    'Native image attachments count repeated exposures, not distinct images or image tokens.',
                    'B10/B20 replay incurs zero additional calls but retains the historical B30 controller cost.',
                    'No final reader is run. Smaller selected contexts do not establish lower end-to-end tokens.',
                    'Input plus output is a token-volume summary, not a monetary cost with uniform token prices.'],
        deferred='B40/B50 on the current validation100 batch deferred at user request; no new calls.',
        provenance=dict(source_summary_sha256=digest(RUN/'summary.json'),script_sha256=digest(Path(__file__)),receipt_hashes=hashes))
    write(OUT/'summary.json',result);write(OUT/'per-question.json',qrows);write(OUT/'per-call.json',per_call)
    write(OUT/'audit.json',dict(valid_receipts=297,all_stage_and_total_sums_match_frozen_summary=True,
        subset_accounting_valid=True,all100_retained=True,native_image_exposures=767,incremental_llm_calls=0))
    public={k:v for k,v in result.items() if k!='provenance'}
    public['source_summary_sha256']=digest(OUT/'summary.json')
    public['source']='outputs/mmqa-token-analysis-20261129/summary.json'
    write(ROOT/'paper/sigir/generated/token-usage-summary.json',public)
    sys.path.insert(0,str(ROOT/'paper/sigir'))
    from render_token_usage import render,render_table
    render(public,OUT)
    render_table(public,ROOT/'paper/sigir/generated/token-usage-table.tex')
    print(json.dumps({k:result[k] for k in ['totals','combined_tokens','per_question','input_share_percent','cached_share_of_input_percent','feedback_increment_over_initial_percent','mean_initial_tokens_per_question','mean_feedback_tokens_per_question']},indent=2))


if __name__=='__main__':main()
