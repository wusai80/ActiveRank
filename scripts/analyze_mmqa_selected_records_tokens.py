"""Compare B30 final selections with attributable cached controller usage.

Fixed controls inherit the same two initial calls used for LLM-conditioned
screening. Raw GME has no generation calls; encoder cost is not tokenized here.
"""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/mmqa-validation100-run-20261127'
OUT=ROOT/'outputs/mmqa-selected-records-tokens-20261129'
METHODS={'equal_fixed_prefix':'Equal quotas','llm_initial_fixed_prefix':'Initial-LLM fixed',
         'joint_dynamic':'EASE','gme_raw_fixed_top30':'GME Top-30 (raw)'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    usage=defaultdict(lambda:defaultdict(Counter));calls=defaultdict(Counter);hashes={}
    for p in sorted((RUN/'calls').glob('*/validated.json')):
        job=p.parent.name;index=int(re.search(r'\d+',job).group());d=json.loads(p.read_text())
        stage='feedback' if job.startswith('A') else 'initial'
        usage[index][stage].update(d['usage']);calls[index][stage]+=1
        hashes[str(p.relative_to(ROOT))]=sha(p)
    reference=json.loads((RUN/'summary.json').read_text())
    old=json.loads((RUN/'results100.json').read_text())
    assert len(old)==100 and set(usage)=={r['index'] for r in old}
    assert all(c['initial']==2 and c['feedback'] in [0,1] for c in calls.values())
    totals=Counter()
    for stages in usage.values():
        for value in stages.values():totals.update(value)
    assert dict(totals)==reference['usage']
    per_question=[]
    for r in old:
        for method,label in METHODS.items():
            u=Counter();n=0
            if method!='gme_raw_fixed_top30':u.update(usage[r['index']]['initial']);n+=calls[r['index']]['initial']
            if method=='joint_dynamic':u.update(usage[r['index']]['feedback']);n+=calls[r['index']]['feedback']
            per_question.append(dict(index=r['index'],method=method,
                selected_records=r['details'][method]['selected_count'],covered=r['outcomes'][method],
                controller_calls=n,input_tokens=u['input_tokens'],output_tokens=u['output_tokens'],
                cached_input_tokens=u['cached_input_tokens'],reasoning_output_tokens=u['reasoning_output_tokens'],
                controller_tokens=u['input_tokens']+u['output_tokens']))
    rows=[]
    for method,label in METHODS.items():
        rs=[r for r in per_question if r['method']==method]
        row=dict(method=method,label=label,questions=100,
            mean_selected_records=sum(r['selected_records'] for r in rs)/100,
            coverage_percent=sum(r['covered'] for r in rs),
            mean_controller_tokens=sum(r['controller_tokens'] for r in rs)/100,
            mean_input_tokens=sum(r['input_tokens'] for r in rs)/100,
            mean_output_tokens=sum(r['output_tokens'] for r in rs)/100,
            attributable_controller_calls=sum(r['controller_calls'] for r in rs))
        assert row['mean_selected_records']==reference['stats'][method]['mean_selected']
        assert row['coverage_percent']==reference['coverage'][method]
        rows.append(row)
    report=dict(questions=100,budget=30,x_axis='Mean final-context records selected per question, not records read by the LLM',
        y_axis='Mean attributable controller input plus output tokens per question; cache/reasoning are included subsets',
        rows=rows,new_llm_calls=0,
        accounting=['Equal quotas and initial-LLM fixed prefixes share the original two-call planning/filtering stage; both inherit its observed usage. They are matched-filter controls, not zero-generation baselines.',
                    'EASE additionally includes 97 actual feedback calls. The three questions without feedback remain in the mean.',
                    'Raw GME uses no generation calls but encodes 72 candidates per question; zero plotted tokens is not zero total compute.',
                    'Final reader tokens are not measured. Token counts do not estimate monetary cost.',
                    'Methods reuse original calls; attributable per-method totals must not be summed into an experiment-wide billing total.'],
        source_hashes={str(RUN/n):sha(RUN/n) for n in ['summary.json','results100.json']})
    report['source_hashes']={str(Path(k).relative_to(ROOT)):v for k,v in report['source_hashes'].items()}
    write(OUT/'summary.json',report);write(OUT/'per-question.json',per_question)
    write(OUT/'audit.json',dict(receipts=297,source_receipt_hashes=hashes,script_sha256=sha(Path(__file__)),
        all_counts_match_original=True,usage_reconciles_original=True,new_llm_calls=0))
    public=dict(report,source='outputs/mmqa-selected-records-tokens-20261129/summary.json',source_sha256=sha(OUT/'summary.json'))
    write(ROOT/'paper/sigir/generated/records-tokens-summary.json',public)
    sys.path.insert(0,str(ROOT/'paper/sigir'))
    from render_records_tokens import render
    render(public,OUT)
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
