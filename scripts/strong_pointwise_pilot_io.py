"""Persistence only: scores, proposals and answers are authored by the assistant."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'outputs/strong-pointwise-pilot-20261115'


def read(p):
    return json.loads(p.read_text())


def write_new(p, x):
    assert not p.exists(), f'Already locked: {p}'
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')


def lock(p, names, filename):
    write_new(p/filename, {n: hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names})


def ratings(q, nonzero):
    p=ROOT/q; x=read(p/'inputs.json')
    # Omitted IDs are explicit native judgments of zero after full-pool reading.
    scores={d['id']:nonzero.get(int(d['id'][1:]),0) for d in x['candidates']}
    assert len(scores)==100 and all(type(v) is int and 0<=v<=5 for v in scores.values())
    assert all(1<=i<=100 for i in nonzero)
    ranks={d['id']:d['source_ranks']['qwen3'] for d in x['candidates']}
    selected=sorted(scores,key=lambda d:(-scores[d],ranks[d]))[:10]
    write_new(p/'ratings.json',scores)
    write_new(p/'baseline.json',selected)
    lock(p,['ratings.json','baseline.json'],'pointwise-lock.json')
    print(q,selected)


def proposal(q, remove, add, reason, spans, lost, predicted, mechanism):
    p=ROOT/q;x=read(p/'inputs.json');a=read(p/'baseline.json');docs={d['id']:d for d in x['candidates']}
    assert len(remove)==len(add)<=2 and set(remove)<=set(a) and not set(add)&set(a)
    assert len(set(remove))==len(remove) and len(set(add))==len(add)
    for d,span in spans:assert span in docs[d]['text'],(d,span)
    m=dict(zip(remove,add));b=[m.get(d,d) for d in a];assert len(set(b))==10
    write_new(p/'proposal.json',{'remove':remove,'add':add,'reason':reason,'supporting_spans':spans,'lost':lost,'predicted':predicted,'mechanism':mechanism})
    write_new(p/'contexts.json',{arm:{'request':x['request'],'selected_ids':ids,'documents':[{'id':d,'text':docs[d]['text']} for d in ids]} for arm,ids in [('A',a),('B',b)]})
    lock(p,['proposal.json','contexts.json'],'selection-lock.json')
    print(q,'no-op' if a==b else {'remove':remove,'add':add})


def answers(q,a,b=None,limit=240):
    p=ROOT/q;c=read(p/'contexts.json');same=c['A']==c['B']
    assert (b is None)==same
    output={'A':a,'B':a if same else b,'shared_identical_context':same,'limit':limit}
    import re
    for arm in ['A','B']:
        assert len(output[arm].split())<=limit,(q,arm,len(output[arm].split()))
        assert set(re.findall(r'\[(D\d{3})\]',output[arm]))<=set(c[arm]['selected_ids'])
    write_new(p/'answers.json',output);lock(p,['answers.json'],'answer-lock.json')
    print(q,{'A_words':len(a.split()),'B_words':len(output['B'].split()),'shared':same})
