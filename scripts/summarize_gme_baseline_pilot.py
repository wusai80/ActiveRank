"""Apply unchanged Adaptive-k and fixed top30 to frozen remote GME scores."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k
from mmqa_gpt_native_transport import sha,write


def main():
    out=ROOT/'outputs/mmqa-gme-baseline-input-pilot-20261127'
    load=lambda p:json.loads(p.read_text())
    protocol=load(out/'protocol.json');result=load(out/'encoder-results.json')
    assert result['protocol_sha256']==sha(out/'protocol.json')
    assert result['runner_sha256']==sha(out/'runner.py')
    assert result['revision']==protocol['revision'] and result['model']==protocol['model']
    upstream_files=load(out/'official-model-tree.json')
    weight_hash_checks=0
    for item in upstream_files:
        if item['path'].endswith('.safetensors'):
            assert result['model_asset_hashes'][item['path']]==item['lfs']['oid'],item['path']
            weight_hash_checks+=1
    assert weight_hash_checks==3
    for name,h in protocol['inputs'].items():assert sha(out/name)==h,name
    up=Upstream('/tmp/activerank-rag-source-review-20261126')
    space=f"GME-Qwen2-VL-2B@{protocol['revision']}:default-instruction:unit-cosine"
    rows=[]
    for case in result['cases']:
        packet=load(out/'packets'/f"P{case['case_n']:02}.json")
        assert packet['qid']==case['qid']
        expected={(r['id'],r['library'],r['doc_id']) for r in packet['records']}
        assert {(r['id'],r['library'],r['doc_id']) for r in case['scores']}==expected
        assert len(case['scores'])==len(expected)
        records=[dict(r,score_space=space) for r in case['scores']]
        selected=adaptive_k(up,records,score_space=space)
        lookup={r['id']:r for r in records};gap=selected['largest_gap_index']
        fixed=selected['ordered_ids'][:30]
        row=dict(case_n=case['case_n'],qid=case['qid'],candidates=len(records),
            natural_k=selected['natural_k'],selected=len(selected['selected_ids']),
            selected_sources=dict(Counter(lookup[i]['library'] for i in selected['selected_ids'])),
            fixed_top30_sources=dict(Counter(lookup[i]['library'] for i in fixed)),
            gap_boundary_sources=[lookup[selected['ordered_ids'][j]]['library'] for j in (gap,gap+1)])
        rows.append(row)
        write(out/'selections'/f"P{case['case_n']:02}.json",dict(adaptive_k=selected,fixed_top30_ids=fixed))
    assert len(rows)==4 and len({r['qid'] for r in rows})==4
    frozen=load(ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json')
    for name,h in frozen['hashes'].items():assert sha(ROOT/name)==h,name
    oldproto=load(ROOT/'outputs/mmqa-rag-baseline-adapter-pilot-20261127/protocol.json')
    newq=ROOT/'outputs/mmqa-expansion-validation-20261126/questions.json'
    assert sha(newq)==oldproto['input_hashes'][str(newq)]
    write(out/'summary.json',dict(status='four_case_label_free_encoder_probe_complete',cases=rows,
        model=protocol['model'],revision=protocol['revision'],text_truncations=result['text_truncations'],
        max_text_tokens=result['max_text_tokens'],unique_encodings=result['unique_encodings'],
        model_generation_calls=0,local_encoder_computation_counted=True,training=False,coverage_measured=False,
        official_weight_hash_checks=weight_hash_checks,
        new100_unchanged=True,frozen_method_unchanged=True,
        interpretation='Unified retriever is an input representation adaptation, not original paper reproduction. A balanced modality mix is neither a correctness criterion nor a parameter-selection objective. No labels, source weights, score calibration or per-question threshold tuning. Fixedtop30 uses the identical GME scores to separate encoder effects from adaptive cutoff effects. No superiority claim.',
        next='Freeze this declared embedding frontend and same-encoder fixedtop30 control before outcome evaluation; still report actual local encoding compute and all LANCER candidate inspections separately.',
        hashes=dict(encoder_results=sha(out/'encoder-results.json'),protocol=sha(out/'protocol.json'),summarizer=sha(Path(__file__)))))
    print(json.dumps(rows))


if __name__=='__main__':main()
