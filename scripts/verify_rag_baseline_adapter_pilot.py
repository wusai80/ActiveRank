"""Verify prepared baseline inputs without labels or model calls."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k,rating_packet
from prepare_rag_baseline_adapter_pilot import OUT,SOURCE,SPACE
from mmqa_gpt_native_transport import sha,write


def main():
    load=lambda p:json.loads(p.read_text())
    lock=load(OUT/'artifact-lock.json');protocol=load(OUT/'protocol.json')
    checked=0
    for collection in (lock['artifacts'],lock['source_hashes'],protocol['input_hashes']):
        for p,h in collection.items():
            assert sha(p)==h,p
            checked+=1
    frozen=load(ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json')
    for p,h in frozen['hashes'].items():assert sha(ROOT/p)==h,p
    old={q['qid']:q for q in load(ROOT/'outputs/mmqa-cache-reuse131-20261126/plans.json')}
    up=Upstream(SOURCE);rows=[];counts=Counter()
    for path in sorted((OUT/'packets').glob('*.json')):
        p=load(path);records=p['records'];original=old[p['qid']]
        expected={(lib,r['id'],r['doc_id']) for lib in ('text','image') for r in original['timeline'][lib] if r['action']=='read'}
        assert {(r['library'],r['id'],r['doc_id']) for r in records}==expected
        assert len(records)==len(expected)
        result=load(OUT/'adaptive-k'/path.name)
        assert adaptive_k(up,records,score_space=SPACE)==result
        assert len(result['selected_ids'])==min(30,result['natural_k'])
        score_stats={}
        for lib in ('text','image'):
            scores=sorted(r['score'] for r in records if r['library']==lib)
            score_stats[lib]=dict(n=len(scores),min=min(scores),max=max(scores),mean=sum(scores)/len(scores))
        for r in records:
            prompt,data,files=rating_packet(up,p['question'],'Placeholder subquestion for packet verification only.',r,p['table'])
            assert len(data['documents'])==(2 if r['library']=='text' else 1)
            counts[r['library']]+=1
            if r['library']=='image':
                assert sha(r['image_path'])==r['image_sha256']
                assert files=={r['id']+'.png':r['image_path']}
                assert data['images'][0]['file']==r['id']+'.png'
            else:
                assert r['content'] in prompt and not files and not data['images']
        rows.append(dict(case_n=p['case_n'],candidate_identity_match=True,selector_replay_match=True,score_stats=score_stats))
    assert len(rows)==4
    summary=load(OUT/'summary.json')
    review=dict(status='offline_adapter_validation_complete_input_limitations_identified',
        real_llm_calls=0,coverage_measured=False,new100_inference_started=False,
        hash_checks=checked,frozen_method_hash_checks=len(frozen['hashes']),
        prepared_candidate_packets=dict(counts),cases=rows,
        truncated_texts=sum(c['truncated_texts'] for c in summary['cases']),
        full_four_case_lancer_call_count=sum(c['lancer_max_calls'] for c in summary['cases']),
        adaptive_k_decision='Kernel adapter validated; CLIP joint-score frontend is diagnostic only, not frozen as the primary multimodal benchmark. Three of four cases select no images; 106/130 texts truncated. Shared vector space alone does not establish cross-modal score calibration. No outcome/label-based threshold or source weighting fitted.',
        lancer_decision='Original non-oracle prompts/parser/sum aggregation connected. Native image and shared table additions, JSON wrapper, GPT decoding and serial transport are explicit adaptations. Real scoring still untested; all candidate inspections must be counted, not only final30.',
        protocol_status_note='protocol.json is the immutable initial preparing record; summary.json and this review record completion.',
        next_steps=['Resolve or transparently separate Adaptive-k input representation limitation before headline comparison; do not interpret this pilot as original-paper multimodal performance.',
                    'Run a bounded LANCER transport pilot before committing to full-pool scoring; first full case alone requires127 calls.',
                    'Preserve frozen ours and new100 sample; seal final selectors and cost contract before new-label evaluation.'],
        verification_script_sha256=sha(Path(__file__)))
    write(OUT/'integration-review.json',review)
    print(json.dumps({k:review[k] for k in ('status','hash_checks','frozen_method_hash_checks','prepared_candidate_packets','full_four_case_lancer_call_count','real_llm_calls')}))


if __name__=='__main__':main()
