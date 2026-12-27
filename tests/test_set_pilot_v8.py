from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from activeprobe.backend import APIBackend, PROMPTS
from activeprobe.budget import Ledger
from activeprobe.set_pilot_v8 import bm25, ordinary, individual_choice, Encoder, MODEL_PATH
from activeprobe.evidence_sets_v8 import action_space
from scripts.evidence_sets_v8_run import branches, make_jobs, Backend, revision_payload, validate_reference

def state():
    return {'q_id':1,'question':'cash change', 'observations':[{'quote_id':'prior','content':'Cash report'}],
            'initial_answer':{'answer':'Missing figures','citations':['prior']},
            'candidates':[{'quote_id':m+str(i),'modality':m,'content':('cash ' if i==2 else 'income ') + str(i)} for m in ('text','image') for i in range(1,4)]}
def ranks():return {m:[m+str(i) for i in range(1,4)] for m in ('text','image')}

class SetPilotTests(unittest.TestCase):
    def test_complete_jobs_and_fixed_order(self):
        s=state();b=branches(s,ranks());self.assertEqual(len(b),22)
        jobs=make_jobs([s],{'1':ranks()});self.assertEqual(len(jobs),44)
        self.assertEqual(jobs,make_jobs([s],{'1':ranks()}))
        self.assertEqual(len({j['job_id'] for j in jobs}),44)
        for ids in b.values():self.assertTrue(0<=len(ids)<=2)
        self.assertIn(['image3','text3'],list(b.values()))
    def test_individual_sum_can_choose_two_lower_ranked_candidates(self):
        s=state();a=action_space(s['candidates'],ranks());scores={c['quote_id']:int(c['quote_id'].endswith('3')) for c in s['candidates']}
        result=individual_choice({'scores':scores},s['candidates'],a)
        self.assertEqual(a[result['choice']],['image3','text3'])
        for bad in (True,float('nan'),2):
            malformed=dict(scores,image1=bad)
            with self.assertRaises(ValueError):individual_choice({'scores':malformed},s['candidates'],a)
        with self.assertRaises(ValueError):individual_choice({'scores':{'image1':1}},s['candidates'],a)
    def test_ordinary_baselines_can_disagree_and_use_same_full_action_space(self):
        s=state();emb={'question':[1.,0.],**{c['quote_id']:([1.,0.] if c['quote_id'].endswith('3') else [0.,1.]) for c in s['candidates']}}
        result=ordinary(s,ranks(),emb,[1.,0.]);a=action_space(s['candidates'],ranks())
        self.assertEqual(a[result['semantic_sum']['choice']],['image3','text3'])
        self.assertEqual(a[result['rank_sum']['choice']],['image1','text1'])
        self.assertTrue(all(set(v['scores'])==set(a) for v in result.values()))
        self.assertAlmostEqual(result['semantic_diversity']['scores'][result['semantic_sum']['choice']],.5)
    def test_bm25_does_not_depend_on_candidate_order(self):
        s=state();self.assertEqual(bm25(s['question'],s['candidates']),bm25(s['question'],list(reversed(s['candidates']))))
    def test_revision_cannot_reuse_prior_or_duplicate_evidence(self):
        for ids in (['prior'],['text1','text1']):
            with self.assertRaises(ValueError):revision_payload(state(),ids)
        self.assertEqual(revision_payload(state(),[])['additional_evidence'],[])
    def test_every_model_prompt_restored_after_exception(self):
        before=deepcopy(PROMPTS)
        for method in ('initial','utility','relevance','individual_utility','revision'):
            with tempfile.TemporaryDirectory() as d:
                b=object.__new__(Backend);b.out=Path(d);b.ledger=Ledger(.20)
                with patch.object(APIBackend,'call',side_effect=RuntimeError('synthetic')):
                    with self.assertRaises(RuntimeError):b.invoke(method,{}, {'q_id':1})
        self.assertEqual(PROMPTS,before)
    def test_source_gate_requires_actual_image_coverage(self):
        refs=[{'reference_id':'r1','sources':[{'modality':'image','path':'images/a.jpg'}]}]
        r={'completed':True,'reviewer_model_label':'M','references':[{'reference_id':'r1','status':'scorable','units_acceptable':True,'images_inspected':[]}],'rubric_issues':[]}
        with self.assertRaises(ValueError):validate_reference(r,refs)
        r['references'][0]['images_inspected']=['images/a.jpg'];self.assertEqual(validate_reference(r,refs),'M')
        r['references'][0]['status']='reference_uncertain';self.assertEqual(validate_reference(r,refs),'M')
    @unittest.skipUnless((MODEL_PATH/'model.safetensors').exists(),'local encoder not installed')
    def test_real_encoder_preserves_long_tail_and_normalizes(self):
        e=Encoder();short=e.encode('cash flow report');long=e.encode('cash flow report '*300)
        self.assertEqual(short['chunks'],1);self.assertGreater(long['chunks'],1)
        self.assertEqual(long['tokens'],len(e.model.tokenizer.encode('cash flow report '*300,add_special_tokens=False)))
        self.assertEqual(long['chunks'],math.ceil(long['tokens']/long['chunk_limit']))
        self.assertEqual(len(short['vector']),384)
        self.assertAlmostEqual(sum(x*x for x in long['vector']),1,places=8)
        self.assertTrue(all(math.isfinite(x) for x in long['vector']))
        baseline=e.model.encode('cash flow report',normalize_embeddings=True)
        self.assertGreater(sum(x*y for x,y in zip(short['vector'],baseline)),.99999)

if __name__=='__main__':unittest.main()
