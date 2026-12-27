from copy import deepcopy
import unittest
from unittest.mock import patch
from activeprobe.crossmodal_v7 import prepare_choices, ordinary_choices, predictor_payload, validate_scores, choose, ACTIONS
from activeprobe.backend import APIBackend, PROMPTS
from scripts.crossmodal_v7 import Backend, revision_payload


def state():
    return {'q_id':1,'question':'change in cash from 2019 to 2020?',
            'observations':[{'quote_id':'text9','content':'Company heading'}],
            'initial_answer':{'answer':'No cash figures supplied.','citations':['text9']},
            'candidates':[{'quote_id':'text1','modality':'text','content':'Cash increased in 2020.'},
                          {'quote_id':'text2','modality':'text','content':'Board members attended meetings.'},
                          {'quote_id':'image1','modality':'image','content':'Cash: 2019 10; 2020 20.'},
                          {'quote_id':'image2','modality':'image','content':'Income table.'}]}


class CrossmodalTests(unittest.TestCase):
    def test_prefix_actions_freeze_internal_order_and_budget(self):
        s=state(); p=prepare_choices(s); t,i=p['within_modality_ranks']['text'],p['within_modality_ranks']['image']
        self.assertEqual(p['actions']['TT'],t);self.assertEqual(p['actions']['II'],i)
        self.assertEqual(p['actions']['TI'],[t[0],i[0]])
        self.assertEqual(p['actions']['ALT'],[t[1],i[0]])
        self.assertTrue(all(len(p['actions'][a])==2 for a in ACTIONS))

    def test_diagnostic_alternative_cannot_become_primary_choice(self):
        self.assertEqual(choose({'TT':.1,'TI':.4,'II':.2,'ALT':1,'T1':1,'I1':1}),'TI')

    def test_same_payload_for_two_model_predictors_without_labels(self):
        s=state();p=prepare_choices(s);a=predictor_payload(s,p);b=predictor_payload(s,p)
        self.assertEqual(a,b);a['candidates'][0]['content']='mutated';self.assertNotEqual(a,b)
        with self.assertRaises(ValueError):predictor_payload({**s,'required_units':['gold']},p)
        self.assertNotIn('group',b);self.assertNotIn('bm25_scores',b)

    def test_invalid_scores_rejected_not_repaired(self):
        scores={a:0 for a in (*ACTIONS,'T1','I1','ALT')}
        for v in [True,float('nan'),float('inf'),2,-2]:
            x=deepcopy(scores);x['TI']=v
            with self.assertRaises(ValueError):validate_scores({'scores':x},'utility')
        with self.assertRaises(ValueError):validate_scores({'scores':{'TI':.5}},'utility')
        scores['TI']=-.2
        with self.assertRaises(ValueError):validate_scores({'scores':scores},'relevance')

    def test_ordinary_methods_share_actions_and_state_input(self):
        s=state();p=prepare_choices(s);o=ordinary_choices(s,p)
        self.assertEqual(o['fixed_quota']['choice'],'TI')
        self.assertTrue(all(x['choice'] in ACTIONS for x in o.values()))
        self.assertEqual(prepare_choices(s),p)
        self.assertEqual(prepare_choices({**s,'initial_answer':{'answer':'changed','citations':[]}}),p)

    def test_control_is_same_state_and_only_added_evidence_changes(self):
        s=state();control=revision_payload(s,[]);pair=revision_payload(s,['text1','image1'])
        self.assertEqual(control['initial_answer'],pair['initial_answer'])
        self.assertEqual(control['observations'],pair['observations'])
        self.assertEqual(control['additional_evidence'],[])
        self.assertEqual([o['quote_id'] for o in pair['additional_evidence']],['text1','image1'])

    def test_duplicate_or_bad_modality_pool_rejected(self):
        s=state();s['candidates'][3]['quote_id']='image1'
        with self.assertRaises(ValueError):prepare_choices(s)
        s=state();s['candidates'][3]['modality']='text'
        with self.assertRaises(ValueError):prepare_choices(s)

    def test_prompt_restored_on_transport_exception(self):
        import tempfile
        from pathlib import Path
        from activeprobe.budget import Ledger
        original=deepcopy(PROMPTS)
        with tempfile.TemporaryDirectory() as d:
            b=object.__new__(Backend);b.out=Path(d);b.ledger=Ledger(.1)
            with patch.object(APIBackend,'call',side_effect=RuntimeError('synthetic')):
                with self.assertRaises(RuntimeError):b.invoke('utility',{}, {'q_id':1})
        self.assertEqual(PROMPTS,original)


if __name__=='__main__':unittest.main()
