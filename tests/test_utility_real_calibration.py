from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
from activeprobe.backend import APIBackend, PROMPTS
from activeprobe.budget import Ledger
from scripts.utility_p0_real_calibration import revision_payload, FixedPromptBackend, ROOT


def state():
    return {'q_id':1,'question':'What changed?','answerer':'test','observations':[{'quote_id':'text1','content':'old evidence'}],'candidates':[{'quote_id':'image1','content':'new evidence'},{'quote_id':'text2','content':'other'}],'initial_answer':{'answer':'unknown','citations':['text1']}}


class RealCalibrationTests(unittest.TestCase):
    def test_control_keeps_A0_but_no_extra_evidence(self):
        s=state();p=revision_payload(s,[])
        self.assertEqual(p['initial_answer'],s['initial_answer'])
        self.assertEqual(p['additional_evidence'],[])
        self.assertNotIn('candidates',p)

    def test_branches_do_not_accumulate_or_mutate_state(self):
        s=state();before=deepcopy(s)
        a=revision_payload(s,['image1']);b=revision_payload(s,['text2'])
        a['additional_evidence'][0]['content']='changed'
        self.assertEqual(s,before)
        self.assertEqual([x['quote_id'] for x in b['additional_evidence']],['text2'])

    def test_duplicate_initial_and_unknown_additions_rejected(self):
        for ids in [['image1','image1'],['text1'],['missing']]:
            with self.assertRaises(ValueError):revision_payload(state(),ids)

    def test_prompt_restored_and_request_logged_on_failure(self):
        config=json.loads((ROOT/'configs/deepseek-flash.json').read_text());old=dict(PROMPTS)
        with TemporaryDirectory() as d:
            backend=FixedPromptBackend(config,'dummy',Ledger(.2),Path(d))
            with patch.object(APIBackend,'call',side_effect=RuntimeError('synthetic')):
                with self.assertRaises(RuntimeError):backend.invoke('revise',revision_payload(state(),[]),{'job_id':'test'})
            self.assertEqual(PROMPTS,old)
            r=json.loads((Path(d)/'requests.jsonl').read_text());self.assertIsNone(r['physical_request_id'])
            self.assertIn('Revise the initial answer',r['system'])
            self.assertNotIn('dummy',(Path(d)/'requests.jsonl').read_text())
