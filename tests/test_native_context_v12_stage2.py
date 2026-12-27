import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts import native_context_v12_stage2 as run
from scripts.native_context_v12_grading import grade_check


class StageTwoTests(unittest.TestCase):
    def packet(self):return {'required_units':[{'unit_id':'u'}],'answers':[{'answer_id':'x','answer':{'answer':'a','citations':[]},'available_sources':[]}]}
    def grade(self):return {'reference_status':'scorable','reference_reason':'source verified','grades':[{'answer_id':'x','credits':{'u':1},'extra_material_errors':[],'reason':'supported'}]}

    def test_unresolved_is_case_wide(self):
        v=self.grade();v['reference_status']='unresolved'
        with self.assertRaises(ValueError):grade_check(v,self.packet())
        v['grades'][0]['credits']['u']=None;grade_check(v,self.packet())

    def test_no_fabricated_scoring_for_preexisting_unresolved(self):
        p=self.packet();p['required_units']=[];v=self.grade();v['grades'][0]['credits']={}
        with self.assertRaises(ValueError):grade_check(v,p)
        v['reference_status']='unresolved';grade_check(v,p)

    def test_missing_duplicate_and_boolean_credits_rejected(self):
        p=self.packet();v=self.grade();v['grades'][0]['credits']['u']=True
        with self.assertRaises(ValueError):grade_check(v,p)
        v=self.grade();v['grades']*=2
        with self.assertRaises(ValueError):grade_check(v,p)
        v=self.grade();v['grades']=[]
        with self.assertRaises(ValueError):grade_check(v,p)

    def test_identical_answer_evidence_must_have_identical_score(self):
        p=self.packet();p['answers'].append(dict(p['answers'][0],answer_id='y'))
        v=self.grade();v['grades'].append(dict(v['grades'][0],answer_id='y',credits={'u':.5}))
        with self.assertRaises(ValueError):grade_check(v,p)
        v['grades'][1]['credits']={'u':1};grade_check(v,p)

    def test_bad_access_detected_before_truncated_terminal(self):
        raw=json.dumps({'type':'tool_call','tool_call':{'shellToolCall':{'args':{}}}})+'\n{"broken'
        self.assertEqual(run.access_error(raw,[]),'non-image-read tool used')
        raw=json.dumps({'type':'tool_call','tool_call':{'readToolCall':{'args':{'path':'/secret'}}}})
        self.assertEqual(run.access_error(raw,[]),'unexpected file or partial read')

    def test_submitted_incomplete_request_never_resubmitted(self):
        with tempfile.TemporaryDirectory() as d,patch.object(run,'OUT',Path(d)),patch.object(run.subprocess,'Popen') as process:
            job={'name':'revise-test','kind':'revision'};folder=Path(d)/'calls'/job['name'];folder.mkdir(parents=True)
            (folder/'request.json').write_text(json.dumps({'job':job}));(folder/'events.jsonl').write_text('')
            first=run.invoke_locked(job,480);second=run.invoke_locked(job,480)
            self.assertEqual(first,second);self.assertEqual(first['error'],'incomplete_previously_submitted_request');process.assert_not_called()

    def test_cap_prevents_new_submission(self):
        with tempfile.TemporaryDirectory() as d,patch.object(run,'OUT',Path(d)),patch.object(run.subprocess,'Popen') as process:
            with self.assertRaisesRegex(ValueError,'request cap'):run.invoke_locked({'name':'revise-test','kind':'revision'},0)
            process.assert_not_called()


if __name__=='__main__':unittest.main()
