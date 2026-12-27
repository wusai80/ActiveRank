import unittest
from copy import deepcopy
from activeprobe.feedback_cue_state import project_feedback,title_cues


class FeedbackCueTests(unittest.TestCase):
    def setUp(self):
        self.requirements=[dict(id='R1',question_span='the city',kind='explicit_constraint',relation='Locate the city',
          sources=['A','B'],status='open',evidence_ids=[])]
        self.documents=[dict(id='A1',content='The observatory is located in Riverton. Nearby is Riverton Heights.')]
        self.feedback=dict(requirements=[dict(self.requirements[0],relation='Find the river beside Riverton.',sources=['B'])],
          evidence_summary=[dict(claim='The observatory is located in Riverton.',evidence_ids=['A1'])])
    def state(self):return project_feedback('the city',self.requirements,self.feedback,self.documents,['A','B'])
    def test_paid_anchor_promotes_new_source_but_respects_scope(self):
        state=self.state()
        self.assertEqual(title_cues('Riverton (city)','B',state),['riverton'])
        self.assertEqual(title_cues('Riverton','A',state),[])
        self.assertEqual(title_cues('Rivertonshire','B',state),[])
        self.assertIn('Riverton',state['notes']['B'][1])
    def test_unsupported_invention_is_not_a_cue(self):
        self.feedback['requirements'][0]['relation']='Find the river beside Elmsford.'
        self.feedback['evidence_summary'][0]['claim']='The observatory is in Elmsford.'
        self.assertEqual(self.state()['cues']['B'],{})
    def test_unpaid_citation_is_rejected(self):
        self.feedback['evidence_summary'][0]['evidence_ids']=['unseen']
        with self.assertRaises(ValueError):self.state()
    def test_no_new_requirement_or_scope_strengthening(self):
        self.feedback['requirements'].append(dict(self.requirements[0],id='R2',question_span='extra constraint',relation='Find another fact'))
        state=self.state()
        self.assertEqual(state['active_requirement_ids'],['R1'])
        self.assertEqual(state['ignored_feedback_requirement_ids'],['R2'])
        self.assertFalse(any('another fact' in n for n in state['notes']['B']))
    def test_renumbered_same_constraint_can_be_aligned(self):
        self.feedback['requirements'][0]['id']='N9'
        state=self.state();self.assertEqual(state['requirement_alignment'],{'R1':'N9'})
        self.assertEqual(state['cues']['B']['riverton'][0]['requirement_id'],'R1')
    def test_rewritten_constraint_retains_original_without_extra_demand(self):
        self.feedback['requirements'][0]['question_span']='another city'
        state=self.state();self.assertEqual(state['requirement_alignment'],{'R1':None})
        self.assertEqual(state['cues']['B'],{})
    def test_resolved_need_does_not_drive_further_retrieval(self):
        self.feedback['requirements'][0].update(status='supported',evidence_ids=['A1'])
        state=self.state();self.assertEqual(state['cues']['B'],{});self.assertEqual(state['notes']['B'],['the city'])
    def test_cue_matching_does_not_mutate_state_or_consume_body(self):
        state=self.state();before=deepcopy(state)
        title_cues('Riverton','B',state);self.assertEqual(state,before)

if __name__=='__main__':unittest.main()
