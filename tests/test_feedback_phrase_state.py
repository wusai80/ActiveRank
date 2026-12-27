import unittest
from activeprobe.feedback_phrase_state import name_phrases,project_feedback,title_cues


class PhraseStateTests(unittest.TestCase):
    def test_multiword_names_are_atomic(self):
        names=name_phrases('The North Harbor University sits by the Silver River.')
        self.assertIn('north harbor university',names)
        self.assertIn('silver river',names)
        self.assertNotIn('university',names)
        self.assertNotIn('river',names)
    def test_connectors_are_kept_in_names(self):
        self.assertIn('bank of alder',' '.join(name_phrases('The Bank of Alder was founded there.')))
    def test_named_phrase_cross_source_cue_needs_paid_grounding(self):
        req=dict(id='R1',question_span='the institution',kind='explicit_constraint',relation='Locate the institution',sources=['B'])
        fb=dict(requirements=[dict(req,relation='Find the river by North Harbor University.',status='open',evidence_ids=[])],
          evidence_summary=[dict(claim='The institution is North Harbor University.',evidence_ids=['A1'])])
        state=project_feedback('the institution',[req],fb,[dict(id='A1',content='North Harbor University is here.')],['A','B'])
        self.assertEqual(title_cues('North Harbor University (campus)','B',state),['north harbor university'])
        for unrelated in ['Harbor University','University','North Harbor','North Harbor Universityshire']:
            self.assertEqual(title_cues(unrelated,'B',state),[])
        self.assertEqual(title_cues('North Harbor University','A',state),[])
        state=project_feedback('the institution',[req],fb,[dict(id='A1',content='An unnamed institution is here.')],['A','B'])
        self.assertEqual(state['cues']['B'],{})

if __name__=='__main__':unittest.main()
