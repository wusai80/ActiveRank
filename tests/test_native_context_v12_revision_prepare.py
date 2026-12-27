import unittest
from scripts.native_context_v12_revision_prepare import branches,order_key


class RevisionPreparationTests(unittest.TestCase):
    def fixture(self):
        case={'case_id':'c','candidates':[{'quote_id':x} for x in ['a','b','c']],
              'actions':{'s1':['a','b'],'s2':['b','a'],'s3':['b','c']},
              'ordinary':{'bm25':{'choice':'s1'},'rank':{'choice':'s2'},'semantic':{'choice':'s3'},'layout':{'choice':'s1'}}}
        state={'case_id':'c','target':'A','status':'ok','initial_answer':{'answer':'unknown','citations':[]}}
        selections=[{'case_id':'c','target':'A','mode':mode,'selector':selector,'status':'ok','choice':'s2'}
                    for mode in ['pixels','ocr'] for selector in ['A','B']]
        return [case],[state],selections

    def test_same_set_shared_across_methods_but_not_representations(self):
        specs,mapping=branches(*self.fixture())
        self.assertEqual(len(specs),7) # one shared blank, two full, two pairs per representation
        self.assertEqual(sum(b['role']=='blank_control' for b in specs),1)
        for row in mapping:
            m=row['method_to_branch'];self.assertEqual(m['bm25'],m['selector_A']);self.assertEqual(m['selector_A'],m['selector_B'])
        self.assertNotEqual(mapping[0]['method_to_branch']['bm25'],mapping[1]['method_to_branch']['bm25'])
        self.assertEqual([order_key(b['name']) for b in specs],sorted(order_key(b['name']) for b in specs))

    def test_failed_selection_does_not_get_fallback_or_drop_baselines(self):
        cases,states,rows=self.fixture();rows[0]={'case_id':'c','target':'A','mode':'pixels','selector':'A','status':'failed'}
        specs,mapping=branches(cases,states,rows)
        row=next(r for r in mapping if r['mode']=='pixels')
        self.assertIn('selector_A',row['missing_methods']);self.assertNotIn('selector_A',row['method_to_branch'])
        self.assertIn('bm25',row['method_to_branch'])

    def test_missing_initial_removes_no_other_state(self):
        cases,states,rows=self.fixture();states[0]['status']='failed'
        specs,mapping=branches(cases,states,rows)
        self.assertEqual(specs,[]);self.assertEqual(mapping[0]['status'],'initial_dependency_failed')
