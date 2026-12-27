import unittest
from scripts.native_context_v12_run import check_answer,check_selection,public_source,make_job,SELECT
from scripts.native_context_v12_rubric import build


class NativeRunTests(unittest.TestCase):
    def test_selection_budget_and_scope(self):
        check_selection({'selected_ids':['a','b'],'reason':'complementary'},['a','b','c'])
        for ids in [['a'],['a','a'],['a','secret'],['a','b','c']]:
            with self.assertRaises(ValueError):check_selection({'selected_ids':ids,'reason':'r'},['a','b','c'])

    def test_no_unavailable_answer_citations(self):
        with self.assertRaises(ValueError):check_answer({'answer':'x','citations':['image1']},['text1'])

    def test_payload_strips_source_paths_and_private_fields(self):
        source={'quote_id':'image1','modality':'image','content':'OCR','page_id':1,'layout_id':2,
                'img_path':'hidden/original.jpg','gold':'secret','image_sha256':'secret','ocr_status':'ok'}
        visible=public_source(source)
        self.assertEqual(set(visible),{'quote_id','modality','content','page_id','layout_id'})
        self.assertNotIn('image_file',visible)
        self.assertEqual(public_source(source,'/tmp/allowed.jpg')['image_file'],'/tmp/allowed.jpg')

    def test_same_target_two_selectors_get_identical_prompt(self):
        payload={'target_answer_model':'target','initial_answer':{'answer':'unknown','citations':[]}}
        a=make_job('a','model_a',SELECT,payload,[],'/tmp/view','selection',['1','2'])
        b=make_job('b','model_b',SELECT,payload,[],'/tmp/view','selection',['1','2'])
        self.assertEqual(a['prompt'],b['prompt'])
        self.assertEqual(a['workspace'],b['workspace'])

    def test_rubric_keeps_all_cases_and_fixed_unresolved(self):
        rubric=build()
        self.assertEqual(len(rubric['cases']),24)
        self.assertEqual(len(rubric['primary_case_ids']),18)
        self.assertEqual(rubric['unresolved_case_ids'],['c01','c05','c11','c13','c17','c21'])
        self.assertTrue(all(c['units'] for c in rubric['cases'] if c['primary_eligible']))


if __name__=='__main__':unittest.main()
