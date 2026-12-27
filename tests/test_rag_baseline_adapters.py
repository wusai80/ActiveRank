import tempfile
import unittest
from pathlib import Path
from PIL import Image

from activeprobe.rag_baseline_adapters import Upstream,adaptive_k,run_lancer,rating_packet


class TestAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up=Upstream('/tmp/activerank-rag-source-review-20261126')

    def test_single_list_and_cap_not_quota(self):
        rows=[dict(id=str(i),library='image' if i<10 else 'text',score=.9-i*.001 if i<10 else .1-i*.001,score_space='joint') for i in range(36)]
        result=adaptive_k(self.up,rows,score_space='joint',cap=12)
        self.assertEqual(result['natural_k'],15)
        self.assertEqual(result['selected_ids'],[str(i) for i in range(12)])
        self.assertEqual(adaptive_k(self.up,rows,score_space='joint',cap=30)['selected_ids'],[str(i) for i in range(15)])

    def test_reject_mixed_and_invalid_scores(self):
        for score,space in [(float('nan'),'joint'),(.5,'BM25'),(12.,'joint')]:
            with self.assertRaises(ValueError):adaptive_k(self.up,[dict(id='x',score=score,score_space=space)],score_space='joint')

    def test_boundary_empty_singleton_flat(self):
        self.assertEqual(adaptive_k(self.up,[],score_space='joint')['selected_ids'],[])
        rows=[dict(id=str(i),score=.5,score_space='joint') for i in range(36)]
        self.assertEqual(adaptive_k(self.up,rows[:1],score_space='joint')['natural_k'],1)
        self.assertEqual(adaptive_k(self.up,rows,score_space='joint')['natural_k'],6)

    def test_lancer_native_image_and_request_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'test.png';Image.new('RGB',(4,4),'red').save(path)
            records=[dict(id='T1',library='text',title='A',content='Text body'),dict(id='I1',library='image',title='B',image_path=str(path))]
            table=dict(title='Table',content='scope only');calls=[]
            outputs=iter(['5','0','0','4'])
            def invoke(job,prompt,payload,files):
                calls.append((job,prompt,payload,files))
                return {'text':'<START OF LIST>\nNeed A?\nNeed B?\n<END OF LIST>' if job=='QG' else next(outputs)}
            result=run_lancer(self.up,'Question?',table,records,invoke,cap=1,max_calls=5)
            self.assertEqual(result['ratings'],[[5,0],[0,4]])
            self.assertEqual(result['selected_ids'],['T1'])
            self.assertEqual(result['unique_candidate_inspections'],2)
            self.assertEqual(result['candidate_exposures'],4)
            self.assertEqual(result['native_image_exposures'],2)
            self.assertEqual(len(calls),5)
            self.assertEqual(calls[0][2]['images'],[])
            self.assertIn('Text body',calls[1][1])
            self.assertNotIn('Text body',str(calls[1][2])) # no duplicated body in transport payload
            self.assertEqual(calls[3][2]['images'][0]['file'],'I1.png')
            self.assertEqual(calls[3][3],{'I1.png':str(path)})

    def test_cap_failure_before_any_call(self):
        def no_call(*args):raise AssertionError('Should not call')
        with self.assertRaises(ValueError):run_lancer(self.up,'Q',{},[dict(id='x')],no_call,max_calls=2)

    def test_missing_image_does_not_become_title_only(self):
        with self.assertRaises(FileNotFoundError):rating_packet(self.up,'Q','S',dict(id='I',title='T',library='image',image_path='/nonexistent/activerank.png'),dict(title='T',content='C'))


if __name__=='__main__':unittest.main()
