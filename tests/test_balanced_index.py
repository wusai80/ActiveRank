import copy
import json
from pathlib import Path
import unittest
from activeprobe.data import parse_record
from activeprobe.index import CheapIndex


class BalancedIndexTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(Path('tests/fixtures/synthetic.jsonl').read_text().splitlines()[0])
        self.raw['img_quotes'] = [dict(quote_id=f'image{i}', type='table', img_path=f'images/{i}.jpg',
                                      page_id=page, layout_id=page*10, img_description='PRIVATE_DESCRIPTION')
                                   for i,page in enumerate([99,0,1,88],1)]

    def test_images_reserved_without_expanding_visibility(self):
        example,_=parse_record(self.raw)
        handles=CheapIndex(example,mode='balanced').find(['Revenue growth'],top_r=6)
        self.assertEqual(len(handles),6)
        pictures=[h for h in handles if h['modality']=='image']
        self.assertEqual({h['quote_id'] for h in pictures},{'image2','image3'})
        self.assertTrue(all(h['clue']=='' for h in pictures))
        self.assertNotIn('PRIVATE_DESCRIPTION',json.dumps(handles))

    def test_gold_and_unseen_body_do_not_affect_index(self):
        changed=copy.deepcopy(self.raw)
        changed['gold_quotes']=['image1'];changed['answer_short']='private'
        for q in changed['text_quotes']:
            q['text']=q['text'][:96]+(' ' * max(0,96-len(q['text'])))+'HIDDEN_SUFFIX'
        # Use fully padded equal prefixes for a precise suffix-only mutation.
        original=copy.deepcopy(changed)
        original['gold_quotes']=self.raw['gold_quotes']
        original['answer_short']=self.raw['answer_short']
        for q in original['text_quotes']: q['text']=q['text'][:96]+'OTHER_SUFFIX'
        b,_=parse_record(changed);c,_=parse_record(original)
        self.assertEqual(CheapIndex(b,mode='balanced').find(['growth']),CheapIndex(c,mode='balanced').find(['growth']))

    def test_exclusions_and_small_or_single_modality_pools(self):
        example,_=parse_record(self.raw)
        index=CheapIndex(example,mode='balanced')
        result=index.find(['growth'],excluded=['image2','text1'],top_r=6)
        self.assertFalse({'image2','text1'} & {h['quote_id'] for h in result})
        self.assertEqual(len(index.find(['growth'],top_r=20)),10)
        self.raw['text_quotes']=[];self.raw['gold_quotes']=['image1']
        images,_=parse_record(self.raw)
        self.assertEqual(len(CheapIndex(images,mode='balanced').find(['growth'])),4)
        with self.assertRaises(ValueError): index.find(['growth'],top_r=0)

    def test_summary_keeps_index_variants_separate(self):
        from activeprobe.eval import summarize
        from activeprobe.backend import MockBackend
        from activeprobe.budget import Ledger
        from activeprobe.selector import run
        from activeprobe.eval import score
        raw=json.loads(Path('tests/fixtures/synthetic.jsonl').read_text().splitlines()[0])
        example,target=parse_record(raw)
        rows=[]
        for mode in CheapIndex.MODES:
            result=run(example,MockBackend(Ledger(1)),'active',3,index_mode=mode)
            result['metrics']=score(result,target)
            rows.append(result)
        summaries=summarize(rows)
        self.assertEqual(len(summaries),2)
        self.assertEqual({r['index_mode'] for r in summaries},set(CheapIndex.MODES))


if __name__=='__main__': unittest.main()
