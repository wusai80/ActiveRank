import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('mmqa16',ROOT/'scripts/mmqa_fusion_v16.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class MMQATest(unittest.TestCase):
    def test_normalization_handles_constant_source(self):
        for kind in ['minmax','zscore']:
            self.assertEqual(set(m.normalized_merge([{'a':1.,'b':1.},{'c':-4.,'d':2.}],kind)),{'a','b','c','d'})
            self.assertEqual(m.normalized_merge([{'a':1.,'b':1.},{'c':-4.,'d':2.}],kind)[0],'d')

    def test_roundrobin_exhausted_source(self):
        self.assertEqual(m.roundrobin(['a'],['b','c','d']),['a','b','c','d'])

    def test_ties_use_ids(self):
        self.assertEqual(m.ranking({'z':1.,'a':1.}),['a','z'])

    def test_visible_input_schema_and_gold_isolation(self):
        paths=list((m.OUT/'requests').glob('*.json'));self.assertEqual(len(paths),84)
        for p in paths:
            r=m.read(p)
            self.assertEqual(set(r),{'qid','question','common_table','budget','candidates'})
            for c in r['candidates']:
                self.assertEqual(set(c),{'id','doc_id','modality','title', 'text' if c['modality']=='text' else 'image_path'})
            self.assertEqual(set(r['common_table']),{'id','title','table_name','header','rows'})

    def test_unique_support_counts(self):
        inv=m.read(m.OUT/'inventory.json')
        self.assertEqual(sum(x['distinct_text_support']>=2 for x in inv),11)
        for p in (m.OUT/'labels').glob('*.json'):
            r=m.read(p);self.assertEqual(len(r['support_ids']),len(set(r['support_ids'])))

    def test_frozen_sample_reconstructs(self):
        inv=m.read(m.OUT/'inventory.json');sample=m.read(m.OUT/'sample-lock.json')['qids']
        result=[]
        for typ,n in [('Compose(TextQ,ImageListQ)',2),('Compose(ImageQ,TextQ)',2),('Compare(Compose(TableQ,ImageQ),Compose(TableQ,TextQ))',1),('Intersect(ImageListQ,TextQ)',1)]:
            result.extend(x['qid'] for x in sorted([r for r in inv if r['type']==typ],key=lambda r:m.sha(f'{m.SEED}|{r["qid"]}'.encode()))[:n])
        self.assertEqual(sample,result)


if __name__=='__main__':unittest.main()
