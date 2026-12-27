import unittest
from copy import deepcopy
from activeprobe.composition_structure_v9 import derive,validate_case,validate_review

def fixture():
 case={'case_id':'c1','initial_ids':['text0'],'sources':[{'quote_id':i,'modality':'image' if i.startswith('image') else 'text',**({'path':i+'.jpg'} if i.startswith('image') else {})} for i in ('text0','text1','text2','image1')]}
 def opt(ids):return {'ids':ids,'evidence':[{'quote_id':i,'locator':'row 1','claim':'fact'} for i in ids],'why_sufficient':'source supports fact','why_each_needed':'distinct necessary inputs'}
 row={'case_id':'c1','reference_status':'scorable','coverage_exhaustive':True,'reason':'all sources checked','images_inspected':['image1.jpg'],'units':[{'unit_id':'u1','requirement':'first fact','support_options':[opt(['text1'])],'missing_reason':None},{'unit_id':'u2','requirement':'second fact','support_options':[opt(['image1'])],'missing_reason':None}], 'blocked_sets':[],'higher_budget_witness':None,'axes':{a:{'status':'absent','reason':'checked','witnesses':[]} for a in ('redundancy','scope_distractor','actual_conflict')}}
 return row,case,opt

class StructureTests(unittest.TestCase):
 def test_pair_necessity_has_exhaustive_singleton_negative_certificate(self):
  r,c,_=fixture();d=derive(r,c);self.assertEqual(d['class'],'pair_necessary');self.assertEqual(d['minimal_sets'],[['image1','text1']]);self.assertEqual(d['enumerated_actions'],7)
  self.assertTrue(all(not x['sufficient'] and x['missing_units'] for x in d['action_certificates'] if len(x['ids'])<2))
 def test_initial_information_changes_minimum_new_budget(self):
  r,c,o=fixture();r['units'][0]['support_options']=[o(['text0'])];self.assertEqual(derive(r,c)['class'],'single_sufficient')
  r['units'][1]['support_options']=[o(['text0'])];self.assertEqual(derive(r,c)['class'],'initial_sufficient')
 def test_hidden_singleton_shortcut_prevents_false_joint_class(self):
  r,c,o=fixture()
  for u in r['units']:u['support_options'].append(o(['text2']))
  self.assertEqual(derive(r,c)['class'],'single_sufficient')
 def test_joint_support_and_scope_rejection(self):
  r,c,o=fixture();r['units']=[{'unit_id':'binding','requirement':'join sources','support_options':[o(['text1','image1'])],'missing_reason':None}]
  self.assertEqual(derive(r,c)['class'],'pair_necessary');r['blocked_sets']=[{'ids':['image1','text1'],'reason':'incompatible period'}]
  self.assertEqual(derive(r,c)['class'],'unresolved')
 def test_missing_pool_and_incomplete_review_are_distinct(self):
  r,c,_=fixture();r['units'][0]['support_options']=[];r['units'][0]['missing_reason']='source missing';self.assertEqual(derive(r,c)['class'],'pool_insufficient')
  r['coverage_exhaustive']=False;self.assertEqual(derive(r,c)['class'],'unresolved')
 def test_more_than_two_requires_positive_witness(self):
  r,c,o=fixture();r['units'].append({'unit_id':'third','requirement':'third fact','support_options':[o(['text2'])],'missing_reason':None})
  self.assertEqual(derive(r,c)['class'],'unresolved');r['higher_budget_witness']={'ids':['text1','text2','image1'],'scope_compatible':True,'reason':'all three facts'}
  self.assertEqual(derive(r,c)['class'],'more_than_two')
 def test_coverage_locators_and_unknown_ids_fail_closed(self):
  r,c,o=fixture()
  for mutate in (lambda x:x.update(images_inspected=[]),lambda x:x['units'][0].update(support_options=[o(['gold'])]),lambda x:x['units'][0]['support_options'][0].update(evidence=[])):
   bad=deepcopy(r);mutate(bad)
   with self.assertRaises(ValueError):derive(bad,c)
 def test_nonminimal_support_options_rejected(self):
  r,c,o=fixture();r['units'][0]['support_options'].append(o(['text1','text2']))
  with self.assertRaises(ValueError):derive(r,c)
 def test_positive_axis_needs_evidence(self):
  r,c,_=fixture();r['axes']['actual_conflict']['status']='present'
  with self.assertRaises(ValueError):derive(r,c)
 def test_review_must_bind_original_inputs_and_model(self):
  r,c,_=fixture();review={'schema':'composition-v9-structure','completed':True,'reviewer_model_label':'model A','input_lock_sha256':'hash','cases':[r]}
  self.assertEqual(validate_review(review,[c],'hash','model A')['c1']['class'],'pair_necessary')
  with self.assertRaises(ValueError):validate_review(review,[c],'wrong','model A')
if __name__=='__main__':unittest.main()
