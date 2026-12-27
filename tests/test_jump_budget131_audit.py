import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('budget_audit', Path(__file__).resolve().parents[1]/'scripts/audit_mmqa_jump_budget131.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_nested_schedule_preserves_paid_and_redistributes_saturated_source():
    a = audit.quotas_for_budget({'text':28,'image':2}, {'text':29,'image':36}, {'text':26,'image':1}, 40)
    b = audit.quotas_for_budget({'text':28,'image':2}, {'text':29,'image':36}, {'text':26,'image':1}, 50)
    assert a == {'text':29,'image':11}
    assert b == {'text':29,'image':21}


def test_bound_counts_paid_positions_and_alias_representatives_not_native_rank():
    tl = {s:[dict(id=f'{s}{i}',doc_id=f'{s}{i}',rank=i,action='read') for i in range(1,5)] for s in audit.SOURCES}
    tl['image'][3].update(action='exact_alias',representative='image1')
    order = {'text':['text1','text2','text4','text3'],'image':['image1','image2','image3']}
    paid = {'text':['text1','text2'],'image':['image1','image2']}
    gold = {'text':{'text4'},'image':{'image4'}}
    r = audit.minimum_in_order(tl,order,paid,gold)
    assert r['required_paid']=={'text':3,'image':2} and r['total']==5
    tl['text'][3]['action']='near_discard'
    r = audit.minimum_in_order(tl,order,paid,gold)
    assert r['total'] is None and r['obstacles'][0]['reason']=='near_discard'
