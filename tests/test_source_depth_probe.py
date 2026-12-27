import math
import numpy as np

from activeprobe.source_depth_probe import metadata_groups,capped_log_depth,fit_ridge,predict,quotas


def test_groups_use_transitive_metadata_overlap_not_answer_fields():
    qs=[dict(qid='a',metadata=dict(table_id='one',text_doc_ids=['t'])),
        dict(qid='b',metadata=dict(table_id='two',text_doc_ids=['t'],image_doc_ids=['i'])),
        dict(qid='c',metadata=dict(table_id='three',image_doc_ids=['i'])),
        dict(qid='d',metadata=dict(table_id='four',intermediate_answers=['t']))]
    g,r=metadata_groups(qs)
    assert g['a']==g['b']==g['c'] and g['d']!=g['a']
    assert all('intermediate' not in key for values in r.values() for key in values)


def test_capped_target_does_not_invent_unreachable_true_depth():
    assert capped_log_depth(None)==capped_log_depth(500)==math.log1p(31)
    assert capped_log_depth(1)==math.log1p(2)


def test_ridge_handles_constant_features_and_is_train_scaled():
    m=fit_ridge([[1,2],[1,3],[1,4]],[[1,2],[2,3],[3,4]])
    assert m['mean']==[1,3] and m['scale'][0]==1
    p=predict(m,[[1,1000]])
    assert np.isfinite(p).all() and np.all(p<=31) and np.all(p>=2)


def test_quota_ledger_capacity_and_source_exchange_symmetry():
    a=quotas(dict(text=20,image=10),dict(text=36,image=36))
    b=quotas(dict(text=10,image=20),dict(text=36,image=36))
    assert sum(a.values())==30 and a['text']==b['image'] and a['image']==b['text']
    assert quotas(dict(text=31,image=2),dict(text=7,image=36))==dict(text=7,image=23)
