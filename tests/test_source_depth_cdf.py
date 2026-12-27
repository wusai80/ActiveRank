import numpy as np
from activeprobe.source_depth_cdf import monotone_projection, targets, fit, predict, allocate


def test_pava_projects_violations_without_looking_at_labels():
    assert np.allclose(monotone_projection([.2,.8,.4,.9]),[.2,.6,.6,.9])
    assert np.allclose(monotone_projection([-1,2]),[0,1])


def test_outside_targets_are_not_false_at_specific_invented_depth():
    t=targets([None,100,3,1])
    assert t.shape==(4,29) and not t[:2].any()
    assert t[2,0]==0 and t[2,1:].all() and t[3].all()


def test_constant_model_is_smoothed_training_empirical_cdf():
    m=fit(np.zeros((3,0)),[2,5,None]);c=predict(m,np.zeros((1,0)))[0]
    assert np.isclose(c[2],(1+.5)/(3+15))
    assert np.isclose(c[5],(2+2)/(3+15))
    assert np.all(np.diff(c)>=0) and c[30]<1


def test_gate_and_capacity_preserve_initial_paid_prefix():
    curve=np.arange(31)/31
    q=allocate(dict(text=curve,image=curve),dict(text=8,image=36),dict(text=1,image=0))
    assert q==dict(text=8,image=22)
    assert allocate(dict(text=curve,image=curve),dict(text=36,image=36))==dict(text=15,image=15)
