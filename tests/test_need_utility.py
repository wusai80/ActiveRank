import unittest
from activeprobe.need_utility import allocate, coverage, project_simplex, utility_gradient


def fixture(libraries=('table','image')):
    needs=[]
    for i,active in enumerate(libraries):
        needs.append({'id':f'N{i+1}','description':active,'weight':1.,'curves':{
            lib:{'midpoint':1.5+i,'width':.7,'ceiling':.95 if lib==active else 0.} for lib in libraries}})
    return {'needs':needs}


class NeedUtilityTests(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        m=fixture();x=[2.3,3.2]
        _,grad,_=utility_gradient(m,['table','image'],x)
        for i in range(2):
            plus=x.copy();minus=x.copy();plus[i]+=1e-5;minus[i]-=1e-5
            expected=(utility_gradient(m,['table','image'],plus)[0]-utility_gradient(m,['table','image'],minus)[0])/2e-5
            self.assertAlmostEqual(grad[i],expected,places=7)

    def test_curve_endpoints_and_complementarity(self):
        c={'midpoint':4.,'width':.5,'ceiling':.8}
        self.assertAlmostEqual(coverage(c,0)[0],0)
        self.assertAlmostEqual(coverage(c,8)[0],.8)
        self.assertGreater(coverage(c,3)[1],coverage(c,1)[1])
        m=fixture();ls=['table','image']
        joint=utility_gradient(m,ls,[4,4])[0]
        singles=utility_gradient(m,ls,[4,0])[0]+utility_gradient(m,ls,[0,4])[0]
        self.assertGreater(joint,singles)

    def test_projection_and_multi_queue_budget(self):
        p=project_simplex([-3.,2.,12.],8)
        self.assertAlmostEqual(sum(p),8);self.assertTrue(all(x>=0 for x in p))
        ls=['a','b','c','d'];r=allocate(fixture(ls),ls)
        self.assertEqual(sum(r['quotas'].values()),8)
        self.assertTrue(all(type(v) is int and v>=0 for v in r['quotas'].values()))
        self.assertLessEqual(r['iterations'],120)

    def test_library_permutation_preserves_unique_solution(self):
        m=fixture()
        a=allocate(m,['table','image'])['quotas'];b=allocate(m,['image','table'])['quotas']
        self.assertEqual(a,b)


if __name__=='__main__':unittest.main()
