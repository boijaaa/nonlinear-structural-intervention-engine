import unittest
import numpy as np
from nlsie.nonlinear import energy, actions, make_case, rollout, metrics, interaction_gain, bistability_probe
from nlsie.benchmark import evaluate_case

class NonlinearTests(unittest.TestCase):
    def test_energy_bound(self):
        x=np.random.default_rng(17).uniform(0,1,(500,100))
        self.assertTrue(np.all((energy(x)>=0)&(energy(x)<=1)))
        self.assertAlmostEqual(float(energy(np.zeros(100))),0.)
        self.assertAlmostEqual(float(energy(np.ones(100))),.5)
    def test_bounds_and_dose(self):
        p,x=make_case(104)
        for mode in ("full","linearized","no_interaction","no_energy"):
            t=rollout(p,x,actions(),24,mode)
            self.assertEqual(t.shape,(11,25,100))
            self.assertTrue(np.isfinite(t).all())
            self.assertTrue(np.all((0<=t)&(t<=1)))
            self.assertTrue(np.allclose(t[:,:,0:4],t[:,0:1,0:4]))
            np.testing.assert_allclose(metrics(t,actions())["dose"],.10)
    def test_deterministic(self):
        p,x=make_case(7);q,y=make_case(7)
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(rollout(p,x,actions()),rollout(q,y,actions()))
    def test_counterfactual_noop(self):
        from nlsie.core import Action
        p,x=make_case(8); a=[Action("noop",{},cost=0)]
        m=metrics(rollout(p,x,a),a)
        self.assertEqual(m["impact"][0],0)
        self.assertEqual(m["switches"][0],0)
    def test_ablations_baseline_match_first_step(self):
        p,x=make_case(8)
        for mode in ("linearized","no_interaction","no_energy"):
            np.testing.assert_allclose(rollout(p,x,actions(),1,mode)[0,1],p.step(x),atol=1e-9)
    def test_pair_gain_linear_control(self):
        p,x=make_case(8)
        from nlsie.core import Action
        from itertools import combinations
        a=[Action("a",{"d0":.05}),Action("b",{"d1":.05}),Action("ab",{"d0":.05,"d1":.05})]
        t=rollout(p,x,a,1,"linearized")
        np.testing.assert_allclose(t[3,1]-t[2,1]-t[1,1]+t[0,1],0,atol=1e-8)
    def test_interaction_and_bistability(self):
        p,x=make_case(8)
        self.assertEqual(len(interaction_gain(p,x)),6)
        self.assertIn(bistability_probe(p,x),range(5))
    def test_locked_driver_set(self):
        from nlsie.core import Action
        p,x=make_case(8)
        with self.assertRaises(ValueError):rollout(p,x,[Action("bad",{"g0":.1})])
    def test_benchmark_invariants(self):
        r,c,d=evaluate_case(100,24)
        self.assertEqual(len(r),7);self.assertEqual(len(c),10)
        full=next(x for x in r if x["policy"]=="nonlinear_full")
        self.assertAlmostEqual(full["impact_regret"],0)
        self.assertTrue(all(0<=x["switches"]<=4 for x in r))
        self.assertTrue(all(abs(x["dose"]-.1)<1e-9 for x in r))
        r2,c2,d2=evaluate_case(100,24,.035)
        self.assertEqual([x["action"] for x in r],[x["action"] for x in r2])
        self.assertTrue(all(x["impact_regret"]>=-1e-12 for x in r2))

if __name__=="__main__":unittest.main()
