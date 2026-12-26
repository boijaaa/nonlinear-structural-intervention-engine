import unittest
import numpy as np
from dataclasses import replace
from nlsie.temporal import (Monitor,make_episode,monitor_episode,nominal_forecasts,
                          actual_outcomes,online_picks,evaluate_episode,POLICIES,FIRST,LAST)

class TemporalTests(unittest.TestCase):
    def test_phases_and_past_only_z(self):
        m=Monitor(window=4,warmup=8)
        rows=[m.update(v) for v in [0.,1.,0.,1.,0.,1.,0.,1.]+[.1]*6+[2.,1.9,2.1]]
        self.assertIn("squeeze",[r["phase"] for r in rows])
        self.assertIn("breakout",[r["phase"] for r in rows])
        self.assertIn("expansion",[r["phase"] for r in rows])
        self.assertAlmostEqual(rows[14]["past_mean"],.1)
        self.assertGreater(rows[14]["z"],3)
    def test_prefix_invariant(self):
        data=np.random.default_rng(10).uniform(0,1,80)
        a=Monitor();b=Monitor()
        one=[a.update(v) for v in data]
        two=[b.update(v) for v in data[:31]]
        self.assertEqual(one[:31],two)
    def test_bounded_history(self):
        m=Monitor()
        for i in range(1000):m.update(float(i%13))
        self.assertEqual(m.count,1000)
        self.assertEqual(len(m.history),m.window)
    def test_invalid(self):
        with self.assertRaises(ValueError):Monitor(window=1)
        with self.assertRaises(ValueError):Monitor().update(float("nan"))
    def test_matched_conditions(self):
        a=make_episode(20000,"coupled");b=make_episode(20000,"independent");c=make_episode(20000,"opposed")
        np.testing.assert_array_equal(a.drivers,b.drivers)
        np.testing.assert_array_equal(a.drivers,c.drivers)
        np.testing.assert_array_equal(a.nominal.theta,b.nominal.theta)
        self.assertEqual(a.quiet_start,a.vulnerable_start)
        self.assertTrue(c.vulnerable_end<=c.quiet_start or c.vulnerable_start>=c.quiet_end)
    def test_baseline_step(self):
        e=make_episode(4,"coupled")
        for t in range(4):
            x=replace(e.actual_base,theta=e.theta[t]).step(e.states[t])
            x[:4]=e.drivers[t+1]
            np.testing.assert_allclose(x,e.states[t+1])
    def test_no_future_forecast(self):
        e=make_episode(5,"coupled")
        a=nominal_forecasts(e,8)
        x=e.states.copy()
        x[31:]=.8
        b=nominal_forecasts(replace(e,states=x),8)
        np.testing.assert_allclose(a[:31],b[:31])
    def test_input_monitor_no_hidden_dependency(self):
        a=make_episode(20002,"coupled")
        b=make_episode(20002,"opposed")
        rows_a=monitor_episode(a);rows_b=monitor_episode(b)
        self.assertEqual([r["phase"] for r in rows_a],[r["phase"] for r in rows_b])
    def test_fixed_dose_and_horizon(self):
        e=make_episode(20000,"coupled")
        o=actual_outcomes(e,16)
        self.assertEqual(o["impact"].shape,(LAST-FIRST+1,10))
        np.testing.assert_allclose(o["dose"],.1,atol=1e-10)
        self.assertTrue(np.all(o["retained"]<=o["switches"]))
        self.assertTrue(np.all((o["impact"]>=0)&(o["impact"]<=1)))
    def test_online_prefix_policy(self):
        e=make_episode(20003,"coupled");r=monitor_episode(e);f=nominal_forecasts(e,16)
        picks=online_picks(r,f,20003)
        cutoff=picks["squeeze"][0]
        r2=[dict(x) for x in r]
        for x in r2[cutoff+1:]:x["phase"]="squeeze"
        f2=f.copy();f2[cutoff+1:]=999
        self.assertEqual(picks["squeeze"],online_picks(r2,f2,20003)["squeeze"])
    def test_exact_reproduction(self):
        a=evaluate_episode(20003,"opposed",16)
        b=evaluate_episode(20003,"opposed",16)
        self.assertEqual(a,b)
        self.assertEqual(len(a[0]),len(POLICIES))
        self.assertEqual(a[0][-1]["regret"],0)
        self.assertTrue(all(r["regret"]>=-1e-12 for r in a[0]))

if __name__=="__main__":unittest.main()
