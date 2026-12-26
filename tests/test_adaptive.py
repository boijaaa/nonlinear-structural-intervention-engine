import unittest
import numpy as np
from dataclasses import replace
from nlsie.adaptive import (trial,observe,calibrate,features,matrix,resistance,probe,fit,stop,
                          PAIRS,PROBE_COUNT,PROBE_COST,TOTAL_COST,PROBE_DOSES,RESISTANCE_RESPONSE,
                          FEATURE_SETS,TIMES)
from nlsie.adaptive_benchmark import make_record,train_models,select,evaluate_test,POLICIES

class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed=50123
        cls.cal=calibrate(cls.seed,"coupled")
        cls.ep=trial(cls.seed,998123,"coupled")
        cls.obs=observe(cls.ep)
        cls.blocks=features(cls.obs,cls.cal)

    def test_budget(self):
        self.assertEqual(len(self.cal.rows),PROBE_COUNT)
        self.assertAlmostEqual(self.cal.cost,PROBE_COST)
        self.assertAlmostEqual(TOTAL_COST,1.)
        self.assertEqual(np.isfinite(self.cal.pair_signed).sum(),6)
        self.assertEqual(self.cal.single.shape,(2,4,2))
    def test_censoring(self):
        x=np.array([[.02,.03],[.01,.02],[.001,.002],[.02,.001]])
        r,c=resistance(x)
        np.testing.assert_allclose(r,[.025,.05,.05,.025])
        np.testing.assert_array_equal(c,[0,0,1,0])
    def test_zero_probe(self):
        dose,y,vec=probe(self.ep,16,np.zeros(4))
        self.assertEqual(dose,0.)
        np.testing.assert_allclose(vec,0.,atol=1e-14)
        self.assertAlmostEqual(y,0.)
    def test_same_graph_independent_forcing(self):
        ep2=trial(self.seed,998124,"coupled")
        np.testing.assert_array_equal(self.ep.actual_base.w,ep2.actual_base.w)
        self.assertFalse(np.array_equal(self.ep.drivers,ep2.drivers))
    def test_hidden_data_not_in_observations(self):
        self.assertFalse(hasattr(self.obs,"theta"))
        self.assertFalse(hasattr(self.obs,"actual_base"))
        self.assertFalse(hasattr(self.obs,"vulnerable_start"))
    def test_ablation_and_missingness(self):
        for name in FEATURE_SETS:
            x=matrix(self.blocks,name)
            self.assertEqual(x.shape[:2],(len(TIMES),10));self.assertTrue(np.isfinite(x).all())
        c=replace(self.cal,single=self.cal.single*2,pair_signed=self.cal.pair_signed*2)
        b=features(self.obs,c)
        np.testing.assert_array_equal(self.blocks["base"],b["base"])
        self.assertFalse(np.array_equal(self.blocks["R"],b["R"]))
        self.assertFalse(np.array_equal(self.blocks["T"],b["T"]))
        # First 4 actions are singles; pair observations never provided for singles.
        np.testing.assert_array_equal(self.blocks["I"][:,:4,:],0)
    def test_prefix_features(self):
        changed=self.obs.states.copy()
        changed[40:]=.9
        obs2=replace(self.obs,states=changed)
        for name in FEATURE_SETS:
            a=matrix(self.blocks,name);b=matrix(features(obs2,self.cal),name)
            np.testing.assert_array_equal(a[:40-TIMES[0]],b[:40-TIMES[0]])
    def test_stop_no_future(self):
        first=np.array([[.1,.15],[.2,.4],[.9,1.]])
        self.assertEqual(stop(first,.3),(1,1))
        first[2]=.01
        self.assertEqual(stop(first,.3),(1,1))
        self.assertEqual(stop(first,2),(2,0))
    def test_regression(self):
        x=np.linspace(0,1,100)[:,None];y=.2+.7*x[:,0]
        m=fit(x,y,penalty=.01)
        self.assertLess(float(np.mean(abs(m.predict(x)-y))),.001)
    def test_reproducible_calibration(self):
        c2=calibrate(self.seed,"coupled")
        self.assertEqual(self.cal.rows,c2.rows)
        np.testing.assert_allclose(self.cal.pair_signed,c2.pair_signed,equal_nan=True)
    def test_frozen_holdout_overlap_rejected(self):
        from nlsie.adaptive_holdout import evaluate_frozen
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"source";root.mkdir()
            (root/"report.json").write_text(json.dumps({"design":{"split_seeds":{"train":[10],"validation":[20],"test":[30]}}}))
            with self.assertRaises(ValueError):evaluate_frozen(root,9,3,Path(tmp)/"test")
    def test_train_and_select_no_labels(self):
        train=[make_record(50100,True),make_record(50101,True)]
        val=[make_record(60100,True)]
        r=make_record(70100,False)
        m,th,_=train_models(train,val)
        minimal={k:r[k] for k in ("seed","blocks","obs")}
        p,_=select(minimal,m,th)
        self.assertNotIn("hindsight",p)
        rows=evaluate_test(r,m,th)
        self.assertEqual(len(rows),len(POLICIES))
        for row in rows:
            self.assertAlmostEqual(row["total_dose"],.1 if row["policy"]=="zero_probe" else 1.)
            self.assertGreaterEqual(row["hindsight_regret"],-1e-12)
        a={row["policy"]:row for row in rows}
        self.assertEqual(a["base"]["impact"],a["zero_probe"]["impact"])
        self.assertEqual(a["base"]["action"],a["zero_probe"]["action"])

if __name__=="__main__":unittest.main()
