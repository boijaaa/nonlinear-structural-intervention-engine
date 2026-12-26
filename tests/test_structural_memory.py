import unittest
from types import SimpleNamespace
import numpy as np
from nlsie.structural_memory import (Rule,AND,OR,raw,unraw,pack_rule,unpack_rule,
  signature,expand,infer,make_case,encode,metrics,evaluate_case,noninjective_pair,
  BUDGETS,POLICIES,REDUNDANCY,_entry_decode)
from nlsie.memory_benchmark import select_codecs,add_selected

class MemoryTests(unittest.TestCase):
    def test_codecs_roundtrip(self):
        for f in REDUNDANCY:
            c=make_case(123,f)
            for ch in c.chapters:
                rs=[unraw(b) for b in ch]
                for r in rs:self.assertEqual(unpack_rule(pack_rule(r)),r)
                self.assertEqual(tuple(rs),expand(rs[0].module,signature(rs)))
                self.assertEqual(raw(rs[0],bool(ch[0][5]),ch[0][6:]),ch[0])
    def test_exact_budget_all(self):
        for f in REDUNDANCY:
            c=make_case(124,f)
            stream=SimpleNamespace(seed=c.seed,chapters=c.chapters)
            for budget in BUDGETS:
                for p in POLICIES:
                    b,rs=encode(stream,budget,p)
                    self.assertLessEqual(len(b),budget)
                    self.assertEqual(len(rs),len(set((r.module,r.gate) for r in rs)))
    def test_full_exact(self):
        c=make_case(125,"medium")
        b,r=encode(c,0,"raw_full")
        m=metrics(c,b,r)
        self.assertEqual(len(b),1152)
        self.assertEqual(m["rule_recall"],1)
        self.assertEqual(m["intervention_success"],1)
        self.assertEqual(m["wrong_confident"],0)
    def test_lossless_reconstruction_when_retained(self):
        c=make_case(123,"high")
        for p in ("raw_random","compact_relevant","packed_module","abstract_module","abstract_blind"):
            _,rs=encode(c,48,p)
            self.assertTrue(all(r==c.truth[r.module][r.gate] for r in rs))
    def test_prefix_no_unseen_modules(self):
        c=make_case(123,"medium")
        stream=SimpleNamespace(seed=c.seed,chapters=c.chapters[:10])
        ids={ch[0][0] for ch in stream.chapters}
        for p in POLICIES:
            _,r=encode(stream,192,p)
            self.assertTrue(all(x.module in ids for x in r))
    def test_exact_template_aggregation(self):
        c=make_case(42,"high")
        b,r=encode(c,192,"abstract_module")
        entries=_entry_decode(b)
        self.assertTrue(all(e[2] for e in entries))
        self.assertLessEqual(len(b),24)
        self.assertEqual(len(r),72)
        self.assertEqual(metrics(c,b,r)["rule_recall"],1)
    def test_unique_pattern_fallback(self):
        c=make_case(41,"low")
        b,r=encode(c,48,"abstract_module")
        b2,r2=encode(c,48,"packed_module")
        self.assertEqual(b,b2);self.assertEqual(r,r2)
    def test_flattening_same_topology(self):
        c=make_case(46,"medium")
        a,rs=encode(c,48,"compact_relevant")
        b,flat=encode(c,48,"flattened_compact")
        self.assertEqual(len(a),len(b))
        self.assertEqual([(r.module,r.gate,r.left,r.right) for r in rs],
                         [(r.module,r.gate,r.left,r.right) for r in flat])
        self.assertTrue(all(r.op==OR for r in flat))
        m1=metrics(c,a,rs);m2=metrics(c,b,flat)
        self.assertEqual(m1["topology_recall"],m2["topology_recall"])
        self.assertGreater(m1["rule_recall"],m2["rule_recall"])
    def test_sound_abstention_and_wrong_confidence(self):
        c=make_case(44,"high")
        a,rs=encode(c,48,"abstract_module")
        self.assertEqual(metrics(c,a,rs)["wrong_confident"],0)
        b,fr=encode(c,48,"flattened_abstract")
        self.assertGreater(metrics(c,b,fr)["wrong_confident"],0)
    def test_metrics_partition(self):
        c=make_case(100,"medium")
        for r in evaluate_case(c,(48,)):
            self.assertAlmostEqual(r["rule_recall"]+r["rule_wrong"]+r["rule_missing"],1.)
            self.assertAlmostEqual(r["intervention_success"]+r["intervention_abstain"]+r["wrong_confident"],1.)
    def test_collision(self):
        for seed in range(10):
            a,b=noninjective_pair(seed,True)
            self.assertEqual(a[0:2],b[0:2]);self.assertNotEqual(a[2],b[2]);self.assertEqual(a[3],b[3])
            a,b=noninjective_pair(seed,False)
            self.assertNotEqual(a[0],b[0]);self.assertEqual(a[2],a[3]);self.assertEqual(b[2],b[3])
    def test_unknown_not_false(self):
        self.assertTrue(np.all(infer({})==-1))
        # Known OR output, unknown left input, known leaf true -> provable true.
        r=Rule(0,2,0,4,OR)
        y=infer({2:r})
        np.testing.assert_array_equal(y[1::2],np.ones(8,dtype=int))
        np.testing.assert_array_equal(y[0::2],np.full(8,-1,dtype=int))
    def test_selection_frozen(self):
        dev=sum([evaluate_case(make_case(i,REDUNDANCY[i%3])) for i in range(3)],[])
        test=evaluate_case(make_case(200,"low"))
        selected=select_codecs(dev)
        out=add_selected(test,selected)
        self.assertEqual(len([r for r in out if r["policy"]=="selected_codec"]),len(BUDGETS))
        for b in BUDGETS:
            r=next(r for r in out if r["budget"]==b and r["policy"]=="selected_codec")
            self.assertEqual(r["codec"],selected[str(b)])
if __name__=="__main__":unittest.main()
