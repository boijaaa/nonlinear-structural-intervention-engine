"""v0.6 calculations: recompute everything and compare with the saved results."""
import ast
import contextlib
import csv
import io
import itertools
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "functional_compression"
RESULTS = EXPERIMENT / "results"
sys.path.insert(0, str(EXPERIMENT))
import check
import codec

# minimum.py does its work, and prints its result, when it is imported.
_printed = io.StringIO()
with contextlib.redirect_stdout(_printed):
    import minimum
MINIMUM_OUTPUT = _printed.getvalue()
FILLER = bytes(6)  # Unused part of each stored rule.


def read_rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def parse_summary(text):
    """Split replay.txt into {(split, policy): (count, means)} and [(mean, low, high)]."""
    means, differences = {}, []
    for line in text.splitlines():
        if line.startswith("index9 - abstract_module"):
            numbers = re.findall(r"-?\d+(?:\.\d*)?(?:e-?\d+)?", line.split(":", 1)[1])
            differences.append(tuple(map(float, numbers)))
        else:
            split, policy, count, values = line.split(" ", 3)
            means[split, policy] = int(count), ast.literal_eval(values)
    return means, differences


class ExhaustiveTests(unittest.TestCase):
    def test_audit_matches_saved_result(self):
        saved = json.loads((RESULTS / "exhaustive.json").read_text(encoding="utf8"))
        self.assertEqual(check.audit(), saved)


class MinimumTests(unittest.TestCase):
    def test_output_matches_saved_result(self):
        saved = (RESULTS / "minimum.txt").read_text(encoding="utf8")
        self.assertEqual(MINIMUM_OUTPUT.splitlines(), saved.splitlines())

    def test_65_groups_cover_each_truth_table_once(self):
        members = [y for group in minimum.groups for y in group]
        self.assertEqual(len(minimum.groups), 65)
        self.assertEqual(len(members), 68)
        self.assertEqual(set(members), set(codec.FWD))

    def test_each_group_shares_a_correct_action_for_every_query(self):
        for group in minimum.groups:
            for i in range(16):
                for target in (0, 1):
                    # A table that already gives the target is never asked this query.
                    asked = [y for y in group if y[i] != target]
                    if asked:
                        self.assertTrue(frozenset.intersection(*(check.action(y, i) for y in asked)))

    def test_no_code_smaller_than_65(self):
        # 65 tables where no two can share a symbol force at least 65 symbols.
        def separate(tables):
            return not any(minimum.compatible(a, b) for a, b in itertools.combinations(tables, 2))
        alone = [y for y in codec.FWD
                 if not any(minimum.compatible(y, z) for z in codec.FWD if z != y)]
        rest = [y for y in codec.FWD if y not in alone]
        self.assertEqual((len(alone), len(rest)), (62, 6))
        self.assertTrue(any(separate(alone + list(three))
                            for three in itertools.combinations(rest, 3)))


class CodecTests(unittest.TestCase):
    def test_all_480_circuits_have_their_own_number(self):
        circuits = [codec.from_id(0, j) for j in range(480)]
        self.assertEqual(len(set(circuits)), 480)
        self.assertEqual([codec.to_id(rs) for rs in circuits], list(range(480)))
        for bad in (-1, 480):
            with self.assertRaises(ValueError):
                codec.from_id(0, bad)

    def test_all_circuits_survive_in_every_slot(self):
        for j in range(480):
            m = j % 32
            chapter = tuple(codec.sm.raw(r, False, FILLER) for r in codec.from_id(m, j))
            others = [tuple(codec.sm.raw(r, False, FILLER) for r in codec.from_id(n, (j + n) % 480))
                      for n in range(32) if n != m]
            for width, size in ((9, 36), (7, 28)):
                blob = codec.encode([*others, chapter], width)
                self.assertEqual(len(blob), size)
                got = tuple(codec.decode(blob, width)[3 * m:3 * m + 3])
                if width == 9:
                    self.assertEqual(got, codec.from_id(m, j))
                self.assertEqual(codec.function(got), codec.function(codec.from_id(m, j)))

    def test_missing_module_is_rejected(self):
        for width in (9, 7):
            with self.assertRaises(ValueError):
                codec.decode(bytes(4 * width), width)


class ReplayTests(unittest.TestCase):
    """Rerun all 540 graphs with all five policies."""

    @classmethod
    def setUpClass(cls):
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(printed):
            codec.run(out)
            cls.rows = read_rows(Path(out) / "replay.csv")
        cls.means, cls.differences = parse_summary(printed.getvalue())

    def test_every_row_matches_saved_result(self):
        saved = read_rows(RESULTS / "replay.csv")
        self.assertEqual(len(self.rows), 540 * 5)
        self.assertEqual(len(self.rows), len(saved))
        labels = ("split", "seed", "family", "policy")
        for new, old in zip(self.rows, saved):
            self.assertEqual(new.keys(), old.keys())
            for key in old:
                if key in labels:
                    self.assertEqual(new[key], old[key])
                else:
                    self.assertAlmostEqual(float(new[key]), float(old[key]), places=9,
                                           msg=f"{[old[k] for k in labels]} {key}")

    def test_summary_matches_saved_result(self):
        means, differences = parse_summary((RESULTS / "replay.txt").read_text(encoding="utf8"))
        self.assertEqual(len(means), 4 * 5)
        self.assertEqual(self.means.keys(), means.keys())
        for key, (count, values) in means.items():
            self.assertEqual(self.means[key][0], count)
            self.assertEqual(self.means[key][1].keys(), values.keys())
            for name, value in values.items():
                self.assertAlmostEqual(self.means[key][1][name], value, delta=2e-6, msg=f"{key} {name}")
        self.assertEqual(len(differences), 4)
        self.assertEqual(len(self.differences), 4)
        for new, old in zip(self.differences, differences):
            self.assertEqual(len(old), 3)
            self.assertEqual(len(new), 3)
            self.assertAlmostEqual(new[0], old[0], places=9)
            # The interval is resampled; NumPy may change its random stream between versions.
            self.assertAlmostEqual(new[1], old[1], delta=0.01)
            self.assertAlmostEqual(new[2], old[2], delta=0.01)


if __name__ == "__main__":
    unittest.main()
