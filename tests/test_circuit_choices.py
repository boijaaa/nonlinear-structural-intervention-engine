"""Compare the standalone enumerator with the NL-SIE grammar and saved data."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "functional_compression"
sys.path.insert(0, str(EXPERIMENT))
import codec
import verify_circuit_choices as choices


def evaluate_all_inputs(rules, flip=None):
    """Recompute downstream gates on all 16 inputs after the intervention."""
    values = list(codec.sm.ASSIGNMENTS.T)
    for rule in rules:
        op = np.bitwise_and if rule.op == codec.sm.AND else np.bitwise_or
        out = op(values[rule.left], values[rule.right])
        values.append(out ^ 1 if rule.gate == flip else out)
    return values[-1]


class CircuitChoicesTests(unittest.TestCase):
    def test_matches_saved_json(self):
        result = subprocess.check_output(
            [sys.executable, "-I", str(EXPERIMENT / "verify_circuit_choices.py")]
        )
        saved = EXPERIMENT / "results" / "circuit_choices.json"
        self.assertEqual(json.loads(result), json.loads(saved.read_text(encoding="utf-8")))

    def test_internal_moves_for_all_circuits(self):
        rows = choices.scan()
        self.assertEqual(len(rows), 480)
        for number, (table, feasible, actions) in enumerate(rows):
            rules = codec.from_id(0, number)
            self.assertEqual(table, codec.function(rules), number)
            effective = [evaluate_all_inputs(rules, gate) != table for gate in (0, 1)]
            for x in range(16):
                moves = {gate for gate in (0, 1) if effective[gate][x]}
                self.assertEqual(feasible[x], bool(moves), (number, x))
                self.assertEqual(actions[x], moves or {-1}, (number, x))
        self.assertEqual(len({(table, feasible) for table, feasible, _ in rows}), 264)

    def test_same_table_different_feasibility(self):
        first, second = choices.scan()[:2]
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[2][0], {-1})
        self.assertEqual(second[2][0], {0, 1})
