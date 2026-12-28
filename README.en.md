# Nonlinear Structural Intervention Engine (NL-SIE)

[日本語](README.md)

**When memory is limited, what should be kept so that the right intervention can be chosen later?**

Suppose a process needs both A and B. If only A holds, B is what you have to change. If you remembered the rule as "A or B", you would conclude that the condition was already met.

NL-SIE is a Python research package that uses synthetic data to compare how mistaken logical conditions and different memory capacities affect the choice of intervention. It branched off from an early version of the [Structural Intervention Engine](https://github.com/boijaaa/Structural-Intervention-Engine/blob/main/README.en.md).

> The linked documents in this repository are in Japanese.

## [Timing of interventions and role reversal](experiments/structural-intervention-dynamics/)

Experimental data and re-aggregation code on three questions: the deadline for removing a stimulus, the opposite stimulus at +3σ, and the conditions under which characters in a story swap roles.

## Additional experiment: Does the same move work on circuits with the same output?

Enumerating all 480 circuits gives 68 kinds of ordinary output, and 109 kinds according to whether flipping one internal gate can change the output. **Answering both from the same record takes 264 kinds of symbol.** If one circuit is recorded at a fixed length before the input is known, and correct answers are guaranteed for all 16 inputs, each question separately needs 7 bits and both together need 9.

If only the ordinary input-output table is stored, the move that flips one external input can be chosen correctly. When the targets are limited to the 2 internal gates, the upper limit on choosing the right move, or "none", was **72.97%** over all 7,680 cases.

[Example of 2 circuits and method of calculation](experiments/functional_compression/internal_interventions.md) · [Verification code](experiments/functional_compression/verify_circuit_choices.py) · [Results in JSON](experiments/functional_compression/results/circuit_choices.json)

You can reproduce this with the standard library of Python 3.10 or later.

```sh
python experiments/functional_compression/verify_circuit_choices.py
```

## v0.6.0 — Compression for computing a function, and sufficiency for choosing interventions

I enumerated the whole of the known v0.5 circuit grammar and compared how many symbols each purpose needs. Fully restoring the original circuit takes 480 kinds, exactly reproducing the final output takes 68, and choosing the correct single move (or "none") takes 65. The last figure is the minimum under a specific condition of a single module and query.

This is the result of adding new encodings to the 90 graphs of the earlier main test, under a 48-byte limit.

| Storage method | Average size kept | Rule reproduction | Intervention success |
|---|---:|---:|---:|
| v0.5 structural abstraction | 39.7B | 73.6% | 73.6% |
| v0.6 circuit number (index9) | 36B | 100% | 100% |
| v0.6 truth-table number (function7) | 28B | 45.9% | 100% |

Re-evaluated on 540 graphs in total, the new methods reached 100% intervention success on every graph. The v0.5 figure reflects the encoding used at the time and is not the limit of what 48 bytes can hold. The fixed grammar, decoder, lookup table and working memory are outside the budget. Interventions are limited to flipping one input bit, and generalization to unknown grammars or to human cognition has not been tested.

[Mathematical conditions for sufficiency, verification of minimality and steps to reproduce](experiments/functional_compression/README.md) · [Re-evaluation data, all 2,700 rows](experiments/functional_compression/results/replay.csv)

```sh
python experiments/functional_compression/check.py
python experiments/functional_compression/minimum.py
python experiments/functional_compression/codec.py --out runs/functional_compression
```

## Quick start

This needs Python 3.10 or later and NumPy. No API key is required. The Python package is named `nlsie`, and it can be installed in the same environment as the original SIE (`sie`).

```sh
python -m pip install "numpy>=1.24"
python -m nlsie.memory_benchmark --development 6 --test 3 --replication 3 --out runs/demo
```

This is a small check that everything runs. The settings used for the table below are in the [steps to reproduce](V05_README.md).

## Earlier v0.5 results (same 48 bytes)

Each round used 90 unseen graphs, and the task was to choose a single input operation that changes the output. Correctly judging that no operation is possible also counts as success.

| Storage method | First evaluation | Additional evaluation |
|---|---:|---:|
| Store rules together in groups of 3 | 50.0% | 50.0% |
| Share repeated structure | 73.6% | 72.7% |
| Replace AND with OR before sharing | 33.7% | 33.2% |

When no structure was repeated, sharing brought no improvement. The replacement of logical conditions is an operation deliberately added in the experiment. Whether the same change happens inside people or LLMs has not been examined.

[Full results](RESULTS.md) · [Summary of the whole study](FINAL_RESEARCH_SUMMARY.md) · [Aggregate data](runs/structural_memory/report.json)

## Experiments and code

| Version | Question | Steps |
|---|---|---|
| 0.1 | How far does a local change spread? | [Graph propagation](LEGACY_README.md) |
| 0.2 | How many steps ahead should nonlinear ripples be predicted? | [Nonlinear model](V02_README.md) |
| 0.3 | At what point should you intervene? | [History and time](V03_README.md) |
| 0.4 | Is exploring beforehand worth the cost? | [Adaptive choice](V04_README.md) |
| 0.5 | Which logical structure should be kept? | [Structural memory](V05_README.md) |
| 0.6 | How far can information be reduced if it is needed only for interventions? | [Compression for computing a function](experiments/functional_compression/README.md) |
| 0.6 additional experiment | Can the same record serve both predicting the output and intervening inside? | [Flipping internal gates](experiments/functional_compression/internal_interventions.md) |

Run the tests with `python -m unittest discover -s tests -v`.

## License

[MIT](LICENSE)
