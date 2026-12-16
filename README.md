# Proof Paths

A frozen language model chooses a path through a graph. When a fact changes, the index updates the evidence for each affected question. The answer may stay the same even when its proof must change.

[Read the paper](paper/main.pdf) · [Download LaTeX](paper/source.tar.gz) · [Inspect one replay](results/example.jsonl) · [Compare measurements](results/summary.csv) · [AtlasKV audit](atlas/README.md)

## Replay a deletion

From the repository root, use Python 3.12 with SQLite FTS5. The replay and tests work offline with the standard library.

```sh
python3 proof.py | python3 verify.py
python3 -m unittest discover -s tests -v
```

For the question **Which continent contains an airport in region r7c4b0229f25f?**, the two airport records take different routes through Serbia.

| Version | Evidence IDs shown to the reader | Answer |
| --- | --- | --- |
| 26 | 70793 → 7843 → 47796 | Europe |
| 27 | 70794 → 38034 → 47796 | Europe |
| 28 | 70794 → 100000051 → 47646 | Asia |
| 29 | No live path | Abstain |
| 30 | 70793 → 100000052 → 47796 | Europe |

Version 27 retires **7843**. The independent interpreter rebuilds the eligible paths from the projection and edit log, accepts aliases and any valid witness, and rejects a retired link. Later edits simulate a replacement, withdrawal and restoration. They make no claims about airport geography.

## What changed the ranking?

* In 288 held-out geographic snapshots, maintained results, fresh graph traversal, SQL, the tuned text index and epoch invalidation all returned the exact current proof set. Unchecked reuse produced 96 stale answers. It showed the obsolete proof first on all 48 alternate-path deletions.
* In a separate experiment with 32 registered queries sharing a suffix, maintenance lost to traversal at 16 reads per edit and won at 32. At 32 the median edit-plus-read times were 67.40 and 89.62 microseconds. An unrelated edit favored maintenance throughout the grid.
* At one million controlled facts, the median edit plus first access was 10.46 microseconds for maintenance and 22.29 for traversal. The host was heavily loaded. These figures measure graph operations with compiled plans. First-token, indexing and rebuild times are separate.

The frozen Qwen3-0.6B planner scores two answer types over masked natural-language questions. It chose three of four main forms correctly before calibration. The four development examples set a single threshold. The same wording recurs across test anchors. A separate reader with gold evidence scored 24/72, versus 18/72 closed book. The exact executor performs the joins. The experiment establishes no general language understanding, learned-memory or GPU advantage.

## Reproduce

[Commands and measurement definitions](REPRODUCE.md) cover live model inference, cold and warm runs, independent scoring, figures and PDF compilation. The [source notes](data/README.md) describe pinned inputs and redistribution terms.

* [paths.py](paths.py) maintains all reachable prefixes, including misses, for finite positive paths. Calls are serialized. The log allows historical replay.
* [Paired observations](results/paired.csv) distinguish the displayed proof, any valid proof, and exact recovery. [Raw profiles](profiles/) include every evidence ID and timing sample.
* [The pruning probe](atlas/README.md) executes selected upstream statements on controlled data. The original AtlasKV Table 3, Figure 4 and Table 11 remain unverified end to end.
