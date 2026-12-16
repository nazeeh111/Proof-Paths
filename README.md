# Proof Paths

Follow a multi-hop answer through a graph edit. A frozen language model selects a relation sequence. The index maintains complete witnesses as facts change, including prefixes that currently lead nowhere.

```sh
python3 proof.py | python3 verify.py
python3 -m unittest discover -s tests
```

Python 3.12 with SQLite FTS5 suffices for replay. The verifier has its own snapshot interpreter. It rejects the obsolete route even when its endpoint still matches. [Inspect the example](results/example.jsonl).

At version 26 the airport question reaches Europe via evidence **70793 → 7843 → 47796**. After 7843 is retired, version 27 reaches Europe via **70794 → 38034 → 47796**. A replacement sends the proof to Asia. Removing that support yields an empty answer. Restoration uses fresh IDs.

The offline demo uses frozen Qwen3-0.6B template decisions recorded in [the model trace](profiles/plans.jsonl). Pass `--weight MODEL.gguf` after building the local runner for a live decision. The supported questions ask for a country or continent given a quoted region handle. Only four normalized phrasings are evaluated. Edits are counterfactual.

See the [data sources and transformations](data/README.md) and the [AtlasKV code audit](atlas/README.md). The audit uses controlled CPU probes. End-to-end reproduction of the original GPU experiments remains open.
