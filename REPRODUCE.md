# Reproducing the measurements

Use Python 3.12 with SQLite FTS5 from the repository root. The recorded environment was CPython 3.12.13, SQLite 3.53.1 on macOS arm64. Timings are observations on a heavily contended machine, with other jobs including neural inference running concurrently. Treat tail times and memory high-water marks accordingly.

## Offline replay

```sh
python3 -m unittest discover -s tests -v
python3 proof.py --graph air --id 5 | python3 verify.py
python3 proof.py --graph cities --id 4 | python3 verify.py
python3 proof.py --graph s1000 --id 7 | python3 verify.py
python3 score.py
python3 analyze.py
```

Use normal Python assertions. The verifier imports no application code. It reconstructs the relevant portion of the projection, checks continuity and live IDs against every edit, accepts any valid path to the endpoint and tests the switch flag against actual loss of the last displayed path. The question verifier checks the logged question. Optional custom questions use the same grammar and can be inspected directly without piping to the logged-question verifier.

The checked-in model traces permit exact decision replay without distributing weights. Scoring recomputes all gold sets and metrics, confirming the same scale supports. It rechecks the reader's evidence sufficiency by running the executor on the exact subset exposed to the model. Results contain one row per test event and method, indexed by graph, question ID and version. The same question may span versions. Neighboring questions may share a boundary version. The scale sizes reuse the same questions.

## Rerun the benchmark and figure

Use a disposable checkout for fresh timing measurements. These commands replace the measured profiles and derived files there.

```sh
python3 prepare.py
python3 bench.py --refresh
python3 crossover.py
python3 score.py
python3 analyze.py
```

For a small run use `python3 bench.py s1000 --method view --refresh`. Without `--refresh`, existing profiles are reused. The unfiltered FTS5 run at one million rows can take considerable time. Each method runs in its own interpreter. The filtered text run at one million used the same FTS process after smaller graphs, so its RSS is a cumulative high-water mark. Input generation and decompression are charged to index builds. No cache flush or GPU measurement is implied. See [the source notes](data/README.md) for reconstructing the compressed projections.

The methods are `view` for maintained paths, `walk` for adjacency expansion, `epoch` for a result cache cleared at every batch, `reuse` for the deliberately unsafe cache control, `sql` for compiled indexed self-joins, `filter` for subject BM25 with relation filtering and `text` for subject-plus-relation BM25. All use the same natural-language decision and canonical relation sequences. The compiled plan is asserted equal to the oracle before timing access. `raw_oracle_ok` reports the raw model plan executed with complete access, independently of the row's serving method.

Each profile stores cold construction and final rebuild durations, peak RSS in bytes, mismatch IDs, development budgets for text, and per-event tuples. The first access of each plan is cold, each first read after an edit is post-edit, and the next five are warm. We separately record parsing, editing, and their specified combinations. `visible` adds edit and first access, excluding parsing. `request` adds template parsing and first access, excluding edits. No graph method generates tokens. Neural latency is elapsed wall time from submitting a prompt through receiving its one constrained token, including pipe overhead and excluding weight load. Per-call clocks use nanoseconds. Summary columns use the units in their headers, sample medians and nearest-rank p95. Process RSS is sampled before and after rebuilding. OS residency can understate total allocated storage.

Each graph has 144 test states, 120 answerable, 24 surviving deletions and 48 unchanged-gold transitions. `proof` checks the displayed first path, `any_valid` gives credit for any matching witness, `complete` checks the full set including empty states, `invalid_proof` detects extra invalid paths, and `stale` checks prior endpoints absent at this version. `flip` counts answer changes across stable gold sets. Missing or mismatched events fail scoring. All non-reuse runs passed final rebuild checks. Unchecked reuse failed all 28 checks per graph.

The crossover workload rotates method order per step. Each batch includes one edit and the requested reads, returning immutable results. Figure 1 is generated as TeX from `profiles/crossover.jsonl` by `analyze.py`. Paired differences and within-run resampling intervals are in `results/sensitivity.csv`. Rebuilding the figure from new timings leaves the manuscript's historical prose unchanged.

## Frozen reader and planner

Use a separately obtained Qwen3-0.6B GGUF, SHA-256 `7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa` (Ollama qwen3:0.6b model layer). Set `WEIGHT` to that file. The runner requires that exact digest. The tested llama.cpp revision is pinned below. Build in an ignored directory with CMake and a C++17 compiler.

```sh
mkdir -p local
git clone https://github.com/ggml-org/llama.cpp.git local/llama
git -C local/llama checkout --detach 1579b02545274244eb159d204218d8dfab37baf0
cmake -S local/llama -B local/build -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build local/build --target llama -j 4
sh model/build.sh local/llama local/build/bin
python3 proof.py --weight "$WEIGHT"
python3 -m model.plan "$WEIGHT"
python3 paraphrase.py "$WEIGHT"
python3 reader.py "$WEIGHT"
```

The reader resumes by prompt string. For fresh measurements in a disposable checkout, first move `profiles/reader.jsonl` to an unused backup under `local/`. Use the original profiles to reproduce exactly. Quantization, compiler, CPU and runtime changes can alter logits. Both readers see the two possible answers across the six-state stream plus unknown. Using future candidates makes this a diagnostic with answer leakage. It is excluded from the main accuracy comparison. Answer choices are sorted. Every distinct prompt has its own recorded logits and first-token time.

The [AtlasKV procedure](atlas/README.md) is independent and has additional dependencies. It does not require the Qwen weights.

## Paper

Run `python3 paper/bundle.py` to repack the source. The source archive contains only `main.tex` and `cost.tex`. From the root, compile the bundled files with Tectonic or run pdfLaTeX twice in the extracted directory.

```sh
mkdir -p local/paper
tar -xzf paper/source.tar.gz -C local/paper
tectonic --keep-logs local/paper/main.tex
pdftoppm -png -scale-to 1200 local/paper/main.pdf local/paper/page
```

The title page intentionally omits author identity and affiliations. The archive contains no credentials, model weights, private sources or validation caches.
