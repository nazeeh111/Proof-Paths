# What survives hierarchical pruning?

We ran selected code from [AtlasKV revision 61e3abc](https://github.com/HKUST-KnowComp/AtlasKV/tree/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb) against controlled inputs on CPU. All three end-to-end targets remain **unverified**. The checkout includes no model checkpoints, evaluation triples, embeddings or cluster maps. The [evaluator](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/experiments/eval.py#L154-L188) requests CUDA. This host reported `torch.cuda.is_available() == False`. The [upstream README](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/README.md) links external artifacts. Their accessibility and match to the original runs remain unverified.

## Run the audit

From the repository root, use a fresh Python 3.12 environment and a separate upstream clone. No weights or credentials are needed.

```sh
python3.12 -m venv .venv-audit
.venv-audit/bin/python -m pip install numpy==2.3.5 torch==2.6.0
git clone https://github.com/HKUST-KnowComp/AtlasKV.git .atlas-upstream
git -C .atlas-upstream checkout --detach 61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb
.venv-audit/bin/python atlas/audit.py .atlas-upstream --output .audit-replay
```

The harness reads committed blobs, verifies both executable source hashes, and compiles selected lines. It runs the original command parser, pruning function, hierarchical and flat scoring branches, softmax, value product and attention scatter. It also runs a version with two corrected index expressions in memory. It omits learned projections, language attention and its mixing coefficient, decoding and the CUDA environment. The checkout is untouched. Compare [aggregate results](results/audit.json) and [per-trial traces](results/trials.jsonl) by shape, mode and seed. Tests assert the failure conditions and require alignment after repair. Timing fields will vary.

## Launch configuration

Every Wiki-trained MiniLM accuracy example (CC, Pes2o, Enron) and both Wiki-trained BigOAI memory examples (CC, Pes2o) parsed with `--use_kg` true and hierarchy **off**. The [parser](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/experiments/eval.py#L629-L667) uses the spelling `--use_hierarchial_kv`. Enabling that flag in our parser test selects defaults 128/64/16. These five shipped examples do not establish which commands produced the published results.

## Controlled measurements

The fixture assigns distinct scalar logits to each level and gives the target and both its ancestors the highest score. Each value is its leaf ID. We permute leaf storage identically for keys and values. Each probe uses one head, batch one, two identical query positions, float32 and one Torch thread. Seeds start at 1607 per shape. A small number of roots exercises the leaf gather independently. The last row forces pruning at the root as well. These are deliberately diagnostic trees, without trained semantics.

| Leaves | Roots / intermediate | Trials | Top key correct | Top key's value correct | Wrong pairs / selected | Intermediate IDs outside selected roots |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 2 / 4 | 10 | 10 | 10 | 0 / 100 | 0 |
| 100 | 5 / 25 | 50 | 50 | 50 | 0 / 800 | 0 |
| 1,000 | 10 / 100 | 50 | 50 | 0 | 799 / 800 | 0 |
| 10,000 | 22 / 484 | 50 | 50 | 0 | 800 / 800 | 0 |
| 10,000 | 200 / 800 | 50 | 2 | 0 | 800 / 800 | 1,170 |

The table describes the released hierarchical code. Top-five key counts equaled top-one counts. The flat branch and the reindexed branch recovered every planted winner and its associated value, with zero mispaired rows. These incidence rates apply only to these fixtures. They cannot estimate the impact on a trained model or the paper's numbers.

1. **Intermediate mapping.** The [score computation](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/src/atlaskv/models/llama3_model.py#L527-L541) selects a subset, then [prune_key](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/src/atlaskv/models/llama3_model.py#L193-L218) indexes the full intermediate ID vector with subset offsets. Pass `inter_kb_indices[select_inter_local_key_idx]` as the ID vector. This also fixes the branch that returns all supplied IDs if the budget covers the subset.
2. **Value mapping.** Keys and values [start in the same leaf order](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/src/atlaskv/utils/train_utils.py#L184-L193). The [leaf gather](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/src/atlaskv/models/llama3_model.py#L550-L565) indexes the full values with offsets into reduced keys. Use `select_leaf_local_key_idx[top_idx]` for values, as the [saved attention](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/src/atlaskv/models/llama3_model.py#L634-L637) already does. In the 1,000-leaf seed 1607 trace the top key is 214 and its value is 879. The corrected branch returns 214 for both.

## Crosswalk to the original experiments

* **[Table 3](https://arxiv.org/pdf/2510.17934v2#page=9)** measures post-softmax knowledge attention ranking at layer 15 using Llama-3.1-8B-Instruct and MiniLM. At 10,000 CC triples the authors report 40.0/54.5 percent top-1/top-5 with pruning and 61.8/81.8 without. Our CPU test isolates an indexing failure that a saved-key score can miss. To reproduce the table, vary `standard --subset_size` over 10, 100, 1000 and 10000, pin identical subset IDs, supply all three OOD datasets, trained Wiki and synthetic checkpoints, projections and cluster maps, and run the paired hierarchy flags. The [summary code](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/experiments/eval.py#L540-L578) sums heads and positions. The shipped 50-example default at batch one gives two-point increments above 50 examples, so values like 54.5 require further sampling or aggregation information.
* **[Figure 4](https://arxiv.org/pdf/2510.17934v2#page=8)** concerns GPU memory through one billion triples. The [generation evaluator](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/experiments/eval.py#L230-L278) resets peak statistics after packing and queries CUDA reserved bytes. The [generation sampler](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/experiments/eval.py#L340-L365) can sample with replacement. It caps items passed into the loop, including ICL prompt construction, at `sample_size`. Record distinct IDs and context size alongside nominal `--kb_size`. Check packing separately. The [encoder](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/src/atlaskv/kb_encoder.py#L140-L165) moves the input matrix to the device before batching projections. A dense float32 matrix of one billion rows by 3,072 columns alone requires 12.288 TB. Retaining both projected BF16 leaf matrices at [width 4,096, depth 32](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/blob/main/config.json) with [frequency 3](https://github.com/HKUST-KnowComp/AtlasKV/blob/61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb/experiments/eval.py#L411-L421) would require 180.224 TB on the host (2 matrices × 2 bytes × 4,096 × 11 × one billion). These conditional byte counts are arithmetic, independent of the authors' actual storage strategy. Neither number measures GPU inference memory.
* **[Table 11](https://arxiv.org/pdf/2510.17934v2#page=23)** reports mean inference seconds. Subtracting the paper's unpruned means from pruned means gives 3.10, 2.04, 2.33 and 4.12 seconds, matching its difference row. For a full rerun, fix generation length, prompt, sampling, transfer policy and cache state, and synchronize CUDA around generation. Our per-trial nanoseconds cover only the extracted CPU branches through the value product. We rotate execution order, discard three warm-ups per shape and exclude fixture creation, attention logging and validation. Shared-host timing was highly variable. These profiles offer no estimate of end-to-end speed or CPU–GPU transfer costs.
