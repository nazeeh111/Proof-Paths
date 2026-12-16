"""Audit exact AtlasKV source slices. This does not run a trained model."""
import argparse
import hashlib
import json
import math
import platform
import shlex
import subprocess
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


COMMIT = "61e3abc1fb09fbfb426cfc847c4c26c5e94bcaeb"
MODEL = "src/atlaskv/models/llama3_model.py"
EVAL = "experiments/eval.py"
HASHES = {
    MODEL: "0807625be4a468e2e463e1d49e7a71b953181932f9c5e6f32b598fe7c7af05ce",
    EVAL: "a3b5667911bc9e10ee2e30196c4d24631abb260fd6fd894035ab3c4e0781362c",
}


def read(upstream):
    """Use committed blobs only. Never import the training or evaluator module."""
    def git(*args):
        return subprocess.check_output(["git", "-C", upstream, *args])

    if git("rev-parse", "HEAD").decode().strip() != COMMIT:
        raise ValueError("Expected AtlasKV revision " + COMMIT)

    def blob(path):
        data = git("show", COMMIT + ":" + path)
        if path in HASHES and hashlib.sha256(data).hexdigest() != HASHES[path]:
            raise ValueError("Unexpected source digest " + path)
        return data.decode()

    return blob


def extract(source, lo, hi):
    return textwrap.dedent("".join(source.splitlines(keepends=True)[lo - 1:hi]))


def scripts(blob):
    env = dict(argparse=argparse)
    exec(extract(blob(EVAL), 595, 671), env)
    parser = env["build_parser"]()
    examples = {}
    for suite, encoder, datasets in [
        ("acc", "allminilm", ["cc", "enron", "pes2o"]),
        ("mem", "bigoai", ["cc", "pes2o"]),
    ]:
        for dataset in datasets:
            script = f"test_{suite}/test_wiki_on_{dataset}_{encoder}.sh"
            tokens = shlex.split(blob("experiments/scripts/" + script).replace("\\\n", " "))
            assert tokens[:2] == ["python", "eval.py"]
            args = parser.parse_args(tokens[2:])
            args_on = parser.parse_args(tokens[2:] + ["--use_hierarchial_kv"])
            assert args.use_kg and not args.use_hierarchial_kv and args_on.use_hierarchial_kv
            examples[script] = {
                "use_kg": args.use_kg, "hierarchy": args.use_hierarchial_kv,
                "n": args.subset_size if suite == "acc" else args.kb_size,
                "samples": args.sample_size,
                "top_k_if_enabled": [args.root_top_k_kb, args.inter_top_k_kb, args.leaf_top_k_kb],
            }
    return examples


def kernels(source):
    """Compile only pinned evaluator branches, plus a two-index repair."""
    env = dict(np=np, torch=torch, math=math, nn=nn)
    exec(extract(source, 193, 218), env)
    forward = extract(source, 510, 581)
    corrected = forward.replace(
        "attn_weights_2_inter, inter_kb_indices,",
        "attn_weights_2_inter, inter_kb_indices[select_inter_local_key_idx],"
    ).replace("kb_values[:,:,top_idx,:]", "kb_values[:,:,select_leaf_local_key_idx[top_idx],:]")
    dense = extract(source, 583, 590)
    # Branch inputs are projected keys, values and queries in [batch, head, sequence, dim].
    signature = ("def step(self, kb_config, query_states_2, root_kb_keys, inter_kb_keys, "
                 "leaf_kb_keys, kb_values, root_kb_indices, inter_kb_indices, leaf_kb_indices, "
                 "root_c2id, inter_c2id, kb_scale_factor=100):\n")
    steps = {}
    for name, body in [("published_code", forward), ("reindexed", corrected), ("flat", dense)]:
        body = "kb_keys = leaf_kb_keys\nkb_len = len(leaf_kb_indices)\n" + body
        body += extract(source, 619, 619) + extract(source, 667, 667) + "return locals()\n"
        exec(signature + textwrap.indent(body, "    "), env)
        steps[name] = env["step"]
    ops = type("Ops", (), {"head_dim": 1, "num_heads": 1, "prune_key": env["prune_key"]})()
    save = compile(extract(source, 635, 636), MODEL, "exec")
    return steps, ops, save


def fixture(n, roots, inter, seed):
    """Use unique positive scores, with maximum at gold and each of its ancestors."""
    gen = np.random.default_rng(seed)
    leaf_order = gen.permutation(n)
    gold = int(gen.integers(n))
    parent = np.arange(n) * inter // n
    ancestor = np.arange(inter) * roots // inter

    def children(p):
        out = {}
        for child, key in enumerate(p):
            out.setdefault(str(key), []).append(child)
        return out

    def rows(x):
        return torch.tensor(x, dtype=torch.float32).reshape(1, 1, -1, 1)

    def scores(size, winner):
        x = gen.permutation(size) / size
        x[winner] = 2.0
        return rows(x)

    args = (torch.ones((1, 1, 2, 1)), scores(roots, ancestor[parent[gold]]),
            scores(inter, parent[gold]), scores(n, gold)[:, :, leaf_order, :],
            rows(leaf_order), torch.arange(roots), torch.arange(inter), torch.tensor(leaf_order),
            children(ancestor), children(parent))
    return args, gold, leaf_order, parent


def inspect(result, save, gold, order, parent):
    p = result["attn_weights_2"]
    value_ids = result["select_leaf_kb_values"].flatten().numpy().astype(int)
    if "top_idx" in result:
        result.update(bsz=1, attn_weights=p, query_states=result["query_states_2"])
        exec(save, {"torch": torch}, result)
        attention = result["full_shape_attention_weights2"]
        local = result["select_leaf_local_key_idx"]
        full = local[list(result["top_idx"])]
        candidates = list(result["select_inter_kb_indices"])
        outside = len(set(parent[order[local]]) - set(candidates))
    else:
        attention = p
        full = np.arange(len(order))
        outside = 0
    key_ids = order[full]
    ranked = attention.sum((1, 2))[0].topk(5).indices.numpy()
    best = int(p.sum((1, 2))[0].argmax())
    assert int(order[ranked[0]]) == int(key_ids[best])
    return dict(gold=gold, key=int(key_ids[best]), value=int(value_ids[best]),
                key_hit1=int(order[ranked[0]] == gold), key_hit5=int(gold in order[ranked]),
                value_hit1=int(value_ids[best] == gold), selected=len(full),
                mispaired=int((key_ids != value_ids).sum()), outside_root=outside)

@torch.no_grad()
def measure(source):
    steps, ops, save = kernels(source)
    cfg = SimpleNamespace(root_top_k_kb=128, inter_top_k_kb=64, leaf_top_k_kb=16)
    totals, raw = [], []
    for n, roots, inter in [(10, 2, 4), (100, 5, 25), (1000, 10, 100),
                            (10000, 22, 484), (10000, 200, 800)]:
        trials = min(n, 50)
        group = {mode: [] for mode in steps}
        for i in range(-3, trials):
            args, gold, order, parent = fixture(n, roots, inter, 1607 + i)
            modes = list(steps)
            for mode in modes[i % 3:] + modes[:i % 3]:
                start = time.perf_counter_ns()
                result = steps[mode](ops, cfg, *args)
                elapsed = time.perf_counter_ns() - start
                row = inspect(result, save, gold, order, parent)
                if mode != "published_code":
                    assert row["mispaired"] == row["outside_root"] == 0
                    assert row["key_hit1"] == row["value_hit1"] == 1
                if i >= 0:
                    row.update(n=n, roots=roots, inter=inter, seed=1607+i, mode=mode, ns=elapsed)
                    group[mode].append(row)
                    raw.append(row)
                del result
        for mode, rows in group.items():
            summary = dict(n=n, roots=roots, inter=inter, mode=mode, trials=trials)
            for field in ["key_hit1", "key_hit5", "value_hit1", "selected", "mispaired", "outside_root"]:
                summary[field] = sum(r[field] for r in rows)
            ns = [r["ns"] for r in rows]
            summary.update(cpu_us_p50=round(float(np.median(ns)) / 1000, 2),
                           cpu_us_p95=round(float(np.percentile(ns, 95)) / 1000, 2))
            if mode == "published_code":
                assert (summary["mispaired"] > 0) == (inter > 64)
                assert (summary["outside_root"] > 0) == (roots > 128)
            totals.append(summary)
    return totals, raw


def accounting():
    # Reported mean seconds from v2 Table 11. The byte counts below are derived.
    sizes = [10, 100, 1000, 10000]
    t11_delta = [round(a - b, 2) for a, b in zip([4.10, 4.02, 4.44, 6.21],
                                                [1.00, 1.98, 2.11, 2.09])]
    assert t11_delta == [3.1, 2.04, 2.33, 4.12]
    return {
        "table11_recomputed_delta_s_from_published_means": dict(zip(sizes, t11_delta)),
        "analytic_payload_bytes": {
            10**i: {"bf16_projected_leaf_kv": 10**i * 2 * 4096 * 11 * 2,
                    "one_fp32_minilm_matrix": 10**i * 384 * 4,
                    "one_fp32_bigoai_matrix": 10**i * 3072 * 4}
            for i in range(10)
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to retain test assertions")
    torch.set_num_threads(1)
    blob = read(args.upstream)
    examples = scripts(blob)
    totals, raw = measure(blob(MODEL))
    data = dict(commit=COMMIT, hashes=HASHES, platform=platform.platform(),
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                cuda_available=torch.cuda.is_available(), threads=torch.get_num_threads(),
                scripts=examples, controlled_cpu=totals, **accounting())
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "audit.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.output / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
