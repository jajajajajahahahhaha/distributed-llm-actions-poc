"""
Initialize deterministic weights for every shard of the toy transformer.

Run once (or on cache miss). Each shard's weights are saved as a separate
.npz file so a runner can load ONLY its own shard — this is the whole point
of pipeline parallelism: no runner has to fit the full model.
"""
import argparse
import json
import os
import numpy as np


def build_shard_weights(cfg: dict, shard_id: int) -> dict:
    arch = cfg["architecture"]
    layers_per_shard = cfg["sharding"]["layers_per_shard"]
    hidden = arch["hidden_size"]
    heads = arch["num_heads"]
    head_dim = hidden // heads

    # Deterministic per-shard seed so different runners produce identical weights.
    rng = np.random.default_rng(cfg["runtime"]["seed"] + shard_id * 1000)

    weights = {}
    for local_layer in range(layers_per_shard):
        prefix = f"layer_{local_layer}"
        # Attention QKV + output
        weights[f"{prefix}.wq"] = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02
        weights[f"{prefix}.wk"] = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02
        weights[f"{prefix}.wv"] = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02
        weights[f"{prefix}.wo"] = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.02
        # FFN
        weights[f"{prefix}.w1"] = rng.standard_normal((hidden, hidden * 4)).astype(np.float32) * 0.02
        weights[f"{prefix}.w2"] = rng.standard_normal((hidden * 4, hidden)).astype(np.float32) * 0.02
        # LayerNorm
        weights[f"{prefix}.ln1_g"] = np.ones(hidden, dtype=np.float32)
        weights[f"{prefix}.ln1_b"] = np.zeros(hidden, dtype=np.float32)
        weights[f"{prefix}.ln2_g"] = np.ones(hidden, dtype=np.float32)
        weights[f"{prefix}.ln2_b"] = np.zeros(hidden, dtype=np.float32)

    # Shard 0 also owns the embedding table; the last shard owns the LM head.
    if shard_id == 0:
        weights["embed"] = rng.standard_normal(
            (arch["vocab_size"], hidden)
        ).astype(np.float32) * 0.02
        weights["pos_embed"] = rng.standard_normal(
            (arch["max_seq_len"], hidden)
        ).astype(np.float32) * 0.02

    if shard_id == cfg["sharding"]["num_shards"] - 1:
        weights["final_ln_g"] = np.ones(hidden, dtype=np.float32)
        weights["final_ln_b"] = np.zeros(hidden, dtype=np.float32)
        weights["lm_head"] = rng.standard_normal(
            (hidden, arch["vocab_size"])
        ).astype(np.float32) * 0.02

    return weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="model_config/model.json")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = json.load(fh)

    w = build_shard_weights(cfg, args.shard_id)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, **w)

    total_bytes = sum(v.nbytes for v in w.values())
    print(
        f"[init_weights] shard={args.shard_id} "
        f"tensors={len(w)} bytes={total_bytes} out={args.out}"
    )


if __name__ == "__main__":
    main()
