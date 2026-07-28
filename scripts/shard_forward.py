"""
Forward pass for a single pipeline shard.

Contract:
  Input : activation tensor from previous shard (or token ids for shard 0)
  Output: activation tensor to be handed off to the next shard
          (or logits/argmax token for the last shard)

The whole point of this script is that it NEVER needs the full model —
only its own shard weights and the incoming activation. That's what makes
the "no shared network" story work: activations move via GitHub Artifacts.
"""
import argparse
import json
import os
import numpy as np


def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def attention(x: np.ndarray, wq, wk, wv, wo, num_heads: int) -> np.ndarray:
    seq, hidden = x.shape
    head_dim = hidden // num_heads
    q = (x @ wq).reshape(seq, num_heads, head_dim).transpose(1, 0, 2)
    k = (x @ wk).reshape(seq, num_heads, head_dim).transpose(1, 0, 2)
    v = (x @ wv).reshape(seq, num_heads, head_dim).transpose(1, 0, 2)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(head_dim)
    # Causal mask
    mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
    scores = np.where(mask, -1e9, scores)
    attn = softmax(scores, axis=-1)
    out = (attn @ v).transpose(1, 0, 2).reshape(seq, hidden)
    return out @ wo


def transformer_block(x: np.ndarray, w: dict, prefix: str, num_heads: int) -> np.ndarray:
    h = layer_norm(x, w[f"{prefix}.ln1_g"], w[f"{prefix}.ln1_b"])
    x = x + attention(
        h,
        w[f"{prefix}.wq"], w[f"{prefix}.wk"],
        w[f"{prefix}.wv"], w[f"{prefix}.wo"],
        num_heads=num_heads,
    )
    h = layer_norm(x, w[f"{prefix}.ln2_g"], w[f"{prefix}.ln2_b"])
    ffn = gelu(h @ w[f"{prefix}.w1"]) @ w[f"{prefix}.w2"]
    return x + ffn


def run_shard(cfg: dict, shard_id: int, weights: dict, incoming: np.ndarray) -> dict:
    arch = cfg["architecture"]
    num_shards = cfg["sharding"]["num_shards"]
    layers_per_shard = cfg["sharding"]["layers_per_shard"]
    num_heads = arch["num_heads"]

    is_first = shard_id == 0
    is_last = shard_id == num_shards - 1

    if is_first:
        # Incoming is int token ids
        token_ids = incoming.astype(np.int64)
        seq_len = token_ids.shape[0]
        x = weights["embed"][token_ids] + weights["pos_embed"][:seq_len]
    else:
        x = incoming.astype(np.float32)

    for local_layer in range(layers_per_shard):
        x = transformer_block(x, weights, f"layer_{local_layer}", num_heads)

    if not is_last:
        return {"kind": "activation", "tensor": x}

    x = layer_norm(x, weights["final_ln_g"], weights["final_ln_b"])
    logits = x @ weights["lm_head"]
    next_token = int(logits[-1].argmax())
    return {
        "kind": "logits",
        "logits": logits,
        "next_token": next_token,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="model_config/model.json")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input", required=True, help=".npz with either 'token_ids' or 'activation'")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = json.load(fh)

    weights = dict(np.load(args.weights))
    incoming_npz = np.load(args.input)

    if args.shard_id == 0:
        if "token_ids" not in incoming_npz:
            raise SystemExit("shard 0 expects an input with a 'token_ids' array")
        incoming = incoming_npz["token_ids"]
    else:
        if "activation" not in incoming_npz:
            raise SystemExit(
                f"shard {args.shard_id} expects an 'activation' array from the previous shard"
            )
        incoming = incoming_npz["activation"]

    result = run_shard(cfg, args.shard_id, weights, incoming)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    if result["kind"] == "activation":
        np.savez(args.output, activation=result["tensor"])
        print(f"[shard {args.shard_id}] -> activation shape={result['tensor'].shape}")
    else:
        np.savez(
            args.output,
            logits=result["logits"],
            next_token=np.array([result["next_token"]], dtype=np.int64),
        )
        print(
            f"[shard {args.shard_id}] FINAL logits shape={result['logits'].shape} "
            f"next_token={result['next_token']}"
        )


if __name__ == "__main__":
    main()
