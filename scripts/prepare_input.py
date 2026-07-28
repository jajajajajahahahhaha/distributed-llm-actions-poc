"""
Turn a raw text prompt into token ids (byte-level, 0..255) and save them
as the input for shard 0.
"""
import argparse
import json
import os
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="model_config/model.json")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = json.load(fh)
    max_seq = cfg["architecture"]["max_seq_len"]

    raw = args.prompt.encode("utf-8")[:max_seq]
    if len(raw) == 0:
        raw = b"?"
    token_ids = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, token_ids=token_ids)
    print(f"[prepare_input] tokens={len(token_ids)} out={args.out}")


if __name__ == "__main__":
    main()
