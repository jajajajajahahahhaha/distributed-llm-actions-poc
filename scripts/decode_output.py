"""
Decode the final shard's output into a human-readable summary and write
a job summary file for the aggregator workflow.
"""
import argparse
import json
import os
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--summary-out", required=True)
    args = ap.parse_args()

    data = np.load(args.input)
    logits = data["logits"]
    next_token = int(data["next_token"][0])

    # Byte-level decoding for the argmax token
    try:
        decoded = bytes([next_token]).decode("utf-8", errors="replace")
    except Exception:
        decoded = f"<0x{next_token:02x}>"

    summary = {
        "prompt": args.prompt,
        "next_token_id": next_token,
        "next_token_str": decoded,
        "logits_shape": list(logits.shape),
        "top5_ids": [int(i) for i in logits[-1].argsort()[-5:][::-1]],
    }

    os.makedirs(os.path.dirname(args.summary_out) or ".", exist_ok=True)
    with open(args.summary_out, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("=== Distributed inference result ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
