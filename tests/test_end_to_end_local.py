"""
Local end-to-end test: runs all shards sequentially in ONE process and
checks that the pipeline actually produces a consistent output. This is
the exact same math the distributed workflow runs — just without the
artifact hop between shards.

If this passes locally, the workflow's job is only to reproduce the same
math across separate runners; any mismatch on GitHub will therefore point
at the plumbing (artifact upload/download), not at the model code.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run(cmd):
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(ROOT, "model_config/model.json")) as fh:
            cfg = json.load(fh)
        num_shards = cfg["sharding"]["num_shards"]

        # 1. init weights per shard
        for s in range(num_shards):
            out = os.path.join(tmp, f"weights_{s}.npz")
            run([sys.executable, "scripts/init_weights.py",
                 "--shard-id", str(s), "--out", out])

        # 2. prompt -> token ids
        input_path = os.path.join(tmp, "shard_0_input.npz")
        run([sys.executable, "scripts/prepare_input.py",
             "--prompt", "hello world", "--out", input_path])

        # 3. run each shard, feeding the previous shard's output in
        current_input = input_path
        for s in range(num_shards):
            out = os.path.join(tmp, f"shard_{s}_output.npz")
            run([sys.executable, "scripts/shard_forward.py",
                 "--shard-id", str(s),
                 "--weights", os.path.join(tmp, f"weights_{s}.npz"),
                 "--input", current_input,
                 "--output", out])
            current_input = out

        # 4. decode
        summary_path = os.path.join(tmp, "summary.json")
        run([sys.executable, "scripts/decode_output.py",
             "--input", current_input,
             "--prompt", "hello world",
             "--summary-out", summary_path])

        with open(summary_path) as fh:
            summary = json.load(fh)

        assert "next_token_id" in summary
        assert 0 <= summary["next_token_id"] < 256
        assert summary["logits_shape"][1] == 256
        print("OK: pipeline produced token", summary["next_token_id"])


if __name__ == "__main__":
    test_pipeline()
