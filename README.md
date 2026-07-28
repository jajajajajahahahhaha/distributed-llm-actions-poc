# distributed-llm-actions-poc

Chaining multiple free GitHub-hosted runners into a single logical
"large runner" that can execute a model **larger than any one runner
could hold** — using nothing but the plumbing GitHub Actions already
gives you (Artifacts, Cache, `workflow_run`, and matrix jobs).

> ⚠️ **Honest scope.** A single free GitHub runner has 16 GB RAM, 4 CPU
> cores, no GPU, 6 h timeout and no shared network with other runners.
> That is not enough to serve a real 8B+ LLM at useful speed. What this
> repo demonstrates is the **coordination pattern**: how you cut a model
> into pipeline shards and move activations from runner to runner with
> zero shared infrastructure. The math here uses a toy transformer so
> the pattern runs end-to-end in seconds; drop in real weights (with
> matching shard shapes) and the same pipeline runs unchanged.

## Architecture

```
repository_dispatch / workflow_dispatch
              │
              ▼
┌──────────────────────────────┐
│ 01-orchestrator.yml          │
│  • tokenize prompt           │
│  • publish run context       │
│  • upload shard-0 input      │  ── artifact ──►
└──────────────────────────────┘

              │ workflow_run trigger
              ▼
┌──────────────────────────────┐
│ 02-shard-workers.yml         │
│                              │
│  init-weights (matrix 0..3)  │  ── fan-out, cached ──►
│         │                    │
│         ▼                    │
│  shard-0 → shard-1 →         │  ── artifact hand-off each hop ──►
│  shard-2 → shard-3           │
└──────────────────────────────┘

              │ workflow_run trigger
              ▼
┌──────────────────────────────┐
│ 03-aggregator.yml            │
│  • decode logits             │
│  • publish summary artifact  │
│  • write job summary         │
└──────────────────────────────┘
```

### Why this covers *all four* job patterns you asked for

| Pattern       | Where it lives                                        |
|---------------|-------------------------------------------------------|
| Matrix        | `init-weights` job in `02-shard-workers.yml`          |
| Sequential    | `shard-0 → shard-1 → shard-2 → shard-3` via `needs:`  |
| Fan-out       | matrix init + parallel weight builds                  |
| Fan-in        | `03-aggregator.yml` consuming `final-output`          |

### Why it works with no shared network

Every runner is a fresh, isolated VM. Two runners in the same workflow
cannot open a socket to each other. So the state that needs to travel
between them is materialised as an **artifact** and re-downloaded on
the next runner. This is slower than shared memory, but it is the only
transport that works for GitHub-hosted runners without paying for
Larger Runners with a private network.

To go across workflows (`01 → 02 → 03`), we combine `workflow_run`
triggers with `download-artifact`'s `run-id` parameter so the child
workflow can reach back into the parent run's artifacts.

Weight shards are additionally cached with `actions/cache` keyed on the
model config hash, so a re-run doesn't rebuild them.

## How to run

1. Go to **Actions → 01 - Orchestrator → Run workflow**.
2. Enter a prompt (default: `hello world`).
3. Watch it kick off `02` and then `03` automatically.
4. Download the `inference-summary` artifact from workflow `03`.

Or trigger via `repository_dispatch`:

```bash
curl -X POST \
  -H "Authorization: token $GH_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/jajajajajahahahhaha/distributed-llm-actions-poc/dispatches \
  -d '{"event_type":"run-inference","client_payload":{"prompt":"hello world"}}'
```

## Local test

```bash
pip install numpy==2.1.0
python3 tests/test_end_to_end_local.py
```

Runs the whole pipeline in one process to sanity-check the math before
the workflows ever fire.

## Layout

```
model_config/model.json       # architecture + sharding manifest
scripts/init_weights.py       # per-shard weight generator (deterministic)
scripts/prepare_input.py      # prompt -> byte tokens
scripts/shard_forward.py      # forward pass for ONE shard
scripts/decode_output.py      # logits -> summary.json
tests/test_end_to_end_local.py
.github/workflows/00-lint.yml
.github/workflows/01-orchestrator.yml
.github/workflows/02-shard-workers.yml
.github/workflows/03-aggregator.yml
```
