# DeepSeek V4.1 Flash 1017: spark-ds41f, four Sparks

Serve the original checkpoint with [Christopher Owen's spark-ds41f](https://github.com/christopherowen/spark-ds41f) candidate-54 TileLang/vLLM build.
This recipe adds two reasoning-recovery fixes to that build.

| Item | Pinned value |
| --- | --- |
| Source revision | `ed033551831fb4e8e1031647b4cd2f475f0208e5` (tag `candidate-54`) |
| Checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Checkpoint revision | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Build profile | `experiments/2026-10-26-spark-ds41f-candidate/candidate-54/tp4-switched.json` |
| Base image | `spark-ds41f:candidate-54`, vLLM tree `ad2dc11f613f7ab5135648b695edc90762327459` |
| Serving image | `spark-ds41f:candidate-54-reasoning-20261112`, vLLM tree `c72fac0a3d0e605055e3d96a6c1250c5855a46a4` |
| Fix patch SHA-256 | `908e8fc3205f8e9f1c502b1be995630bd8db4083485a3c7e381a13a4a95962c8` |

Upstream marks candidate-54 as verified, not release-qualified.

## Runtime settings

| Setting | Value |
| --- | --- |
| Tensor parallelism | Four ranks |
| Engram storage | Disk |
| Context limit | 1M tokens |
| Concurrent sequences | 16 |
| Prefill budget | 16K tokens |
| KV memory per rank | 6 GiB |
| DSpark drafts | Five |
| Kernels | TileLang |
| Collectives | sparknet one-shot switched RoCE |

The KV pool holds about 5.90 full 1M contexts, not sixteen.

## Reasoning-recovery fixes

[`patches/reasoning-recovery.patch`](patches/reasoning-recovery.patch) changes three Python/JIT files and adds regression tests.
Native libraries come unchanged from the base image.

- Marker caches exclude the final history token, because sink rejection can replace it.
- Speculative verification reapplies thinking-budget processing after sink cutting.

## Build without downloading the checkpoint

```bash
./build-image.sh --prepare-only
./build-image.sh --build
```

Set `SPARK_DS41F_SOURCE` to reuse a checkout at the exact source revision.
The helper builds the base image, then applies the patch in [`patches/Dockerfile`](patches/Dockerfile).
It reuses an existing base image only when its vLLM tree label matches.
The helper rejects changed source checkouts and an existing serving tag.
Its generated node map contains example addresses.
Build and runtime data require node-local NVMe rather than NFS.

## Prepare a private deployment configuration

The public recipe requires a private fabric and storage overlay:

1. Mount the existing snapshot and its entire hub cache read-only.
2. Mount persistent node-local NVMe storage at `/cache`.
3. Render sparknet's `oneshot-switched` settings for your fabric.
   Set the HCA names, GIDs, subnets, control interfaces and rank addresses.
4. Read the origin authentication key from an existing private file.

`/cache` stores generated Engram rows and JIT caches.
The Engram directory name is specific to candidate-54; rows from other builds do not apply.

Each request permits 16 images across its whole message history.
Raising `--limit-mm-per-prompt` does not increase the encoder-token budget.

## Check host requirements

Upstream qualifies TP4 with 64-KiB pages and memory saver.
Stock 4-KiB pages remain unqualified.
Upstream specifies 5 GiB free during startup and 3 GiB while serving on each node.

## Validate and launch

```bash
sparkrun recipe validate deepseek-v4.1-flash-1017-spark-ds41f-tp4.yaml
sparkrun run /path/to/rendered.yaml --cluster YOUR_CLUSTER --port 8000 --dry-run
```

Readiness uses authenticated `/v1/models` access.
See [results and qualification limits](RESULTS.md) for measured coverage.

## Attribution and licensing

This recipe and build helper adapt Christopher Owen's frozen
[candidate-54 tp4-switched profile](https://github.com/christopherowen/spark-ds41f/blob/ed033551831fb4e8e1031647b4cd2f475f0208e5/experiments/2026-10-26-spark-ds41f-candidate/candidate-54/tp4-switched.json),
which extends the 1107 cluster configuration.

The adaptations use **Apache-2.0**, not the repository's default Unlicense.
See [LICENSE](LICENSE) and [NOTICE](NOTICE).
The [source map](https://github.com/christopherowen/spark-ds41f/blob/ed033551831fb4e8e1031647b4cd2f475f0208e5/docs/upstreams.md) credits vLLM/Local Inference Lab, TileLang, TileKernels, sparknet, NCCL, and CUTLASS.
Components and model weights retain their own licenses.
This repository does not distribute weights or images.
