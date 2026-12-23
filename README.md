# DeepSeek-V4.1-Flash-1017 on 4×H200: throughput work

Goal: **≥ 8,000 output tok/s** from one 4×H200 node for many concurrent users, with prefix caching and multimodal input kept. That should be 2× or more over the stock vLLM recipe.

- **Plan and reasoning:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Hardware notes:** [`docs/H200.md`](docs/H200.md)

## Layout

| Path | What |
|---|---|
| `third_party/{vllm,sglang,flashinfer,DeepInfer}` | Upstream sources pinned as submodules (read-only reference; serving uses the Docker images) |
| `h200opt/` | vLLM plugin: native FP8 DeepGEMM path for V4.1's MXFP8 dense layers on SM90, plus opt-in SM90 threshold knobs. CPU tests in `h200opt/tests`, GPU tests in `h200opt/tests/gpu` |
| `h200/` | Everything around the engine, written in [Blood](https://github.com/vincentkoc/blood-anything) and built into one static program, `bin/h200`. Tests: `cd h200 && blood test` |
| `docker/` | `Dockerfile.vllm` (official vLLM image + plugin), `Dockerfile.sglang` |

`h200 <command>`:

| Command | What |
|---|---|
| `launch vllm\|sglang <profile>` | Starts a profile. vLLM: baselines (`baseline`, `baseline-spec`, `tp4-tuned`, `tp4-tuned-spec`) and the ladder `dep4` → `dep4-mega` → `dep4-mega-spec` → `max` / `max-nospec`. SGLang: `baseline`, `dpa4`, `dpa4-nospec`, `dpa4-hicache` |
| `router` | Prefix-affinity router for DP4: pins each conversation to one DP rank so its prefix cache is reused |
| `docker build\|up\|logs\|down` | Builds and runs the serving containers |
| `check-usage` | Checks that a running server reports token counts and prefix-cache hits for each request |
| `sweep` | Load generator (`vllm bench serve` and vLLM's multi-turn benchmark, the same client for every engine). `h200 scenarios` lists what it runs |
| `summarize` | Per-run tables, A-vs-B speedup tables, per-run prefix-cache hit rate and DSpark acceptance |
| `quality-gate` | Greedy-logprob agreement vs a reference profile + GSM8K accuracy; fails the profile on a regression |
| `ladder` | Runs profiles back to back (start → wait → check → bench → stop) and writes comparisons. `h200 ladder-help` explains its settings |
| `check-node` | Node inventory: GPUs, NVLink topology, driver, host RAM, Python env |
| `reblock-report` | CPU-only check of the FP8 weight re-blocking error on the real checkpoint (weights only; output quality is `quality-gate`'s job) |

`h200opt/` stays in Python: vLLM imports it into its own process, where it subclasses vLLM's classes and hands PyTorch GPU tensors to CUDA kernels.

## Quickstart (on the H200 node)

```bash
git clone --recurse-submodules <this repo> && cd Deepseek-h200-inference-   # submodules are optional for serving

# 1. Weights (~510 GB) and a realistic prompt set
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir /data/DeepSeek-V4.1-Flash-1017
huggingface-cli download anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json \
    --repo-type dataset --local-dir /data/sharegpt
export MODEL_DIR=/data/DeepSeek-V4.1-Flash-1017
export SHAREGPT_PATH=/data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json

# 2. Build bin/h200 (needs the Blood 0.0.19 compiler and musl-dev), then the image (official vLLM + h200opt)
(cd h200 && blood build --release --target x86_64-unknown-linux-musl h200.main -o ../bin/h200)
export PATH=$PWD/bin:$PATH
h200 check-node > results/node_info.txt 2>&1
h200 docker build vllm

# 3. Pre-flight checks (minutes)
h200 reblock-report $MODEL_DIR --out results/reblock.csv                             # CPU only
docker run --rm --gpus '"device=0"' --entrypoint python3 -v $PWD/h200opt:/src h200/vllm:latest \
    -m pytest -q /src/tests/gpu -s                                                   # 1 GPU

# 4. The ladder (~1 h per profile incl. weight load; quality gate + benchmarks per profile)
h200 ladder                                # LADDER=core: 3 baselines -> dep4-mega-spec -> max -> max-nospec
LADDER=extended h200 ladder                # full per-lever attribution + SGLang cross-check
h200 ladder vllm:tp4-tuned-spec 'vllm:max-nospec;NODE_SEQS=4096'   # ad hoc, ';KEY=VAL' overrides
```

Serve a single profile by hand:

```bash
MODEL_DIR=/data/DeepSeek-V4.1-Flash-1017 h200 docker up vllm max       # OpenAI API on :8000
h200 docker logs vllm
h200 check-usage                                                       # cached tokens reported?
h200 sweep my-test sharegpt mm                                         # needs vllm on the host,
                                                                       # or run it inside the image
```

Useful knobs (env vars, passed through by `h200 docker up`; `h200 profiles` lists them all):
- `NODE_SEQS`: concurrent sequences for the whole node (default 1024; DP profiles split it over 4 ranks)
- `MAX_MODEL_LEN` (default 131072)
- `SPEC_K` (default 5)
- `SPEC_SCHEDULE`: drafts per batch-size range, e.g. `'[[1,64,5],[65,192,3],[193,1024,1]]'`
- `ADAPTIVE=0`: disable adaptive verification
- `INDEXER_BF16=1`, `EPLB=1`, `TEXT_ONLY=1`
- `H200OPT_MXFP8_EXCLUDE`: regex of dense layers kept BF16 under `max` (default `indexer|compressor`)
- `REQUEST_DETAILS=0`: stop reporting prefix-cache hits per request (below)
- `EXTRA_ARGS`: appended to the server command. Quotes work as in a shell; `$variables` are not expanded
- `PASS_ENV="H200OPT_SM90_MHC_MAX_TOKENS ..."`: forward plugin env vars

### What each response reports

Every profile reports prefix-cache hits per request. A response has:

| Field | vLLM | SGLang |
|---|---|---|
| `prompt_tokens`, `completion_tokens`, `total_tokens` | yes | yes |
| `prompt_tokens_details.cached_tokens`: prompt tokens served from the prefix cache | yes | yes |
| `prompt_tokens_details.created_cache_tokens`: prompt tokens added to it | Rust frontend, newer than 0.32.0 | no |
| `metrics`, beside `usage`: TTFT, queue and generation time, tokens per second | with `REQUEST_METRICS=1` | no |

A **streamed** response has them in its last chunk, and only when the request sets `"stream_options": {"include_usage": true}`. `FORCE_USAGE=1` makes vLLM send usage without it, on every chunk. vLLM 0.32.0 starts with `REQUEST_METRICS=1` or `FORCE_USAGE=1` only when `VLLM_USE_RUST_FRONTEND=0`; the pinned commit and 0.35.0 have no such limit. `h200 check-usage` checks the token and cache counts of a running server.

## What to send back

Send everything under `results/`: `node_info.txt`, `reblock.csv`, the GPU test output, each `results/<label>/summary.md`, `results/compare_*.md`, `results/quality-*.txt`, `results/usage-*.txt`, and `results/server-*.log` for any profile that failed to start.

The first version of this plan was reviewed independently; what it caught and what changed is in `docs/ARCHITECTURE.md` §9.
