# qwen4-35b-a3b-q4f: llama.cpp engine for Qwen4-35B-A3B Uncensored (Abliterated) Q4F

> **Uncensored / abliterated model.** The model this engine serves is a refusal-removed Qwen4-35B-A3B: it answers
> without the stock refusal guardrails of the original Qwen model (abliteration done upstream by
> [`SC117`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF); we did not re-measure refusal rates).

This repository is the inference engine used to build, measure and serve
**Qwen4-35B-A3B-Q4F-Abliterated-GGUF**, an uncensored (abliterated) GGUF tensor assembly of Qwen4-35B-A3B:

- Model: https://huggingface.co/Tvene88/Qwen4-35B-A3B-Q4F-Abliterated-GGUF

It is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, the ggml authors), based on upstream
commit `79bce0c` ("tests : enable Gemma 4 in test-llama-archs (#31401)", 2026-10-31). The tree here is the
source of the frozen, verified engine build (fork commit `48bc0ec`, branch `mtp-fixes`) exported as one snapshot, with
the local build scripts replaced by [BUILD.md](BUILD.md). The upstream llama.cpp README is kept as
[README-llama.cpp.md](README-llama.cpp.md); the upstream [LICENSE](LICENSE) and every third-party licence in
the tree are unchanged. See [NOTICE](NOTICE).

Unpatched upstream llama.cpp at `79bce0c` already has the `qwen4exp` architecture. Whether it loads and runs
Q4F well has not been tested; this fork is the engine the model was measured on.

## What the fork changes

Range `79bce0c..48bc0ec`: 66 files, about +6,900 / -400 lines. (Fork commit hashes such as `48bc0ec` name commits of
the development branch; this repository holds one snapshot of it, so they cannot be checked out here.)

### qwen4exp (Qwen4-35B-A3B) support

- `src/models/qwen4exp.cpp`: the k-pool (pooled indexer key) inputs stay allocated for the MTP draft probe; a
  **store-only MTP draft graph**: a draft ubatch without output rows builds only the cache writes of the MTP
  block (input projection, attention hc mixer, raw indexer key write, pooled key refresh, K and V writes) instead
  of the full block whose result was thrown away. `LLAMA_MTP_STORE_ONLY=0` restores the full block.
- `src/llama-context.cpp`: the store-only graph is reserved at the draft ubatch size; `set_input_kpool` can run
  without the selection inputs (a graph that only re-pools).
- Optional loop overlays (`src/qfn-loop.*`, `convert_qwen4_loop_to_gguf.py`, `convert_qfn_loop_to_gguf.py`):
  load an auxiliary GGUF overlay with `LLAMA_QFN_LOOP_GGUF=<file>` that runs the core layers more than once.
  Only overlays whose source digest, depth and overlay digest match a pinned set are accepted. **The Q4F
  release does not use a loop overlay** (one pass, the plain model).

### MTP and k-pool fixes (speculative decoding at long context)

All of these are output-neutral: they produce the same tensors as the code they replace, and each one has an
opt-in self-check (below).

- `llama_kv_cache::seq_rm` of one sequence walks that sequence's position set instead of every cell.
- `llama_memory_hybrid_idx`: a tail `seq_rm` truncates the pool layout in place instead of marking the sequence
  stale (no full rebuild on every speculative step); the pool state is kept across batches; the pool lists of
  the k-pool inputs are kept per sequence across decode calls (O(new pools) instead of O(all pools) per call);
  a pool mask of 4 MiB or more is cleared with one `memset`.
- `llama_memory_i::seq_rm_tail_is_noop()` (recurrent and hybrid-idx memories): the server skips the end-of-step
  `seq_rm` only when the caches confirm it changes nothing.
- The server no longer copies the prompt for drafters that do not read it (the MTP drafter).
- The MTP drafter's carried hidden rows are tied to their positions (`common/speculative.cpp`). The first draft
  cell of a batch used to pair with the last target row of the previous call, whatever position it came from, so
  after a fresh start or a prompt-cache cut it depended on the previous request. The drafter now keeps the pending
  row and the row before it together with their positions, uses a zero row when neither belongs to the batch start,
  saves both rows in slot files and context checkpoints, and forgets them on a slot restore. A resume from a
  checkpoint (which re-decodes the checkpoint's last position) now gives the same draft cells as an uninterrupted run.
- Opt-in Windows large pages for big host buffers (`GGML_LARGE_PAGES=1`, or `=2` for pinned buffers only; needs
  the "Lock pages in memory" right), pinned with `cudaHostRegister` up to `GGML_CUDA_PIN_MAX_MIB` (default 40960).
- `--override-tensor` accepts device host buffer types, e.g. `-ot per_layer_token_embd=CUDA_Host`.
- `LLAMA_PREFETCH_THREADS=N` / `LLAMA_PREFETCH_TOUCH=1`: opt-in split of the PLE row prefetch over threads.

### Deterministic CUDA top-k

`ggml/src/ggml-cuda/top-k.cu`: the radix gather used to place every pick with an `atomicAdd`, so when more keys
equal the k-th largest value than there are slots left, the warp schedule decided which ones were kept. The
sparse-attention indexer hits this in prefill (many pools score exactly 0.0, top-k 512 over more than 512
pools): identical requests attended different cells from about token 2051 on. Now each block of a row owns a
contiguous column range, a count pass plus an exclusive scan gives every pick its slot, and ties at the cut go
to the lowest columns. A row without a tie at the cut keeps the same set as before. CUB `DeviceTopK` (not
deterministic) is only used when built with `GGML_CUDA_TOP_K_NONDETERMINISTIC`. `test-backend-ops` gains
indexer shapes with ties.

### Verification and timing switches (all off by default)

| Variable | Effect |
|---|---|
| `LLAMA_KPOOL_VERIFY=1` | Compares every shortcut above with the general path it replaces (seq_rm cells, truncated layouts, kept pool lists, k-pool inputs byte for byte, skipped seq_rm, top-k run twice) and aborts on the first difference. |
| `LLAMA_KPOOL_VERIFY_INJECT=1..5` | With `LLAMA_KPOOL_VERIFY`: injects one fault per checked shortcut, to prove the checks fire. |
| `LLAMA_KPOOL_GEN_SEED=<n>` | First value of the kept state's generation counter (reaches the wrap branch). |
| `LLAMA_MTP_STORE_ONLY_VERIFY=1` | After a store-only ubatch, reruns the full MTP block on it and compares the cache rows byte for byte. |
| `LLAMA_SPEC_TIMING=1` | Per-request host timing of the speculative path and of every graph input, plus `coverage:` path counters. |

### Server: optional chip hook

`tools/server/server-chip.*` and the `--chip*` options add an opt-in client for an external tool service
("chip sidecar") that answers named tool calls inside the same turn. It is **off by default** (`--chip off`),
talks only to the URL given with `--chip-url` (default `http://127.0.0.1:8097`), and the service itself is not
part of this repository. Without `--chip on` the server behaves as upstream.

## Building

See [BUILD.md](BUILD.md) for Windows (CUDA) and Linux (CUDA or CPU).

## Running Q4F

Download both shards of the model, then point the server at shard 1 (shard 2 is found automatically):

```sh
llama-server -m Q4F-00001-of-00002.gguf --jinja -ngl 999 -ot per_layer_token_embd=CUDA_Host -nr -lm none \
  -fa on -c 524288 -ctk q4_0 -ctv q4_0 -np 1 -kvu -ub 1024 -b 2048 -t 8 \
  -cram 32768 -ctxcp 64 --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 \
  --host 127.0.0.1 --port 8080
```

with the environment variable `GGML_CUDA_FA_SPARSE_QUANT=1` (sparse attention converts only the gathered rows of
the quantized K/V per decode step). This is one GPU with a 524,288-token window and no MTP draft. Lower `-c` if you
have less VRAM. The model is text-only (no mmproj).

**With the MTP draft head (recommended when the card has the room).** Add

```sh
  --spec-type draft-mtp --spec-draft-n-max 2 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 256
```

This loads block 40 of the model as a drafter with its own q4_0 cache. It needs about 2.1 GiB more VRAM. On a 32 GB
card with nothing else on it, at least 1,994 MiB stayed free with the draft at every depth up to 510K tokens. Our
own deployment runs the draft with about 1.2 GiB free, because another GPU process shares the card. That is below
the 2 GiB margin we normally keep, and we accepted it on purpose. If you need the room, leave the draft off; the
output quality is the same within the limits below.

## Measured on this build (RTX 5090 32 GB, one request, 1,100 generated tokens, 3 rounds, means)

Decode tokens/s after the given number of cached tokens; greedy / live sampling (temperature 0.6, top-p 0.95,
top-k 20). "Previous" is the earlier engine build the model card's first numbers were taken with.

| depth | previous, no draft | this build, no draft | this build, MTP draft | draft acceptance |
|---:|---:|---:|---:|---:|
| 25K | 162.6 / 163.0 | 170.5 / 170.5 | 228.0 / 217.7 | 74 % / 69 % |
| 64K | 156.3 / 156.4 | 164.8 / 164.6 | 219.3* / 195.6 | 74 % / 60 % |
| 128K | 145.3 / 145.2 | 155.3 / 154.9 | 213.8* / 197.2 | 76 % / 65 % |
| 256K | 126.3 / 128.1 | 138.5 / 138.5 | 187.6 / 175.3 | 70 % / 62 % |
| 384K | 114.8 / 115.5 | 126.1 / 126.4 | 183.2 / 145.0 | 78 % / 50 % |
| 510K | 104.8 / 104.4 | 115.6 / 115.6 | 149.6 / 144.6 | 62 % / 58 % |

\* two clean rounds (the third was rejected by the quiet-machine rule). The draft column was measured on plain text
without the optional chip hook. Prefill is 17-26 % slower with the draft (9,191 against 6,834 tokens/s at 25K,
5,436 against 4,495 at 510K). On 32 bounded tasks (about 110K generated tokens) decode averaged 182.7 tokens/s
without and 245.2 tokens/s with the draft (76 % acceptance); short live requests accepted 73-83 % of the drafts.

**Verification of this build against the previous one** (no draft unless stated):

- Bit-identical top-40 log-probabilities and generated ids at 337 of 337 forced positions (each after a rollback of
  cached cells) and an identical 128-token generation, at about 1.5K tokens and from saved states at 38K and 318K.
- Every shortcut of the k-pool and MTP fixes checked against its general path inside the engine
  (`LLAMA_KPOOL_VERIFY=1`, `LLAMA_MTP_STORE_ONLY_VERIFY=1`) over the test matrix, with and without the draft,
  including cuts of 70,076 pools and of 510,299 cells in one call; each check was also shown to abort on an
  injected fault. No abort, assert or allocation error in any engine start of the suite.
- Saved state is now independent of what the slot held before: two identical fresh prefills store identical
  state (the previous build fails that check).
- 32 bounded tasks: 26/32 solved by both builds without the draft, 25/32 with the draft (exact McNemar p = 1.0),
  identical finish reasons.
- Batch KL divergence against the previous build over 8 x 4,096 tokens: 0.00328, inside the previous build's own
  load-to-load range (0.00238 / 0.00340); same top token about 99.3 %.

## Known issues

- The CUDA kernels are not batch-invariant: the same tokens fed in a different batch split can give last-bit
  differences in the hidden rows. Normal verification absorbs this; with forced draft acceptance (a test mode) it
  can turn into different tokens.
- With the draft on, output is not bit-identical to the no-draft output in any engine (the verify batches change the
  target's numerics). This build deviates far less than the previous one: max |d logprob| 0.08 against 3.89 at 38K.
- The engine is deterministic within one load, not bit-exact across loads.
- The probabilistic draft verification path (`--spec-draft-sampling probabilistic`, not the default) was not
  re-tested on this build.

## Licence

MIT, see [LICENSE](LICENSE) (upstream llama.cpp licence, unchanged) and [NOTICE](NOTICE). The model weights
are not in this repository; they are Apache-2.0 (see the model card). This project is not affiliated with
Qwen / Alibaba Cloud, Unsloth, SC117 or the ggml authors.
