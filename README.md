# hybridlm

Shared training code and evaluation suite for the recurrent-LM study. It covers
Stage 0 of the plan in *Efficient recurrent LM architectures: technical review*.
Every variant uses the same backbone, MLP, tokenizer, data and training loop, so
differences come only from how each one handles long-range context.

| Variant | Layout (8 layers shown) | What it tests |
|---|---|---|
| `T` | `AAAAAAAA` | Transformer baseline |
| `A0` | `RRRRRRRR` | pure Gated DeltaNet, constant memory |
| `A1` | `RRRLRRRL` | A0 with head size 128 in every 4th layer (more state) |
| `B1` | `RRRARRRA` | full attention in 1 layer of 4 (the Qwen3-Next layout) |
| `B2` | `RRRRRRRA` | full attention in 1 layer of 8 |
| `B3` | `RRRWRRRA` | sliding-window attention in those layers, one full layer mid-stack |
| `C1` | `RRRNRRRN` | sparse block-selection attention (NSA-style) |
| `C2` | `RRRSRRRS` | **selective KV writes**: a learned gate decides which tokens enter the KV cache |
| `C3` | `RRRQRRRQ` | attention on demand: a router decides per token whether the query runs |

`R` = Gated DeltaNet, `L` = Gated DeltaNet with a larger state, `K` = RWKV-7 (for
the backbone pilot, CUDA only). `make_config(variant, size)` adjusts the MLP width
so every variant at a size has the same parameter count as A0, within 2%.

| Size | d_model × layers | Params | Use |
|---|---|---|---|
| `tiny` | 128 × 8 | 2.7M | unit tests, Mac |
| `mac` | 256 × 8 | 9M | largest size to train on the M4 |
| `20m` | 384 × 8 | 22M | Stage 1 pilot |
| `125m` | 704 × 16 | 133M | Stage 2 main comparison |
| `350m` | 1024 × 24 | 386M | Stage 3 confirmation |

`125m` uses 16 layers rather than the usual 12, so that B2 has exactly half of
B1's attention layers. That makes the proposal's equal-memory test (B2 against
C2 at a 1-in-2 write budget) exact.

## Install

```bash
# Mac or CPU: tests, tiny models, data preparation
pip install -e ".[data,dev]"

# rented NVIDIA GPU: adds the flash-linear-attention Triton kernels
pip install -e ".[data,gpu,dev]"
```

The layers are pure PyTorch, and on CUDA they switch to the flash-linear-attention
kernels when that package is installed (`kernel="auto"`). The pure PyTorch Gated
DeltaNet is tested against fla's own reference implementation, and the chunked
form is tested against the step-by-step recurrence.

## Quick check (no downloads)

```bash
pytest                      # 56 tests, about 3 minutes on a laptop CPU
bash scripts/smoke_test.sh  # data prep → eval sets → train → every eval suite, offline
```

**On a rented GPU, run `pytest` first.** `test_fla_kernel_matches_reference` only
runs on CUDA, and it checks the fla kernel against the reference before you spend
money on training.

## Workflow

```bash
# 1. Data: FineWeb-Edu + code, tokenised once (run this on the Mac or a cheap CPU box)
python scripts/prepare_data.py --out data/mix16k --vocab 16384 --text-tokens 1e9 --code-tokens 1e9
#    --code-source stack switches to The Stack (gated: accept its terms on the Hub, then log in)
#    meta.json records exactly which datasets, configs and counts were used

# 2. Fixed eval item sets for that tokenizer, shared by all variants
python scripts/build_eval_sets.py --data data/mix16k

# 3. Train (resumable: rerun the same command after a machine is interrupted)
python -m hybridlm.train --variant C2 --size 20m --data data/mix16k --out runs/c2_20m_lr3e-3 \
    --tokens 1e9 --seq-len 2048 --batch-size 32 --lr 3e-3

# 4. Evaluate
python scripts/run_evals.py --ckpt runs/c2_20m_lr3e-3/final.pt --data data/mix16k --out runs/c2_20m_lr3e-3/evals.json
```

Synthetic recall models (Stage 1) train directly on a task:

```bash
python -m hybridlm.train --variant B1 --size tiny --data synthetic:mqar --task-kwargs '{"num_kv": 32}' \
    --seq-len 512 --batch-size 64 --steps 5000 --synth-eval-lens '[1024, 2048]' --out runs/mqar_b1
```

`configs/stage1_pilot.sh` prints the full Stage 1 job list (backbone pilot plus
learning-rate sweep).

## Evaluation suite

| Suite | What it measures |
|---|---|
| `loss` | validation loss on held-out text and held-out code, reported separately |
| `recall` | `passkey`: needle in a haystack at 3 depths. `kv_code`: 8, 32 or 128 `name = 4821` facts spread through real code, then `assert name ==`, so it goes past what the state can hold. `copy_code`: reproduce 4 to 64 random code lines exactly, right after them or 2k tokens later |
| `identifier` | real Python files from the held-out split. A function is defined once, then after 512 to 16k tokens of other code the model must complete its **name** at a call site, or its exact **signature**. Items are kept only when the answer is unambiguous |
| `synthetic` | MQAR, copy, needle, Dyck brackets (needs a stack) and S5 permutation composition (state tracking), at training length and longer |
| `efficiency` | training tokens/s, prefill and decode tokens/s at batch size 1, real KV-cache bytes and peak memory at 4k, 16k and 64k. Real code is the prompt, so C2's write rate is realistic |

All recall scores are exact match. An item counts only if every answer token is
the top prediction, which is the same as greedy decoding producing the whole
answer.

## Design notes

**C2, selective KV writes.** Each selective layer has a gate `p_j = sigmoid(w·x_j)`.
Key `j` is visible to query `i` if the gate wrote it (`p_j > 0.5`), or if it is
among the last `write_local_window` (64) tokens. Visible keys get the attention bias
`log p_j`, which is how the gate learns which tokens matter. A budget loss pulls the
mean gate value towards `write_budget` (1/16 by default). For the first 10% of steps
every key is visible (`soft_gate_frac`), so the gate learns before anything is
dropped. Training and inference compute the same thing: the decode cache really
stores only written tokens plus the local window, and the tests check that.
This gate design is the starting point to iterate on in Stage 1. Its main risk,
as the proposal says, is dropping identifiers that are needed later.

**C1** is a reference block-selection attention: a local window plus the top-k
earlier 64-token blocks, scored by mean key. It skips NSA's compressed branch and
builds a dense mask, so it is for correctness and small runs. For speed numbers at
scale, swap in `fla.layers.NativeSparseAttention`.

**C3** routes per token, but the reference computes every query and masks the
output, so it saves no compute yet. Its efficiency numbers need a gather kernel.

**RWKV-7** (`K`) wraps fla's layer and needs CUDA. Cached decoding is not wired up
for it, so `generate` recomputes the prefix. That is fine for the pilot, which
compares loss and recall.

**Efficiency numbers** are only meaningful on the target hardware with fla
kernels. On CPU and MPS they exercise the code path but measure the reference
implementations.

## Not in Stage 0

- The MLX inference path for the Mac (needed for the 4-bit speed measurements and
  C2's variable-size cache on Apple GPUs). mlx-lm's Gated DeltaNet hybrids cover
  A and B; C2 needs its own cache.
- Multi-GPU training. The plan runs many single-GPU jobs instead.
- Fast kernels for C1/C2/C3 training at long context. Masked SDPA is fine at
  2k to 4k tokens. FlexAttention is the natural next step.

## Layout

```
hybridlm/
  config.py           ModelConfig, sizes, variants, parameter matching, KV memory accounting
  model.py            HybridLM: blocks, loss, cache, greedy generation
  ops/delta_rule.py   gated delta rule: recurrent + chunked PyTorch, fla dispatch
  layers/             Gated DeltaNet, RWKV-7 wrapper, attention kinds (full/window/sparse/selective/routed)
  data.py             memmapped token mixes, synthetic loaders (stateless, resumable)
  train.py            training loop and CLI
  tokenizer.py        BPE training/loading, byte fallback
  evals/              synthetic, text_recall, identifier, efficiency
scripts/              prepare_data, build_eval_sets, run_evals, smoke_test
tests/                unit and integration tests
```
