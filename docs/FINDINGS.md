# Qwenputer — measured findings

Date: 2026-10-29. Hardware: dam, NVIDIA RTX 4090 (24 GB), driver 615.78.08, CUDA 13.0
(torch `2.14.1+cu130`), nvcc 13.4 at `/opt/cuda/bin/nvcc` (not on `PATH`).

Upstream: <https://github.com/divagr18/qwenputer> · models `divagr1925/Qwen3.5-4B-Qwenputer`
and `divagr1925/Qwen3.5-4B-Qwenputer-Filesystem`. This repo is our evaluation only — we own
none of the upstream code.

---

## Verdict

The core claim is real and reproduces on our hardware: a compiler-written 32-bit RISC-V CPU
resident in a stock Qwen3.5-4B's weights, doing exact bignum arithmetic, plus addressable
persistent RAM in the Gated DeltaNet state. It is **not** a llama-swap profile (custom Triton
driver + `RvChat`), it is slow per-answer, and it is a curiosity rather than a general lane.
But *GDN-as-exact-RAM* is a genuinely interesting primitive for our Qwen3.5 stack.

---

## 1. The "10× too slow" gap was two unrelated causes

Same workload every time — `123456789 × 987654321`, 2430 chip + 114 text tokens:

| Config | chip tok/s | gen time | `--check` |
|---|---|---|---|
| 1. As found: HF path, fallback kernels | **333** | 7.3 s | ok |
| 2. + `flash-linear-attention` | 392 | 6.2 s | ok |
| 3. + `causal-conv1d` | 405 | 6.0 s | ok |
| 4. + **`executor=True`** | **~5,200** | **3.1 s** | **ok** |

**≈16× on chip throughput.** We now run **1.6× faster than the upstream L4 figure**
(3,200 chip tok/s), which is what a 4090 should do.

### Cause A — missing kernels

`transformers` warns it is "falling back to its reference PyTorch implementation". Resolution
order is *(1) HF kernels hub → (2) the original package → (3) slow torch path*. The hub route
works here (verified: `kernels-community/mamba-ssm` loads both conv kernels) but requires an
explicit `use_kernels=True` opt-in, which **also** swaps in Liger RMSNorm/MLP kernels and would
risk the exactness guarantee. We therefore took route 2, which is what `fla` already used:

- `flash-linear-attention==0.6.0` — pure wheel.
- `causal-conv1d==1.7.0` — **source build, needs nvcc.** `which nvcc` fails but `/opt/cuda/bin/nvcc`
  exists. Build with `TORCH_CUDA_ARCH_LIST="8.9" CUDA_HOME=/opt/cuda` (~7 min).

This alone was worth only 7.3 → 6.0 s. The kernels were **not** the main cause.

### Cause B — the 13× executor is off by default

`RvChat.__init__(executor=False)`, and `main()` never passes it. `docs/rv32.md:48` states it
plainly: *"about 250 chip tokens/s on the HF path, 3,200 on the executor (13x)."* The `main`
branch exposes no CLI flag for it; `rv-store` does (`--executor`). We enable it on `main` with
`scripts/qwen-exec-launcher.py`, which patches the constructor default and delegates to
`chipformer.rv.chat.main()`. **Upstream's repo is not modified.**

---

## 2. Correction: there is no 24-digit limit

An earlier draft of our notes claimed results over 24 digits print `...`. **Empirically false:**

| probe | result digits | |
|---|---|---|
| `2**80` | 25 | **EXACT** |
| `2**96` | 29 | **EXACT** |
| `2**128` | 39 | **EXACT** |
| 30d × 30d | **60** | **EXACT** |
| `2**256` | 78 | MISS |
| 35d × 35d | 70 | MISS |
| 40d × 40d | 80 | MISS |
| 45d × 45d | 90 | MISS |

Real boundary is **60–70 digits**, and it is **not** the firmware's bignum — that handled a
60-digit product exactly. It is **Qwen declining to call the tool.** Verbatim from the `2**256`
run: *"Final plan: 1. State that the number is too large for the tool. 2. Provide the
approximate value."* On 40d×40d it attempts to decompose the multiply in LaTeX and burns its
entire budget. This is the upstream author's own caveat ("Qwen tends to re-verify exact results
it already has until it exhausts its token budget") showing up at the top end.

### Per-probe measurements (executor=True)

| probe | digits | chip tok | chip s | chip/s | text tok | text s | |
|---|---|---|---|---|---|---|---|
| `2**64` | 20 | 3363 | 0.73 | 4607 | 88 | 1.89 | EXACT |
| `2**72` | 22 | 3602 | 0.69 | 5220 | 99 | 2.12 | EXACT |
| `2**79` | 24 | 4165 | 0.79 | 5272 | 96 | 2.09 | EXACT |
| `2**80` | 25 | 3656 | 0.69 | 5299 | 98 | 2.05 | EXACT |
| `2**96` | 29 | 3859 | 0.72 | 5360 | 106 | 2.24 | EXACT |
| `99999×99999` | 10 | 2082 | 0.40 | 5205 | 82 | 1.78 | EXACT |
| `12345×67890` | 9 | 2078 | 0.39 | 5328 | 85 | 1.82 | EXACT |
| 30d×30d | 60 | 4671 | 1.06 | 4407 | 226 | 5.01 | EXACT |
| `2**128` | 39 | 4268 | 0.83 | 5142 | 128 | 2.83 | EXACT |

---

## 3. Text tokens are now the bottleneck

Once the CPU is fast, the cost is Qwen itself: **~45 text tok/s ≈ 22 ms per text token** at
batch 1 (upstream notes 68 ms on an L4). On `2**72`, 99 text tokens cost 2.12 s against 3,602
chip tokens at 0.69 s — **text is 75% of the run.** Any problem short enough for Qwen to answer
in one tool call is chip-bound-fast; anything that makes Qwen *talk* is text-bound.

---

## 4. Decoding is pure greedy argmax — there is no sampling

Grep for `temperature|top_p|top_k|multinomial|.sample(|do_sample` in the driver returns
**zero hits**. Every token is `torch.argmax`; chip tokens are decoded deterministically from the
circuit's output code, never sampled.

Implications:

1. Runs are deterministic and reproducible, and match the upstream benchmarks, which are
   explicitly **greedy decoding**. Qwen is sensitive to `temperature`/`top_p` in general, but
   nothing is sampled here — and if a serving wrapper ever passed those through, the trace would
   desync from the circuit and the exactness guarantee would collapse.
2. The failures in §2 are **not** sampling noise. They are the model's actual greedy behaviour.

---

## 5. The in-weights store (Filesystem checkpoint) persists across processes

Two **separate processes** coupled only by a saved `.npz` of GDN state heads:

- Session 1 stores facts; the state file grows (e.g. 13,323 → 20,134 bytes).
- Session 2, with an empty context, reads the **exact** stored strings back via `get`.

Both sessions report `head mismatches 0, lock error None`.

**One caveat on the model's discipline:** an unprompted attempt failed — the model called
`delete` on names that did not exist, then `list`, and never called `put` at all. It only
behaved with an explicit instruction to use the `put` tool. The store mechanism is sound; the
base model's willingness to use it is the weak link. Any "living memory" design depends on this.

**A correction to our own test:** an earlier determinism check compared a store that session 2
had already mutated against a fresh session-1 state, so the "not byte-identical" result was our
test being wrong, not the model. A valid A/B (two identical fresh runs) is still outstanding.

---

## 6. Exactness held throughout

Every configuration was verified, not assumed. `--check` replays the whole stream against the
reference circuit:

```
{'ok': True, 'positions': 2950, 'owned': 2460,
 'wrong_predictions': 0, 'owner_mismatch': 0, 'runs': 1}
```

Zero wrong predictions and zero owner mismatches after each of the kernel and executor changes.
All working probes matched host Python byte-for-byte.

---

## 7. Open items

| # | Item | Status |
|---|---|---|
| 1 | `storecheck.py` pressure run (`--exact --live --roundtrip --ops 500`) **OOM'd** at 23.5 GiB | Blocks the real capacity test |
| 2 | 12 store tests skip: "no Qwen3.5 tokenizer in the HF cache" | Fixable — the tokenizer is in our local checkpoint |
| 3 | Valid determinism A/B (two fresh identical runs) | Not yet run |
| 4 | Capacity limits: 512 names / 53,248 tokens, `full` behaviour, tombstone reuse | Not yet reached |

The 21 GB Filesystem checkpoint plus activations does not comfortably fit a 24 GB card under
load — relevant if this is ever meant to be *resident*.
