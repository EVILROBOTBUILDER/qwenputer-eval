# qwenputer-eval

Our evaluation of **Qwenputer** — a working 32-bit RISC-V CPU compiled into the weights of a
stock Qwen3.5-4B, plus a persistent object store in its Gated DeltaNet state. Ran 2026-10-29 on
dam (RTX 4090).

This repo holds **our findings, our measurement scripts and our runbook**. We own none of the
upstream code or models.

- Upstream code: <https://github.com/divagr18/qwenputer>
- Upstream models: `divagr1925/Qwen3.5-4B-Qwenputer`, `...-Filesystem`, `...-CHIP8`
- Local weights: `/home/mark/models/qwenputer/{qwenputer-rv,qwenputer-fs}`
- Local checkouts: `../qwenputer` (upstream `main`), `../qwenputer-rv-store` (`rv-store` worktree)

## What it actually is

Not a plugin, tool or sandbox. A compiler writes the CPU into **11 prepended transformer
layers** — no training. Gated DeltaNet state becomes exact addressable RAM (one-hot key writes a
row, one-hot query reads it back, exactly, in bf16). The CPU is RV32IM + Zba + a bignum
coprocessor; it passes official `riscv-tests` and ran 18M instructions free-running with zero
errors. Qwen calls it through its own native tool-call syntax and **nothing outside the model
executes it** — the model writes the answer token-by-token itself.

## Headline results

| | |
|---|---|
| **Chip throughput** | 333 → **~5,200 tok/s** (≈16×) once the two runtime gaps are closed |
| **vs upstream L4** | 1.6× faster than their documented 3,200 chip tok/s |
| **Exactness** | `--check`: `wrong_predictions: 0, owner_mismatch: 0` after *every* change |
| **Arithmetic** | exact to **60 digits**; fails above ~70 because Qwen refuses to call the tool |
| **Store** | persists across separate processes via a 20–40 KB tensor file, exact recall |
| **Now slow because of** | text tokens: ~45 tok/s (22 ms each) at batch 1, not the CPU |

The upstream "10× too slow" impression had **two unrelated causes**, and neither was the model.
See [`docs/FINDINGS.md`](docs/FINDINGS.md).

## Contents

| Path | |
|---|---|
| [`docs/FINDINGS.md`](docs/FINDINGS.md) | measured results, corrections, open items |
| [`docs/UPSTREAM-BUGS.md`](docs/UPSTREAM-BUGS.md) | 3 bugs + 1 gap + 1 behaviour limit, with diagnosis |
| [`docs/LIVING-BRAIN.md`](docs/LIVING-BRAIN.md) | could this be the centre of a persistent agent mind? |
| [`RUNBOOK.md`](RUNBOOK.md) | reproduce every number, plus the gotchas |
| [`scripts/`](scripts/) | the measurement harnesses |

## Status

Evaluation complete on the happy path and the top-end limits. Four items outstanding (capacity
pressure, the skipped store tests, a valid determinism A/B, `full`/tombstone behaviour) — listed
in `FINDINGS.md` §7. The `storecheck.py` pressure run OOM'd the 4090, which is itself a finding.

Nothing here has been filed upstream; that needs Mark's explicit OK.
