# Upstream bugs and gaps

Findings against <https://github.com/divagr18/qwenputer> from our 2026-10-29 evaluation.
Nothing here has been filed upstream — that is outward-facing and needs Mark's explicit OK.

---

## 1. `fastexec.py` raises `KeyError: 'Q'`

**Where.** `experimental/riscv/chipformer/rv/fastexec.py:269`

```python
t0 = S.tok(nm) if nm in S.CONTROLS else S.tok(nm, 0)
```

called with `nm='Q'` → `spec.py:111` `base, size = FAMILIES[name]` → `KeyError: 'Q'`.

**Root cause.** `core.py:50`:

```python
OUT_NAMES = list(S.FAMILIES) + S.CONTROL_NAMES + ["Q"]
```

`"Q"` is a **synthetic print-family** — the generic "emit any vocab token" code (see
`core.py:145` `code_bits("Q", p)` and `core.py:1279` `if nm == "Q"`). It has no base token id,
so `spec.tok("Q")` is meaningless. `fastexec` builds an embedding table and forgot that `Q` is
synthetic.

**Impact.** `tests/test_rv_fuzz.py::test_fuzz_free_running_cpu` fails. Full suite is
**231 passed, 1 failed, 22 skipped** in 398 s. Does *not* affect the `chat.py` path
(`tritonexec.Executor2`); `FreeRun` is the `rv-tiny`/fuzz path.

**Still open on `rv-store`.** `spec.py:124` there became
`FAMILIES[name] if name in FAMILIES else STORE_FAMILIES[name]` — which still does not handle
`"Q"`.

**Suggested fix.** Give synthetic families a sentinel base id, or have `fastexec` skip families
absent from `FAMILIES` when building the embedding table.

---

## 2. `--check` IR replay is not store-aware

**Where.** `experimental/riscv/chipformer/rv/chat.py`, the `replay()` function.

**Symptom.** On the Filesystem checkpoint, `--check` reports a mismatch at an early position on
every run:

```
{'ok': False, 'where': 870, 'got': [230406, 231348, 233396, 16777414, 17025282],
             'want': [230322, 0, 65537, 32, 65537]}
```

**Diagnosis.** Decoding those ids through `chipformer.rv.spec` on `rv-store`:

- `want` = `GO(0), V(0), F1(1), V(32), F1(1)` — a **core / calc** record.
- `got` = `SP(306), SN(0), SO(0), TEXT|198, TEXT|248066` — the **store put** protocol
  (`SP` = probe slot, `SN` = put/append create, `SO` = new slot).

`want` is identical across runs while `got` varies: the replay predicts core/calc records where
the model correctly emits store records. The replay is simply not `STORE_FAMILIES`/dispatch-aware.

**Differential proof.** The same `--check` on the pure RISC-V calc model (no store) gives:

```
{'ok': True, 'positions': 2950, 'owned': 2460,
 'wrong_predictions': 0, 'owner_mismatch': 0, 'runs': 1}
```

So the replay is flawless on the core and breaks **only** when store records are emitted. The
store feature itself is fine — `lock error None`, `head mismatches 0`, and exact cross-process
recall.

**Suggested fix.** Teach `replay()` the store dispatch (`function=` token → store op) and
`STORE_FAMILIES`, so it predicts store records where the model emits them.

---

## 3. Tokenizer regex bug

**Where.** Every load, via `AutoTokenizer.from_pretrained`.

```
[transformers] The tokenizer you are loading ... with an incorrect regex pattern:
https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84#...
This will lead to incorrect tokenization. You should set the `fix_mistral_regex=True` flag
when loading this tokenizer to fix this issue.
```

**Suggested fix.** Pass `fix_mistral_regex=True` in `chat.py` and `tiny.py`, or fix the shipped
tokenizer config.

---

## 4. Gap: the fast executor is unreachable from `main`'s CLI

Not a crash — a discoverability gap that cost us most of the "10× too slow" impression.

`RvChat.__init__(executor: bool = False)` implements the `tritonexec.Executor2` path, but
`main()` on `main` calls `RvChat(args.model, fast=not args.slow)` and never passes it. The
`rv-store` branch adds `--executor`; `main` does not.

`docs/rv32.md:48` documents the difference — *"about 250 chip tokens/s on the HF path, 3,200 on
the executor (13x)"* — so the default is the 13× *slower* path.

**Suggested fix.** Port `--executor` (and `--memory`) from `rv-store` to `main`, and state the
default's cost in the quickstart.

---

## 5. Behaviour limit: Qwen refuses large operands

Results of 60 digits work exactly; 70 digits and above fail. It is not the firmware's bignum —
it is the model declining to call the tool and attempting the arithmetic in text. Verbatim from
a `2**256` run:

> "Final plan: 1. State that the number is too large for the tool. 2. Provide the approximate
> value."

Not a bug so much as the documented re-verification problem at the top end, but worth a note in
the README since the "exact on 10,000 random cases" claim invites larger inputs.
