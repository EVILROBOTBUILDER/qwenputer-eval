# Runbook — reproduce every number

Hardware: dam, RTX 4090 (24 GB). All commands run from the upstream checkout's
`experimental/riscv` directory. **Nothing here modifies upstream's repo.**

---

## 0. Prerequisites

```bash
# nvcc exists but is NOT on PATH. Both matter.
ls /opt/cuda/bin/nvcc          # CUDA 13.4
export CUDA_HOME=/opt/cuda
export CUDA_PATH=/opt/cuda
export PATH=/opt/cuda/bin:$PATH
```

Weights (anonymous HF download works, no `HF_TOKEN` needed):

```bash
mkdir -p /home/mark/models/qwenputer && cd /home/mark/models/qwenputer
hf download divagr1925/Qwen3.5-4B-Qwenputer            --local-dir qwenputer-rv   # 18 GB
hf download divagr1925/Qwen3.5-4B-Qwenputer-Filesystem --local-dir qwenputer-fs   # 21 GB
```

## 1. Checkout + env

```bash
git clone https://github.com/divagr18/qwenputer.git /home/mark/projects/inference/qwenputer
cd /home/mark/projects/inference/qwenputer/experimental/riscv
uv sync --extra hf        # torch 2.14.1, transformers 5.19.0, triton 3.8.0
```

For the store work, also check out `rv-store` as a worktree (it has `--executor` and `--memory`
natively):

```bash
git -C /home/mark/projects/inference/qwenputer fetch origin rv-store:refs/remotes/origin/rv-store
git -C /home/mark/projects/inference/qwenputer worktree add \
      /home/mark/projects/inference/qwenputer-rv-store origin/rv-store
cd /home/mark/projects/inference/qwenputer-rv-store/experimental/riscv && uv sync --extra hf
```

## 2. The two performance fixes

```bash
# Fix A — optimized kernels (route 2: the original package, NOT use_kernels=True,
# which would also swap in Liger RMSNorm/MLP and risk exactness).
uv pip install flash-linear-attention kernels
TORCH_CUDA_ARCH_LIST="8.9" CUDA_HOME=/opt/cuda uv pip install causal-conv1d   # ~7 min

# Fix B — the 13x executor. main's CLI has no flag for it, so use the launcher.
```

Repeat the `uv pip install` step in **both** checkouts — each has its own `.venv`.

## 3. Baseline vs fixed (the A/B in FINDINGS.md §1)

```bash
cd /home/mark/projects/inference/qwenputer/experimental/riscv
M=/home/mark/models/qwenputer/qwenputer-rv
Q="Use calc: what is 123456789 * 987654321?"

# Configs 1-3 (HF path) -- drop the uv pip installs to reproduce config 1
time uv run python -m chipformer.rv.chat "$M" --firmware tests/data/rv/calc-bridge.elf \
     --check --ask "$Q"

# Config 4 (executor path)
time uv run python /home/mark/projects/inference/qwenputer-eval/scripts/qwen-exec-launcher.py \
     "$M" --firmware tests/data/rv/calc-bridge.elf --check --ask "$Q"
```

Expected answer, byte-identical to host Python: `121932631112635269`.
Expected summary line: `head mismatches 0, lock error None`.
Expected `--check`: `{'ok': True, 'positions': 2950, 'owned': 2460, 'wrong_predictions': 0, 'owner_mismatch': 0, 'runs': 1}`.

## 4. Chip/text split + the result-size boundary

```bash
uv run python /home/mark/projects/inference/qwenputer-eval/scripts/qwen-probe.py
uv run python /home/mark/projects/inference/qwenputer-eval/scripts/qwen-boundary.py
```

Both load the model **once** and loop, so they are far cheaper than repeated CLI runs. They
print `chip_seconds` / `text_seconds`, which `main()` computes but never displays.

## 5. Store persistence

```bash
bash /home/mark/projects/inference/qwenputer-eval/scripts/verify-store.sh
```

Uses `rv-store`'s `--executor --memory`. **Give the model room** — `--max-new` of 600 (the
default) and even 2500 truncate it mid-tool-call. The script uses 12000.

## 6. Test suite

```bash
uv run pytest tests -q     # 231 passed, 1 failed (fastexec KeyError 'Q'), 22 skipped
```

---

## Gotchas learned the hard way

- **`nvcc` is off `PATH`.** `which nvcc` says missing and it looks like source builds are
  impossible. They are not.
- **Do not enable `use_kernels=True`** to get the conv kernels. It works, but it also swaps in
  Liger RMSNorm/MLP kernels and this is an *exactness* machine. Use the package route.
- **`--max-new` defaults to 600** and starves the model. It needs thousands of tokens of headroom
  to reason, call the tool, and finish.
- **The model must be told to use `put`.** Left to itself it may call `delete`/`list` and never
  store anything.
- **Do not compare a mutated store against a fresh one** when checking determinism. (We did.
  The "non-deterministic" result was our bug.)
- **Triton JIT-compiles on first run**, so the first execution is minutes slower than every run
  after. Compare warm runs.
- **The 21 GB store checkpoint OOMs the 4090** under pressure (23.5 GiB). Close everything else.
