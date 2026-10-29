# Could this be the centre of a "living brain"?

Architecture notes from 2026-10-29. Not a plan — a framing of what the primitive actually
offers, and what gates it. Measurements cited are ours.

## The primitive

The compiler made **a region of the model's own recurrent state exactly addressable.** GDN
state *is* the model's working memory in a literal sense; normally it is opaque and unreachable.
Here a slice of it is RAM.

That reframes memory from *"text the model re-reads"* — lossy, O(context), expensive — to
*"tensors its forward pass uses while computing"* — exact, O(1), native.

Two things ride on it:

1. **A deterministic subroutine inside a probabilistic model.** A mind needs fuzzy association
   *and* exact bookkeeping. Agents fake the second with tool calls to Python. Here it is
   in-weights, and the model cannot reason its way past a compiled circuit the way it can past a
   system prompt.
2. **Persistence costs 20–40 KB of tensors.** That makes a mind a first-class artifact: fork it
   (copy the file), diff two minds (tensor diff), snapshot and roll back. Hard to do that to a
   vector database.

## A tiered shape

| Tier | Where | What | Size |
|---|---|---|---|
| 0 — hot | GDN store, in state | working set: identity, task, top facts | 512 names / 53K tokens |
| 1 — warm | saved state heads on disk | episodic core — the agent wakes with memory *in its own state*, not in its prompt | 20–40 KB |
| 2 — cold | our Postgres / vault | the rest, pulled up via `put` on demand | unbounded |

Consolidation becomes a tensor operation: `put` a summary, `delete` the details, save the heads.
No re-embedding, no retrieval drift.

## What gates it — measured, not theorised

1. **512 names / 53,248 tokens.** A working set, not a lifetime. Fine as an index, useless as a
   whole memory.
2. **Fixed GDN dimensions.** Growing the RAM means more heads and a recompiled circuit, not a
   config change.
3. **The model must cooperate — the soft underbelly.** Our first store demo failed because Qwen
   chose `delete` over `put` and never stored anything. The brain is only as disciplined as the
   base model's tool-calling, and we watched it refuse `2**256` and ramble to 2500 tokens.
4. **It barely fits.** The 21 GB store checkpoint OOM'd the 4090 at 23.5 GiB under pressure —
   exactly the problem if this must be *resident* to be alive.
5. **No forgetting policy.** Tombstones, and only 512 names *ever*. A living brain needs
   consolidation and decay.

## The safety tradeoff, both directions

- **For oversight:** compiled-in weights are tamper-resistant (the author's second follow-up
  post). Limits in a circuit cannot be negotiated with the way prompt limits can. Attractive for
  a fleet.
- **Against visibility:** the author's *first* follow-up post is the warning — hybrid models can
  hide reasoning in RNN state and evade chain-of-thought monitoring. If the brain lives in GDN
  state, part of its reasoning is opaque to us *by construction*.

I would want the second answered before anything load-bearing lives in it.

## The first experiment worth running

Do not build the brain; test the organ. Give **one** bot (Swan, CIO) a Qwenputer store as its
identity + episodic core, persist the file across restarts, and measure three things against our
current pgvector recall on the same facts:

1. does it use `put`/`get` **unprompted**,
2. is recall stable across N sessions,
3. does consolidation survive.

If (1) fails — and our first demo says it might — nothing else matters.
