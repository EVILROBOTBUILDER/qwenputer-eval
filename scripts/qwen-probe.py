"""One model load, many probes: chip/text time split + the result-size boundary.

Reports r['chip_seconds'] / r['text_seconds'] which main() computes but never prints,
and finds where calc's bignum output stops working.
"""
import chipformer.rv.chat as C

_orig_init = C.RvChat.__init__


def _init(self, path, device=None, fast=True, executor=False):
    _orig_init(self, path, device=device, fast=fast, executor=True)


C.RvChat.__init__ = _init

from chipformer.rv import bridge as BR  # noqa: E402
from chipformer.rv import elf, ref  # noqa: E402

MODEL = "/home/mark/models/qwenputer/qwenputer-rv"
FW = "tests/data/rv/calc-bridge.elf"

chat = C.RvChat(MODEL)
m = ref.Machine.from_program(elf.program(FW))
BR.park(m)

QUESTIONS = [
    ("2**64", "Use calc: what is 2 ** 64?", str(2**64)),
    ("2**72", "Use calc: what is 2 ** 72?", str(2**72)),
    ("2**79", "Use calc: what is 2 ** 79?", str(2**79)),
    ("2**80", "Use calc: what is 2 ** 80?", str(2**80)),
    ("2**96", "Use calc: what is 2 ** 96?", str(2**96)),
    ("99999*99999", "Use calc: what is 99999 * 99999?", str(99999 * 99999)),
    ("12345*67890", "Use calc: what is 12345 * 67890?", str(12345 * 67890)),
]

print(f"{'probe':14s} {'digits':>6s} {'truth':>24s}  {'chip_tok':>8s} {'chip_s':>7s} {'chip/s':>7s} {'text_tok':>8s} {'text_s':>7s}  match")
print("-" * 118)

for label, q, truth in QUESTIONS:
    ids = chat.prompt_ids([{"role": "user", "content": q}])
    m2 = ref.Machine.from_program(elf.program(FW))
    BR.park(m2)
    lock = BR.Session(chat.T, m2)
    lock.history(ids)
    r = chat.generate(ids, m, 2500, check_head=True, verbose=False, lock=lock)
    txt = chat.text_of(r["tokens"])
    cs = r["chip_seconds"] or 0.0
    ts = r["text_seconds"] or 0.0
    rate = (r["chip_tokens"] / cs) if cs > 0 else 0.0
    match = "EXACT" if truth in txt.replace(",", "").replace(" ", "") else "MISS"
    shown = truth if len(truth) <= 24 else truth[:21] + "..."
    print(
        f"{label:14s} {len(truth):6d} {shown:>24s}  {r['chip_tokens']:8d} {cs:7.2f} {rate:7.0f} "
        f"{r['text_tokens']:8d} {ts:7.2f}  {match}"
    )
    if match == "MISS":
        print(f"    model said: {txt.strip()[-160:]!r}")
