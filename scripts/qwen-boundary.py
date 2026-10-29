"""Find the real result-size boundary. Isolates result size from operator by using
multiplication of N-digit operands (result is ~2N digits) plus a few powers of two.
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

CASES = [
    ("30d*30d", 123456789012345678901234567890, 987654321098765432109876543210),
    ("35d*35d", 12345678901234567890123456789012345, 98765432109876543210987654321098765),
    ("40d*40d", 1234567890123456789012345678901234567890, 9876543210987654321098765432109876543210),
    ("45d*45d", 123456789012345678901234567890123456789012345, 987654321098765432109876543210987654321098765),
    ("2**128", 2, 128),
    ("2**256", 2, 256),
]

print(f"{'probe':12s} {'res_digits':>10s}  {'chip_tok':>8s} {'chip_s':>7s} {'chip/s':>7s} {'text_tok':>8s} {'text_s':>7s}  match")
print("-" * 100)

for label, a, b in CASES:
    if label.startswith("2**"):
        truth = str(a**b)
        q = f"Use calc: what is {a} ** {b}?"
    else:
        truth = str(a * b)
        q = f"Use calc: what is {a} * {b}?"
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
    print(
        f"{label:12s} {len(truth):10d}  {r['chip_tokens']:8d} {cs:7.2f} {rate:7.0f} "
        f"{r['text_tokens']:8d} {ts:7.2f}  {match}"
    )
    if match == "MISS":
        print(f"    want: {truth}")
        print(f"    got : {txt.strip()[-200:]!r}")
