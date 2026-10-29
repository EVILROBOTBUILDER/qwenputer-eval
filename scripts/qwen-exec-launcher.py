"""Launcher: force RvChat onto tritonexec.Executor2 (the 13x chip path).

main() on the `main` branch never passes executor=True to RvChat, so the Triton
executor is unreachable from the CLI. This patches the constructor default and
delegates to chipformer.rv.chat.main() unchanged. No files in the repo are edited.
"""
import chipformer.rv.chat as C

_orig_init = C.RvChat.__init__


def _init(self, path, device=None, fast=True, executor=False):
    _orig_init(self, path, device=device, fast=fast, executor=True)


C.RvChat.__init__ = _init

if __name__ == "__main__":
    C.main()
