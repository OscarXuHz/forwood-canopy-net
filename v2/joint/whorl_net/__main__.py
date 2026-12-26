"""Allow execution via `python -m whorl_net ...`."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
