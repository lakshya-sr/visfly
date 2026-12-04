"""Run Visfly from the directory above a checkout named visfly."""

from pathlib import Path
import sys


if __name__ == "__main__":
    # The existing simulator modules are imported from the checkout root.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from .visfly.__main__ import main

    raise SystemExit(main())
