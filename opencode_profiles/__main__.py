"""Support ``python3 -m opencode_profiles``."""

from __future__ import annotations

import sys

from .gui import main

if __name__ == "__main__":
    sys.exit(main())
