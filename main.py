"""GENO thin development launcher.

Usage:
    python main.py               # Launch GUI Process (auto-starts detached background service)
    python main.py --daemon      # Run ONLY Background Services Process (autostart / systemd)
    python main.py --text        # Interactive terminal text mode
    python main.py --status      # Check Background Services Process status
    python main.py --stop-daemon # Stop Background Services Process
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
