"""python -m longtable: CLI entry point (equivalent to `ltb`; see longtable/cli.py)."""
import sys

from .cli import main

sys.exit(main())
