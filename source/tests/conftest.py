"""Ensure source/ and source/tools/ are importable when pytest runs from any working directory."""
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parent.parent
for p in (SOURCE, SOURCE / 'tools'):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
