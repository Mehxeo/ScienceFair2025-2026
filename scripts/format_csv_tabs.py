#!/usr/bin/env python3
"""Format specified CSV files by ensuring a single tab follows every comma.
Usage:
    python scripts/format_csv_tabs.py path/to/file1.csv path/to/file2.csv

This script creates a backup for each file with a .bak extension.
"""
import sys
import re
from pathlib import Path

def format_file(path: Path):
    if not path.exists():
        print(f"Skipping missing: {path}")
        return
    text = path.read_text(encoding='utf8')
    # Replace any comma followed by any whitespace (including none) with comma + tab
    new_text = re.sub(r',\s*', ',\t', text)
    backup = path.with_suffix(path.suffix + '.bak')
    path.rename(backup)
    path.write_text(new_text, encoding='utf8')
    print(f"Rewrote {path} (backup saved to {backup})")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python scripts/format_csv_tabs.py file1.csv [file2.csv ...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        format_file(Path(p))
