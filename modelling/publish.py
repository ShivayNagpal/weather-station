#!/usr/bin/env python3
"""Publish the already-built artifact. Run only after the parity test passes.

    python export.py                    # build + gate, no publish
    node ../scoring/parity.test.mjs     # prove JS scoring matches Python
    python publish.py                   # then, and only then, publish
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from wx.publish import upload

ARTIFACT = Path(__file__).parent / "artifacts" / "model-latest.json"


def main() -> int:
    load_dotenv()
    if not ARTIFACT.exists():
        print(f"{ARTIFACT} not found -- run export.py first")
        return 1

    # Version comes from the artifact itself, so the versioned copy can never be
    # labelled with a different build than the one being uploaded.
    version = json.loads(ARTIFACT.read_text())["version"]
    print(f"Publishing {version} ...")
    upload(ARTIFACT, version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
