"""Publish a model artifact to Supabase Storage.

Separate from export.py so CI can run the JS parity test BETWEEN building the
artifact and publishing it. If publishing happened inside export.py, a scorer
mismatch would be discovered only after model-latest.json had already been
overwritten -- and the Edge Function would be serving predictions that disagree
with the validated model until someone noticed.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

BUCKET = "models"


def upload(path: Path, version: str, bucket: str = BUCKET) -> None:
    """Upload under both an immutable versioned name and model-latest.json."""
    url = os.environ["SUPABASE_URL"].rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not key:
        raise RuntimeError(
            "SUPABASE_SERVICE_ROLE_KEY is required to upload "
            "(Storage writes cannot use the anon key)"
        )

    body = path.read_bytes()
    for name in (f"model-{version}.json", "model-latest.json"):
        response = requests.post(
            f"{url}/storage/v1/object/{bucket}/{name}",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                # The versioned copy is immutable in practice, but upsert keeps a
                # re-run idempotent instead of failing on conflict.
                "x-upsert": "true",
            },
            data=body,
            timeout=120,
        )
        response.raise_for_status()
        print(f"  uploaded {bucket}/{name} ({len(body) / 1024:.0f} KiB)")
