"""Opt-in API-key auth for the serving layer.

`/predict` is the write-path to your model's cost and behaviour, so it should be
gated in production. Keys come from `MLOPS_API_KEYS`; unset ⇒ open for local dev
and tests. Same pattern used across the portfolio's services.
"""

from __future__ import annotations

import os
from typing import Optional

from fastapi import Header, HTTPException, status


def _keys() -> set:
    return {k.strip() for k in os.environ.get("MLOPS_API_KEYS", "").split(",") if k.strip()}


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> Optional[str]:
    keys = _keys()
    if not keys:
        return None
    if x_api_key is None or x_api_key not in keys:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="missing or invalid API key",
                            headers={"WWW-Authenticate": "ApiKey"})
    return x_api_key
