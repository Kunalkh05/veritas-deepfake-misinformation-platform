"""Security helpers: owner token hashing, optional network-mode auth, rate limiting, and log redaction."""
from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


def hash_owner_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]


def resolve_owner_token_hash(request: Request) -> str:
    header = request.headers.get("X-Veritas-Owner") or request.headers.get("Authorization") or "local-loopback"
    if header.lower().startswith("bearer "):
        header = header[7:].strip()
    return hash_owner_token(header)


def redact_sensitive(text: str) -> str:
    text = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", text, flags=re.IGNORECASE)
    text = re.sub(r"(token[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]+", r"\1[REDACTED]", text, flags=re.IGNORECASE)
    return text


class SimpleRateLimiter:
    def __init__(self, limit_per_min: int = 60) -> None:
        self.limit = limit_per_min
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._buckets[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.limit:
                raise HTTPException(status_code=429, detail="Rate limit exceeded. Retry shortly.")
            dq.append(now)
