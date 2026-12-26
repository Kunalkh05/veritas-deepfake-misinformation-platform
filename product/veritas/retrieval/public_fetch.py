"""Opt-in public URL retrieval guardrails (disabled by default; blocks private/local/SSRF targets)."""
from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

import httpx


class UnsafeURLError(ValueError):
    """Raised when a URL fails protocol, allowlist, or SSRF/DNS safety checks."""


def validate_public_url(url: str, *, allowed_hosts: tuple[str, ...] = ()) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError(f"Unsupported URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise UnsafeURLError("URL missing hostname")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        raise UnsafeURLError(f"Local/internal host blocked: {host}")
    if allowed_hosts and host not in allowed_hosts:
        raise UnsafeURLError(f"Host {host} is not in VERITAS_ALLOWED_PUBLIC_HOSTS")

    # Resolve IP literals directly; avoid DNS lookups to loopback/private/link-local
    try:
        ip = ipaddress.ip_address(host)
        ips = [ip]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
            ips = [ipaddress.ip_address(info[4][0]) for info in infos]
        except socket.gaierror as exc:
            raise UnsafeURLError(f"DNS resolution failed for {host}: {exc}") from exc

    for ip in ips:
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise UnsafeURLError(f"Private/local destination IP blocked: {ip}")
    return url


def fetch_public_text(
    url: str,
    *,
    enabled: bool = False,
    allowed_hosts: tuple[str, ...] = (),
    timeout_sec: float = 8.0,
    max_bytes: int = 512_000,
) -> str:
    """Fetch plain text from an explicitly allowlisted public URL with redirect validation."""
    if not enabled:
        raise PermissionError("Public URL retrieval is disabled by default (set VERITAS_ALLOW_PUBLIC_FETCH=1 to opt in).")
    safe_url = validate_public_url(url, allowed_hosts=allowed_hosts)
    with httpx.Client(timeout=timeout_sec, follow_redirects=False) as client:
        current = safe_url
        for _ in range(3):
            resp = client.get(current, headers={"User-Agent": "Veritas-Research-Client/0.1"})
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    raise UnsafeURLError("Redirect missing Location header")
                current = validate_public_url(loc, allowed_hosts=allowed_hosts)
                continue
            resp.raise_for_status()
            if len(resp.content) > max_bytes:
                raise UnsafeURLError(f"Response exceeded byte limit ({len(resp.content)} > {max_bytes})")
            return resp.text
    raise UnsafeURLError("Too many redirects")
