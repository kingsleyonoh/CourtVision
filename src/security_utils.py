"""
Shared security, HTTP, path containment, and output sanitization helpers.
Zero extra dependencies beyond stdlib, requests, and pandas.
"""

from __future__ import annotations

import ipaddress
import os
import re
import threading
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import urlsplit

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

DEFAULT_HTTP_TIMEOUT: Tuple[int, int] = (10, 30)  # (connect, read) seconds
MAX_RESPONSE_BYTES: int = 10 * 1024 * 1024  # 10 MB cap per HTTP response
MAX_TWEET_TEXT_CHARS: int = 1000

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_EXTENSION_RE = re.compile(r"^[A-Za-z0-9]{1,16}$")
_NUMERIC_STR_RE = re.compile(r"^[+-]?\d+(\.\d+)?$")
_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:apiKey|api_key|key|token|access_token|auth|secret)=)[^&\s'\"]+"
)
_TELEGRAM_TOKEN_RE = re.compile(r"\bbot\d{6,12}:[A-Za-z0-9_-]{20,}\b")
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._-]+")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
_MARKDOWN_ESCAPE_RE = re.compile(r"([\\_*`\[\]])")

_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_session_local = threading.local()
_sessions_lock = threading.Lock()
_active_sessions: list[requests.Session] = []


def validate_outbound_url(url: str, *, allow_http: bool = False) -> str:
    """
    Validate an outbound HTTP/HTTPS URL against SSRF and userinfo tricks.

    Raises ValueError when the URL is invalid or targets a disallowed scheme/host.
    """
    if not isinstance(url, str):
        raise ValueError("URL must be a string")

    candidate = url.strip()
    if not candidate or any(ch.isspace() or ord(ch) < 32 for ch in candidate):
        raise ValueError("URL must not be empty or contain control/whitespace characters")

    parsed = urlsplit(candidate)
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError(f"Disallowed URL scheme: {parsed.scheme!r}")

    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a hostname")

    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError("URL userinfo (@) is not permitted")

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".localhost") or hostname.endswith(".local"):
        raise ValueError(f"Disallowed host: {hostname}")

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None:
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"Disallowed IP target: {hostname}")

    return candidate


def validate_path_segment(value: str, label: str = "value") -> str:
    """Validate an identifier used in URL paths or filenames (no traversal/injection)."""
    if not isinstance(value, str) or not _SEGMENT_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    if ".." in value or value in (".", ".."):
        raise ValueError(f"Invalid {label}: path traversal not allowed")
    return value


def validate_extension(extension: str) -> str:
    """Validate a file extension (alphanumeric only, no leading dot)."""
    ext = extension.lstrip(".") if isinstance(extension, str) else ""
    if not _SAFE_EXTENSION_RE.fullmatch(ext):
        raise ValueError(f"Invalid file extension: {extension!r}")
    return ext


def resolve_contained_path(base_dir: str | os.PathLike[str], *parts: str) -> Path:
    """
    Resolve a target path and verify it stays strictly inside base_dir.
    Blocks '..' traversal, absolute overrides, and escaping symlinks.
    """
    base_resolved = Path(base_dir).resolve()
    target = base_resolved
    for part in parts:
        if not isinstance(part, str) or not part or "\x00" in part:
            raise ValueError(f"Invalid path component: {part!r}")
        part_path = Path(part)
        if part_path.is_absolute():
            raise ValueError(f"Absolute path component not allowed: {part!r}")
        target = target / part_path

    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes allowed directory {base_resolved}: {target_resolved}") from exc

    if target_resolved == base_resolved:
        raise ValueError("Resolved path must refer to a file inside the base directory")

    return target_resolved


def sanitize_error(error: Any) -> str:
    """Redact API keys, bot tokens, and bearer tokens from error strings before logging."""
    msg = str(error)
    msg = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", msg)
    msg = _TELEGRAM_TOKEN_RE.sub("bot[REDACTED]", msg)
    msg = _BEARER_RE.sub(r"\1[REDACTED]", msg)
    msg = _SK_KEY_RE.sub("[REDACTED]", msg)
    return msg


def escape_telegram_markdown(value: Any) -> str:
    """Escape Telegram Markdown v1 control characters in untrusted text."""
    text = "" if value is None else str(value)
    return _MARKDOWN_ESCAPE_RE.sub(r"\\\1", text)


def clamp_limit(value: Any, *, minimum: int = 1, maximum: int = 1000, default: int = 100) -> int:
    """Clamp an integer bound safely between minimum and maximum."""
    if value is None:
        return default
    parsed = int(value)
    if parsed < minimum:
        return minimum
    if parsed > maximum:
        return maximum
    return parsed


def _get_http_session() -> requests.Session:
    """Get or create a thread-local reusable requests.Session with bounded pools."""
    session = getattr(_session_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=0)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _session_local.session = session
        with _sessions_lock:
            _active_sessions.append(session)
    return session


def close_http_session() -> None:
    """Close all reusable HTTP sessions created by this module."""
    with _sessions_lock:
        sessions = list(_active_sessions)
        _active_sessions.clear()
    for session in sessions:
        try:
            session.close()
        except OSError:
            pass
    if hasattr(_session_local, "session"):
        _session_local.session = None


def safe_http_get_json(
    url: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    timeout: Tuple[int, int] | float = DEFAULT_HTTP_TIMEOUT,
    max_bytes: int = MAX_RESPONSE_BYTES,
    allow_http: bool = False,
) -> Tuple[Any, Mapping[str, str]]:
    """
    Perform a hardened GET request expecting a JSON body.

    Enforces:
    - Outbound URL scheme/userinfo/SSRF validation
    - Explicit connect/read timeout
    - Redirects disabled (allow_redirects=False)
    - Response byte cap to prevent OOM
    - Reusable connection pool via requests.Session
    """
    safe_url = validate_outbound_url(url, allow_http=allow_http)
    session = _get_http_session()

    response = session.get(
        safe_url,
        params=params,
        timeout=timeout,
        allow_redirects=False,
        stream=True,
    )
    try:
        if 300 <= response.status_code < 400:
            raise requests.exceptions.HTTPError(
                f"Redirect refused (HTTP {response.status_code})",
                response=response,
            )
        response.raise_for_status()

        content_length = response.headers.get("Content-Length")
        if content_length is not None:
            try:
                if int(content_length) > max_bytes:
                    raise ValueError(
                        f"Response exceeds size limit ({content_length} > {max_bytes} bytes)"
                    )
            except ValueError as exc:
                if "exceeds size limit" in str(exc):
                    raise

        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Response exceeds size limit (> {max_bytes} bytes)")
            chunks.append(chunk)

        raw = b"".join(chunks)
        import json

        data = json.loads(raw.decode(response.encoding or "utf-8", errors="replace"))
        return data, dict(response.headers)
    finally:
        response.close()


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize formula injection in string CSV cells while preserving numeric strings."""
    if not isinstance(value, str) or not value:
        return value
    if value[0] in _FORMULA_PREFIXES and not _NUMERIC_STR_RE.fullmatch(value.strip()):
        return "'" + value
    return value


def sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with string/object cells neutralized against CSV formula injection."""
    if df is None or df.empty:
        return df
    sanitized = df.copy()
    for col in sanitized.columns:
        dtype = sanitized[col].dtype
        if dtype == object or pd.api.types.is_string_dtype(dtype):
            sanitized[col] = sanitized[col].map(_sanitize_csv_cell)
    return sanitized
