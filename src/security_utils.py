"""
Shared security, HTTP, path containment, and output sanitization helpers.
Zero extra dependencies beyond stdlib, requests, and pandas.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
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
_IPV4_NUM_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]*|[0-9]+)$")

_URL_CREDENTIALS_RE = re.compile(
    r"(?<![a-zA-Z0-9+.-])([a-zA-Z][a-zA-Z0-9+.-]{0,15}://)([^/\s\"'?,#}\])<>]+)@"
)
_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:apiKey|api_key|apikey|x-api-key|key|token|access_token|refresh_token|auth|secret|client_secret|password|passwd|bot_token)=)[^&\s'\"#}\])<>]+"
)
_TELEGRAM_TOKEN_RE = re.compile(r"(\bbot|\b)\d{6,15}:[A-Za-z0-9_-]{20,}")
_BEARER_RE = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]+")
_BASIC_RE = re.compile(r"(?i)(\bBasic\s+)[A-Za-z0-9._~+/=-]{8,}")
_APIFY_KEY_RE = re.compile(r"\bapify_api_[A-Za-z0-9_-]+")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_SECRET_KV_DQ_RE = re.compile(
    r'(?i)((["\']?)(?<![\w-])(?:api_key|apikey|access_token|refresh_token|bot_token|x-api-key|token|secret|password|passwd|authorization)\2\s*[:=]\s*")((?:\\.|[^"\\])*)(")'
)
_SECRET_KV_SQ_RE = re.compile(
    r"(?i)((['\"]?)(?<![\w-])(?:api_key|apikey|access_token|refresh_token|bot_token|x-api-key|token|secret|password|passwd|authorization)\2\s*[:=]\s*')((?:\\.|[^'\\])*)(')"
)
_SECRET_KV_PLAIN_RE = re.compile(
    r"""(?i)((?<![\w-])(?:api_key|apikey|access_token|refresh_token|bot_token|x-api-key|token|secret|password|passwd|authorization)\s*[:=]\s*)(?!["'\s]|\[REDACTED\]|Bearer\s|Basic\s)([^\s"',;&}\])<>]+)"""
)
_MARKDOWN_ESCAPE_RE = re.compile(r"([_*`\[])")

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "localtest.me",
    "host.docker.internal",
    "gateway.docker.internal",
    "kubernetes.default.svc",
    "kubernetes.default.svc.cluster.local",
}
_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
    ".localtest.me",
    ".nip.io",
    ".sslip.io",
    ".xip.io",
)
_FORMULA_CONTROL_PREFIXES = ("\t", "\r", "\n")
_FORMULA_CHAR_PREFIXES = ("=", "+", "-", "@")

_session_local = threading.local()
_sessions_lock = threading.Lock()
_active_sessions: list[requests.Session] = []
_session_generation: int = 0


def _is_non_canonical_ipv4(hostname: str) -> bool:
    """Detect decimal, hex, octal, or shorthand IPv4 literals (e.g., 2130706433, 0x7f000001, 0177.0.0.1, 127.1)."""
    labels = hostname.split(".")
    if not (1 <= len(labels) <= 4):
        return False
    if not all(_IPV4_NUM_LABEL_RE.fullmatch(label) for label in labels):
        return False
    # Canonical dotted-quad has 4 decimal labels without leading zeros (except literal "0").
    if len(labels) != 4:
        return True
    for label in labels:
        if label.startswith(("0x", "0X")):
            return True
        if len(label) > 1 and label.startswith("0"):
            return True
    return False


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if ip_obj (or any unwrapped IPv4 component) is non-global, CGNAT, or restricted."""
    pending: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    seen: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()

    while pending:
        ip = pending.pop()
        if ip in seen:
            continue
        seen.add(ip)

        if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
            return True

        if (
            not ip.is_global
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return True

        if isinstance(ip, ipaddress.IPv6Address):
            if ip.ipv4_mapped is not None:
                pending.append(ip.ipv4_mapped)
            if ip.sixtofour is not None:
                pending.append(ip.sixtofour)
            if ip.teredo is not None:
                teredo_server, teredo_client = ip.teredo
                pending.append(teredo_server)
                pending.append(teredo_client)

    return False


def validate_outbound_url(
    url: str,
    *,
    allow_http: bool = False,
    resolve_dns: bool = False,
) -> str:
    """
    Validate an outbound HTTP/HTTPS URL against SSRF and userinfo tricks.

    Raises ValueError when the URL is invalid or targets a disallowed scheme/host/IP.
    """
    if not isinstance(url, str):
        raise ValueError("URL must be a string")

    candidate = url.strip()
    if not candidate or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        raise ValueError("URL must not be empty or contain control/whitespace characters")

    parsed = urlsplit(candidate)
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError(f"Disallowed URL scheme: {parsed.scheme!r}")

    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must include a hostname")

    if "\\" in parsed.netloc:
        raise ValueError("Backslash in URL netloc is not permitted")

    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError("URL userinfo (@) is not permitted")

    hostname = parsed.hostname.lower().rstrip(".")
    if not hostname:
        raise ValueError("URL must include a hostname")

    if hostname in _BLOCKED_HOSTNAMES or any(
        hostname == suffix[1:] or hostname.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES
    ):
        raise ValueError(f"Disallowed host: {hostname}")

    if _is_non_canonical_ipv4(hostname):
        raise ValueError(f"Disallowed non-canonical IPv4 target: {hostname}")

    if "%" in hostname:
        raise ValueError(f"Disallowed scoped IP target: {hostname}")

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None:
        if _is_disallowed_ip(ip):
            raise ValueError(f"Disallowed IP target: {hostname}")
    elif resolve_dns:
        try:
            port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        except ValueError as exc:
            raise ValueError(f"Invalid URL port for host: {hostname}") from exc

        try:
            addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"DNS resolution failed for host: {hostname}") from exc

        if not addr_info:
            raise ValueError(f"DNS resolution returned no addresses for host: {hostname}")

        for entry in addr_info:
            resolved_ip_str = entry[4][0]
            if "%" in resolved_ip_str:
                raise ValueError(f"Disallowed scoped IP target for {hostname}: {resolved_ip_str}")
            try:
                resolved_ip = ipaddress.ip_address(resolved_ip_str)
            except ValueError as exc:
                raise ValueError(f"Invalid resolved IP for {hostname}: {resolved_ip_str}") from exc
            if _is_disallowed_ip(resolved_ip):
                raise ValueError(f"Host {hostname} resolved to disallowed IP target: {resolved_ip_str}")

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
    """Redact credentials, API keys, bot tokens, and auth headers from error strings before logging."""
    msg = str(error)
    if "://" in msg and "@" in msg:
        msg = _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]@", msg)
    msg = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", msg)
    msg = _TELEGRAM_TOKEN_RE.sub(r"\1[REDACTED]", msg)
    msg = _APIFY_KEY_RE.sub("[REDACTED]", msg)
    msg = _SK_KEY_RE.sub("[REDACTED]", msg)
    msg = _BEARER_RE.sub(r"\1[REDACTED]", msg)
    msg = _BASIC_RE.sub(r"\1[REDACTED]", msg)
    msg = _SECRET_KV_DQ_RE.sub(r"\1[REDACTED]\4", msg)
    msg = _SECRET_KV_SQ_RE.sub(r"\1[REDACTED]\4", msg)
    msg = _SECRET_KV_PLAIN_RE.sub(r"\1[REDACTED]", msg)
    return msg


def escape_telegram_markdown(value: Any) -> str:
    """Escape Telegram Markdown v1 control characters in untrusted text."""
    text = "" if value is None else str(value)
    text = text.replace("\\", "")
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
    with _sessions_lock:
        gen = _session_generation
    session = getattr(_session_local, "session", None)
    session_gen = getattr(_session_local, "generation", -1)
    if session is None or session_gen != gen:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=0)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        with _sessions_lock:
            gen = _session_generation
            _active_sessions.append(session)
        _session_local.session = session
        _session_local.generation = gen
    return session


def close_http_session() -> None:
    """Close all reusable HTTP sessions created by this module across all threads."""
    global _session_generation
    with _sessions_lock:
        _session_generation += 1
        sessions = list(_active_sessions)
        _active_sessions.clear()
    for session in sessions:
        try:
            session.close()
        except OSError:
            pass
    if hasattr(_session_local, "session"):
        _session_local.session = None
        _session_local.generation = -1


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
    - Outbound URL scheme/userinfo/SSRF validation (including DNS resolution)
    - Explicit connect/read timeout
    - Redirects disabled (allow_redirects=False)
    - Response byte cap to prevent OOM
    - Reusable connection pool via requests.Session
    """
    safe_url = validate_outbound_url(url, allow_http=allow_http, resolve_dns=True)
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
    """Neutralize formula injection in string CSV cells while preserving plain numeric strings."""
    if not isinstance(value, str) or not value:
        return value
    if value[0] in _FORMULA_CONTROL_PREFIXES or ord(value[0]) < 32:
        return "'" + value
    stripped = value.lstrip(" \t\r\n\v\f")
    if stripped and stripped[0] in _FORMULA_CHAR_PREFIXES:
        if _NUMERIC_STR_RE.fullmatch(value):
            return value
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
