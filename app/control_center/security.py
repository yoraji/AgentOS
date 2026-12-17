import hmac
import os
import re
import secrets
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import Request

from app.config import Settings, get_settings
from app.control_center.contracts import ErrorDetail, ErrorEnvelope

SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|token|secret|password|passwd|authorization|cookie|credential|private[_-]?key|client[_-]?secret)",
    re.IGNORECASE,
)
INLINE_SECRET_PATTERN = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-+/=]{12,}|sk-[A-Za-z0-9_\-]{12,}|sk-ant-[A-Za-z0-9_\-]{12,})",
    re.IGNORECASE,
)
REDACTED = "[REDACTED]"

ALLOWED_ARTIFACT_EXTENSIONS = frozenset(
    {
        ".mp4", ".m4v", ".webm", ".mov",
        ".png", ".jpg", ".jpeg", ".webp", ".gif",
        ".wav", ".mp3", ".m4a", ".aac",
        ".json", ".jsonl", ".csv", ".txt", ".md", ".srt", ".vtt",
    }
)

MAX_ANALYTICS_BYTES = 10 * 1024 * 1024


class ControlCenterError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message

    def envelope(self, request_id: str | None = None) -> ErrorEnvelope:
        return ErrorEnvelope(error=ErrorDetail(code=self.code, message=self.message, request_id=request_id))


def resolve_token(settings: Settings | None = None, *, create: bool = True) -> str:
    settings = settings or get_settings()
    if settings.control_center_token and settings.control_center_token.strip():
        return settings.control_center_token.strip()
    env_token = os.environ.get("CONTROL_CENTER_TOKEN", "").strip()
    if env_token:
        return env_token
    token_path = settings.output_dir / ".control_center_token"
    if token_path.exists():
        existing = token_path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    if not create:
        raise ControlCenterError(500, "token_unavailable", "Control Center token has not been initialized.")
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    fd = os.open(str(token_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
    except Exception:
        token_path.unlink(missing_ok=True)
        raise
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        pass
    return token


class Authenticator:
    def __init__(self, token: str) -> None:
        if len(token) < 16:
            raise ValueError("Control Center token must be at least 16 characters")
        self._token = token

    def verify(self, presented: str | None) -> bool:
        if not presented:
            return False
        return hmac.compare_digest(self._token.encode("utf-8"), presented.encode("utf-8"))

    def authenticate_request(self, request: Request) -> str:
        header = request.headers.get("authorization", "")
        presented: str | None = None
        if header.lower().startswith("bearer "):
            presented = header[7:].strip()
        elif request.headers.get("x-agentos-token"):
            presented = request.headers["x-agentos-token"].strip()
        if not self.verify(presented):
            raise ControlCenterError(401, "unauthorized", "Valid Control Center bearer token required.")
        return "owner"


def redact_sensitive(value: Any, *, max_string: int = 4000) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if SENSITIVE_KEY_PATTERN.search(key_str):
                out[key_str] = REDACTED
            else:
                out[key_str] = redact_sensitive(item, max_string=max_string)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_sensitive(item, max_string=max_string) for item in value[:100]]
    if isinstance(value, str):
        cleaned = INLINE_SECRET_PATTERN.sub(REDACTED, value)
        if len(cleaned) > max_string:
            return cleaned[:max_string] + "… [truncated]"
        return cleaned
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_sensitive(str(value), max_string=max_string)


def redact_config(settings: Settings) -> dict[str, Any]:
    data = settings.model_dump(mode="json")
    for key in list(data):
        if SENSITIVE_KEY_PATTERN.search(key) or key.endswith("_path") and "token" in key:
            data[key] = REDACTED if data[key] else None
    data["output_dir"] = str(settings.output_dir)
    return data


def resolve_artifact_path(output_dir: Path, relative_path: str) -> Path:
    if not relative_path or "\x00" in relative_path:
        raise ControlCenterError(400, "invalid_path", "Artifact path must not be empty.")
    root = output_dir.resolve()
    candidate = Path(relative_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ControlCenterError(403, "forbidden_path", "Artifact path escapes the allowed output directory.")
    if resolved.suffix.lower() not in ALLOWED_ARTIFACT_EXTENSIONS:
        raise ControlCenterError(403, "forbidden_extension", f"Artifact extension '{resolved.suffix}' is not allowed.")
    if not resolved.exists() or not resolved.is_file():
        raise ControlCenterError(404, "not_found", "Artifact not found.")
    return resolved


def resolve_import_path(settings: Settings, raw_path: str) -> Path:
    if not raw_path or "\x00" in raw_path:
        raise ControlCenterError(400, "invalid_path", "Import path must not be empty.")
    candidate = Path(raw_path).expanduser()
    allowed_roots = [settings.output_dir.resolve(), (Path.cwd() / "imports").resolve()]
    resolved = candidate.resolve()
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ControlCenterError(
            403,
            "forbidden_path",
            "Analytics import path must reside inside the output/ or imports/ directory. Use /api/v1/analytics/upload for external exports.",
        )
    if resolved.suffix.lower() not in {".csv", ".json"}:
        raise ControlCenterError(400, "invalid_extension", "Only .csv and .json analytics exports are supported.")
    if not resolved.exists() or not resolved.is_file():
        raise ControlCenterError(404, "not_found", f"Analytics file not found: {raw_path}")
    if resolved.stat().st_size > MAX_ANALYTICS_BYTES:
        raise ControlCenterError(413, "payload_too_large", "Analytics file exceeds the 10 MB limit.")
    return resolved


class RateLimiter:
    def __init__(self, limit_per_minute: int = 30) -> None:
        self.limit = max(1, limit_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, bucket: str) -> None:
        now = time.monotonic()
        window = self._hits[bucket]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.limit:
            raise ControlCenterError(429, "rate_limited", "Too many requests; please wait before retrying.")
        window.append(now)
