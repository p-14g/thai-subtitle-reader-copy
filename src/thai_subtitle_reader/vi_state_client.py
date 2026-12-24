"""Read Thai subtitles from VI Translator's local /state endpoint."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DEFAULT_STATE_URL = "http://127.0.0.1:8790/state"
MAX_STATE_BYTES = 1_048_576


def _split_speaker_prefix(text: str) -> tuple[str | None, str]:
    """Extract a leading speaker label from an unstyled subtitle."""
    parts = re.split(r"[:：]", text, maxsplit=1)
    if len(parts) != 2:
        return None, text
    name, rest = parts[0].strip(), parts[1].lstrip()
    if (
        not 1 <= len(name) <= 80
        or not any(char.isalpha() for char in name)
        or any(char in name for char in "!?！？…;；")
        or rest.startswith("//")
    ):
        return None, text
    return name, rest


@dataclass(frozen=True, slots=True)
class SubtitleSnapshot:
    text: str
    timestamp_ms: int | None
    speaker: str | None = None

    @property
    def identity(self) -> tuple[int | None, str | None, str]:
        """Stable marker used by the live reader to avoid replaying a frame."""
        return self.timestamp_ms, self.speaker, self.text


def validate_state_url(url: str) -> str:
    """Require the local VI Translator state endpoint; reject remote URLs."""
    value = url.strip()
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.port != 8790
        or parsed.path != "/state"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("VI Translator URL must be the local http://127.0.0.1:8790/state endpoint")
    return value


def parse_state(data: object) -> SubtitleSnapshot | None:
    """Extract visible Thai text and an optional speaker from a state payload."""
    if not isinstance(data, dict):
        return None
    shown = data.get("shown")
    if not isinstance(shown, dict):
        return None
    subtitles = shown.get("subtitles")
    if not isinstance(subtitles, dict):
        return None
    segments = subtitles.get("segments")
    if not isinstance(segments, list):
        return None

    text_parts: list[str] = []
    speaker: str | None = None
    for segment in segments:
        if not isinstance(segment, (list, tuple)) or not segment:
            continue
        value = segment[0]
        if not isinstance(value, str):
            continue
        style = segment[1] if len(segment) > 1 else None
        if isinstance(style, str) and style.startswith("name:"):
            if speaker is None and not "".join(text_parts).strip():
                candidate, rest = _split_speaker_prefix(value)
                if candidate is not None:
                    speaker = candidate
                    if rest:
                        text_parts.append(rest)
                else:
                    speaker = value.strip().rstrip(":：").strip() or None
            continue
        text_parts.append(value)

    text = re.sub(r"\s+", " ", "".join(text_parts)).strip()
    prefix, body = _split_speaker_prefix(text)
    if prefix is not None and (
        speaker is None or prefix.casefold() == speaker.casefold()
    ):
        speaker = speaker or prefix
        text = body
    if not text or not any("\u0e00" <= char <= "\u0e7f" for char in text):
        return None

    raw_timestamp = subtitles.get("at")
    try:
        timestamp_ms = int(raw_timestamp) if raw_timestamp is not None else None
    except (TypeError, ValueError):
        timestamp_ms = None

    return SubtitleSnapshot(text=text[:900], timestamp_ms=timestamp_ms, speaker=speaker)


class VITranslatorStateClient:
    """Small read-only HTTP client restricted to the VI Translator loopback URL."""

    def __init__(self, url: str = DEFAULT_STATE_URL, timeout_seconds: float = 1.0) -> None:
        self.url = validate_state_url(url)
        self.timeout_seconds = timeout_seconds

    def fetch(self) -> SubtitleSnapshot | None:
        request = Request(
            self.url,
            headers={"Cache-Control": "no-store", "User-Agent": "ThaiSubtitleReader/0.1"},
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            payload = response.read(MAX_STATE_BYTES + 1)
        if len(payload) > MAX_STATE_BYTES:
            raise ValueError("VI Translator state payload is larger than 1 MiB")
        data = json.loads(payload.decode("utf-8-sig"))
        return parse_state(data)
