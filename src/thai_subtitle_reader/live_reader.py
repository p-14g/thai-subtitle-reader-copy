"""Poll VI Translator's local state and feed new Thai subtitle text to a queue."""

from __future__ import annotations

from threading import Event, Thread
from time import monotonic
from typing import Callable

from .queue_manager import SHORT_CAPTION_LENGTH, SpeechQueue, speech_text_key
from .vi_state_client import SubtitleSnapshot, VITranslatorStateClient


CAPTION_CLEAR_GRACE_SECONDS = 0.45
SHORT_CAPTION_SETTLE_SECONDS = 0.08


class LiveSubtitleReader:
    """Poll, deduplicate, and serialize speech from the local VI Translator API."""

    def __init__(
        self,
        speech_queue: SpeechQueue,
        *,
        client: VITranslatorStateClient | None = None,
        poll_interval_seconds: float = 0.12,
        first_poll_interval_seconds: float | None = None,
        settle_delay_seconds: float = 0.22,
        on_subtitle: Callable[[SubtitleSnapshot], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if first_poll_interval_seconds is not None and first_poll_interval_seconds <= 0:
            raise ValueError("first_poll_interval_seconds must be positive")
        if settle_delay_seconds < 0:
            raise ValueError("settle_delay_seconds must be non-negative")
        self._queue = speech_queue
        self._client = client or VITranslatorStateClient()
        self._poll_interval = poll_interval_seconds
        self._first_poll_interval = first_poll_interval_seconds
        self._settle_delay = settle_delay_seconds
        self._on_subtitle = on_subtitle or (lambda _subtitle: None)
        self._on_error = on_error or (lambda _error: None)
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._queue.start()
        self._thread = Thread(target=self._poll, name="vi-translator-state", daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float | None = 2.0) -> None:
        self._stop.set()
        # Prevent playback of pending jobs even if an HTTP fetch is in flight.
        self._queue.stop(timeout=timeout)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _poll(self) -> None:
        pending: SubtitleSnapshot | None = None
        spoken_text = ""
        changed_at = 0.0
        missing_since: float | None = None
        last_error_message: str | None = None
        first_subtitle_pending = self._first_poll_interval is not None

        def flush(snapshot: SubtitleSnapshot, previous: str) -> str:
            nonlocal first_subtitle_pending
            spoken = self._flush(snapshot, previous)
            if spoken:
                first_subtitle_pending = False
            return spoken

        while not self._stop.is_set():
            try:
                snapshot = self._client.fetch()
                last_error_message = None
                now = monotonic()
                if snapshot is None:
                    if missing_since is None:
                        missing_since = now
                    if pending is not None:
                        if (
                            len(speech_text_key(pending.text)) <= SHORT_CAPTION_LENGTH
                            or now - changed_at >= self._settle_delay
                        ):
                            spoken_text = flush(pending, spoken_text)
                        if now - missing_since >= CAPTION_CLEAR_GRACE_SECONDS:
                            pending, spoken_text = None, ""
                else:
                    if missing_since is not None and now - missing_since >= CAPTION_CLEAR_GRACE_SECONDS:
                        if pending is not None:
                            flush(pending, spoken_text)
                        pending, spoken_text = None, ""
                    missing_since = None
                    if pending is None:
                        pending = snapshot
                        spoken_text = ""
                        changed_at = now
                    elif self._same_caption(pending, snapshot):
                        merged = self._merge_text(pending.text, snapshot.text)
                        if speech_text_key(merged) != speech_text_key(pending.text):
                            changed_at = now
                        pending = SubtitleSnapshot(
                            merged, snapshot.timestamp_ms, snapshot.speaker or pending.speaker
                        )
                    else:
                        same_speaker = (
                            not pending.speaker
                            or not snapshot.speaker
                            or pending.speaker.casefold() == snapshot.speaker.casefold()
                        )
                        if (
                            same_speaker
                            and now - changed_at < self._settle_delay
                            and not pending.text.rstrip().endswith((".", "!", "?", "…", "ฯ"))
                            and min(
                                len(speech_text_key(pending.text)), len(speech_text_key(snapshot.text))
                            ) > SHORT_CAPTION_LENGTH
                        ):
                            merged = self._join_adjacent_text(pending.text, snapshot.text)
                            pending = SubtitleSnapshot(
                                merged,
                                snapshot.timestamp_ms,
                                snapshot.speaker or pending.speaker,
                            )
                            changed_at = now
                        else:
                            flush(pending, spoken_text)
                            pending = snapshot
                            spoken_text = ""
                            changed_at = now

                    if pending is not None:
                        delay = self._settle_delay
                        if len(speech_text_key(pending.text)) <= SHORT_CAPTION_LENGTH:
                            delay = min(delay, SHORT_CAPTION_SETTLE_SECONDS)
                        if monotonic() - changed_at >= delay:
                            spoken_text = flush(pending, spoken_text)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                if message != last_error_message:
                    self._on_error(error)
                    last_error_message = message
            interval = self._poll_interval
            if first_subtitle_pending and self._first_poll_interval is not None:
                interval = self._first_poll_interval
                if pending is not None and missing_since is None and last_error_message is None:
                    remaining = changed_at + self._settle_delay - monotonic()
                    if 0 < remaining < interval:
                        interval = remaining
            self._stop.wait(interval)

    def _flush(self, snapshot: SubtitleSnapshot, spoken_text: str) -> str:
        """Speak the stable full caption or only its newly appended tail."""
        full_text = " ".join(snapshot.text.split())
        full_key = speech_text_key(full_text)
        spoken_key = speech_text_key(spoken_text)
        if not full_key or full_key == spoken_key:
            return spoken_text
        if spoken_key and full_key.startswith(spoken_key):
            delta = full_text[self._prefix_end(full_text, len(spoken_key)):].lstrip(" \t.,!?…:：")
        elif spoken_key and spoken_key.startswith(full_key):
            return spoken_text
        else:
            delta = full_text
        if delta:
            self._on_subtitle(SubtitleSnapshot(full_text, snapshot.timestamp_ms, snapshot.speaker))
            self._queue.submit(
                delta, snapshot.speaker,
                new_short_caption=not spoken_key and len(full_key) <= SHORT_CAPTION_LENGTH,
                caption_timestamp_ms=snapshot.timestamp_ms,
            )
        return full_text

    @classmethod
    def _same_caption(cls, previous: SubtitleSnapshot, current: SubtitleSnapshot) -> bool:
        if previous.speaker and current.speaker and previous.speaker.casefold() != current.speaker.casefold():
            return False
        if previous.timestamp_ms is not None and previous.timestamp_ms == current.timestamp_ms:
            return True
        left, right = speech_text_key(previous.text), speech_text_key(current.text)
        if left == right:
            return True
        if min(len(left), len(right)) >= 4 and (left.startswith(right) or right.startswith(left)):
            return True
        overlap = cls._overlap_length(left, right)
        return overlap >= 8 and overlap * 2 >= min(len(left), len(right))

    @classmethod
    def _merge_text(cls, previous: str, current: str) -> str:
        previous, current = " ".join(previous.split()), " ".join(current.split())
        left, right = speech_text_key(previous), speech_text_key(current)
        if not left or right.startswith(left):
            return current
        if left.startswith(right):
            return previous
        overlap = cls._overlap_length(left, right)
        if overlap >= 8 and overlap * 2 >= min(len(left), len(right)):
            return previous + current[cls._prefix_end(current, overlap):]
        # Treat a non-overlapping revision as a correction of this caption.
        return current

    @classmethod
    def _join_adjacent_text(cls, previous: str, current: str) -> str:
        previous, current = " ".join(previous.split()), " ".join(current.split())
        if current.startswith(previous):
            return current
        if previous.startswith(current):
            return previous
        overlap = cls._overlap_length(previous, current)
        if overlap >= 3:
            return previous + current[overlap:]
        return f"{previous} {current}".strip()

    @staticmethod
    def _prefix_end(text: str, length: int) -> int:
        for index, char in enumerate(text, 1):
            length -= len(speech_text_key(char))
            if length <= 0:
                return index
        return len(text)

    @staticmethod
    def _overlap_length(previous: str, current: str) -> int:
        for overlap in range(min(len(previous), len(current)), 2, -1):
            if previous.endswith(current[:overlap]):
                return overlap
        return 0
