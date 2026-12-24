"""A serialized speech queue with recent-subtitle duplicate suppression."""

from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Callable
from unicodedata import category


PreparedSpeech = Callable[[Event], None]
SHORT_CAPTION_LENGTH = 8
SHORT_REPEAT_WITHOUT_TIMESTAMP_SECONDS = 0.8
DEFAULT_STALE_SECONDS = 6.0


def speech_text_key(text: str) -> str:
    """Ignore formatting and punctuation while keeping Thai vowel and tone marks."""
    return "".join(char for char in text.casefold() if category(char)[0] in "LMN")


@dataclass(frozen=True, slots=True)
class SpeechJob:
    text: str
    speaker: str | None
    normalized_text: str
    submitted_at: float


@dataclass(frozen=True, slots=True)
class SpeechStats:
    pending: int
    generating: bool
    prepared: int
    playing: bool
    played: int
    dropped: int
    duplicates: int
    synthesis_ms: float | None
    queue_to_play_ms: float | None


class SpeechQueue:
    """Serialize playback and drop repeated or stale pending lines.

    Engines providing prepare_speech can synthesize one line ahead while the
    playback worker plays the current line.
    """

    def __init__(
        self,
        speak: Callable[[str, str | None], None],
        *,
        duplicate_window_seconds: float = 8.0,
        max_pending: int = 4,
        stale_after_seconds: float = DEFAULT_STALE_SECONDS,
        on_error: Callable[[Exception], None] | None = None,
        prepare_speech: Callable[[str, str | None], PreparedSpeech | None] | None = None,
    ) -> None:
        if duplicate_window_seconds < 0:
            raise ValueError("duplicate_window_seconds must be non-negative")
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        if stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be positive")

        self._speak = speak
        self._prepare_speech = prepare_speech
        self._duplicate_window = duplicate_window_seconds
        self._stale_after = stale_after_seconds
        self._queue: Queue[SpeechJob] = Queue(maxsize=max_pending)
        self._on_error = on_error or (lambda _error: None)
        self._stop = Event()
        self._submit_lock = Lock()
        self._worker: Thread | None = None
        self._player: Thread | None = None
        self._prepared: Queue[tuple[SpeechJob, PreparedSpeech]] = Queue(maxsize=1)
        self._playback_idle = Event()
        self._playback_idle.set()
        self._recent_subtitles: dict[tuple[str, str, int | None], float] = {}
        self._stats_lock = Lock()
        self._generating = False
        self._ready_count = 0
        self._playing = False
        self._played = 0
        self._dropped = 0
        self._duplicates = 0
        self._synthesis_ms: float | None = None
        self._queue_to_play_ms: float | None = None

    def start(self) -> None:
        if any(thread and thread.is_alive() for thread in (self._worker, self._player)):
            return
        self._stop.clear()
        if self._prepare_speech is not None:
            self._player = Thread(target=self._play, name="speech-playback", daemon=True)
            self._player.start()
        self._worker = Thread(target=self._run, name="speech-queue", daemon=True)
        self._worker.start()

    def submit(
        self, text: str, speaker: str | None = None, *,
        new_short_caption: bool = False, caption_timestamp_ms: int | None = None,
    ) -> bool:
        clean_text = " ".join(text.split())
        normalized = speech_text_key(clean_text)
        if not normalized or self._stop.is_set():
            return False

        with self._submit_lock:
            if self._stop.is_set():
                return False

            now = monotonic()
            self._recent_subtitles = {
                previous: submitted_at
                for previous, submitted_at in self._recent_subtitles.items()
                if now - submitted_at <= self._duplicate_window
            }
            # The live reader has already rejected refreshes of the same
            # visible caption. A new short reply may have exactly the same text.
            short_event = new_short_caption and len(normalized) <= SHORT_CAPTION_LENGTH
            timestamp = caption_timestamp_ms if short_event else None
            duplicate_key = ((speaker or "").strip().casefold(), normalized, timestamp)
            duplicate_window = self._duplicate_window
            if short_event and timestamp is None:
                duplicate_window = min(duplicate_window, SHORT_REPEAT_WITHOUT_TIMESTAMP_SECONDS)
            previous = self._recent_subtitles.get(duplicate_key)
            if previous is not None and now - previous <= duplicate_window:
                with self._stats_lock:
                    self._duplicates += 1
                return False

            job = SpeechJob(clean_text, speaker, normalized, now)
            try:
                self._queue.put_nowait(job)
            except Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                    with self._stats_lock:
                        self._dropped += 1
                except Empty:
                    pass
                self._queue.put_nowait(job)

            self._recent_subtitles[duplicate_key] = now
            return True

    def pending_count(self) -> int:
        return self._queue.qsize()

    def waiting_for_playback_count(self) -> int:
        """Include captions already taken out of the input queue for prefetch."""
        with self._stats_lock:
            return self._queue.qsize() + int(self._generating) + self._ready_count

    def stats(self) -> SpeechStats:
        with self._stats_lock:
            return SpeechStats(
                self._queue.qsize(), self._generating, self._ready_count, self._playing,
                self._played, self._dropped, self._duplicates,
                self._synthesis_ms, self._queue_to_play_ms,
            )

    def _stale(self, job: SpeechJob) -> bool:
        # Keep a lone waiting reply even if the previous speech is long.
        # Skip old unplayed work only when several newer captions are waiting.
        return self._queue.qsize() >= 2 and monotonic() - job.submitted_at >= self._stale_after

    def _drop_stale(self, job: SpeechJob) -> bool:
        if not self._stale(job):
            return False
        with self._stats_lock:
            self._dropped += 1
        return True

    def stop(self, *, timeout: float | None = 2.0) -> None:
        with self._submit_lock:
            self._stop.set()
            while True:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except Empty:
                    break
        deadline = None if timeout is None else monotonic() + timeout
        for thread in (self._worker, self._player):
            if thread and thread.is_alive():
                remaining = None if deadline is None else max(0.0, deadline - monotonic())
                thread.join(timeout=remaining)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except Empty:
                continue
            handed_off = False
            try:
                if self._stop.is_set():
                    continue
                if self._drop_stale(job):
                    continue
                if self._prepare_speech is None:
                    self._play_job(job, lambda _stopped: self._speak(job.text, job.speaker))
                else:
                    started = monotonic()
                    with self._stats_lock:
                        self._generating = True
                    try:
                        prepared = self._prepare_speech(job.text, job.speaker)
                    finally:
                        with self._stats_lock:
                            self._generating = False
                    if prepared is not None:
                        with self._stats_lock:
                            self._synthesis_ms = (monotonic() - started) * 1000
                            self._ready_count += 1
                        try:
                            handed_off = self._submit_prepared(job, prepared)
                        finally:
                            if not handed_off:
                                with self._stats_lock:
                                    self._ready_count -= 1
            except Exception as error:  # Keep the worker alive after a TTS failure.
                self._on_error(error)
            finally:
                if not handed_off:
                    self._queue.task_done()

    def _submit_prepared(self, job: SpeechJob, prepared: PreparedSpeech) -> bool:
        while not self._stop.is_set():
            if self._drop_stale(job):
                return False
            if self._playback_idle.wait(0.05):
                with self._submit_lock:
                    if self._stop.is_set():
                        return False
                    if self._drop_stale(job):
                        return False
                    self._playback_idle.clear()
                    self._prepared.put_nowait((job, prepared))
                return True
        return False

    def _play_job(self, job: SpeechJob, prepared: PreparedSpeech) -> None:
        with self._stats_lock:
            self._playing = True
            self._queue_to_play_ms = (monotonic() - job.submitted_at) * 1000
        try:
            prepared(self._stop)
            if not self._stop.is_set():
                with self._stats_lock:
                    self._played += 1
        finally:
            with self._stats_lock:
                self._playing = False

    def _play(self) -> None:
        while True:
            try:
                job, prepared = self._prepared.get(timeout=0.05)
            except Empty:
                if self._stop.is_set():
                    return
                continue
            try:
                with self._stats_lock:
                    self._ready_count -= 1
                if not self._stop.is_set() and not self._drop_stale(job):
                    self._play_job(job, prepared)
            except Exception as error:
                self._on_error(error)
            finally:
                self._prepared.task_done()
                self._queue.task_done()
                self._playback_idle.set()
