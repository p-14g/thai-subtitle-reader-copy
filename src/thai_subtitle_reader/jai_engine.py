"""Local JaiTTS generation and synchronous Windows audio playback."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import random
import sys
import tempfile
import wave
from threading import Event, Lock, RLock
from typing import TYPE_CHECKING, Callable, NamedTuple

from .voice_profiles import VoiceProfile, VoiceProfileStore
from .pronunciation import PronunciationDictionary
from .queue_manager import PreparedSpeech, speech_text_key
from .speech_playback import shape_playback_wav

if TYPE_CHECKING:
    from torch import Tensor


MODE_STEPS = {"Fast Mode": 8, "Balanced Mode": 16, "Story Mode": 32}
SHORT_SPEECH_MIN_PEAK = 0.02
PROTECTED_SPEECH_LENGTH = 24


class _ReferenceAudio(NamedTuple):
    waveform: Tensor
    sample_rate: int
    text: str
    original_seconds: float


class JaiTtsEngine:
    """Lazy-load the locally installed JaiTTS pipeline and speak one line."""

    def __init__(
        self,
        mode: str = "Balanced Mode",
        voice_store: VoiceProfileStore | None = None,
        pronunciation_dictionary: PronunciationDictionary | None = None,
    ) -> None:
        if mode not in MODE_STEPS:
            raise ValueError(f"Unknown JaiTTS mode: {mode}")
        self.mode = mode
        self.playback_speed = 1.0
        self.project_root = Path(__file__).resolve().parents[2]
        self.work_dir = self.project_root / "work"
        self.model_dir = self.work_dir / "models" / "jaitts"
        self.source_dir = self.work_dir / "sources" / "thonburian-tts"
        self.voice_store = voice_store or VoiceProfileStore(self.project_root)
        self.pronunciation_dictionary = pronunciation_dictionary
        self._pipeline = None
        self._cached_reference = lru_cache(maxsize=64)(self._load_reference)
        self._synthesis_lock = RLock()
        self._playback_lock = Lock()
        self._warmed_up_modes: set[str] = set()
        self._pending_jobs_provider: Callable[[], int] = lambda: 0

    def set_mode(self, mode: str) -> None:
        if mode not in MODE_STEPS:
            raise ValueError(f"Unknown JaiTTS mode: {mode}")
        self.mode = mode

    def set_playback_speed(self, speed: float) -> None:
        if not 0.7 <= speed <= 1.5:
            raise ValueError("Playback speed must be between 0.7x and 1.5x")
        self.playback_speed = speed

    def set_pending_jobs_provider(self, provider: Callable[[], int]) -> None:
        self._pending_jobs_provider = provider

    def prepare(self) -> None:
        with self._synthesis_lock:
            self._prepare()

    def _prepare(self) -> None:
        if self._pipeline is not None:
            return
        checkpoint = self.model_dir / "model.pt"
        vocab = self.model_dir / "vocab.txt"
        for required in (checkpoint, vocab):
            if not required.is_file():
                raise FileNotFoundError(f"Required local JaiTTS file not found: {required}")
        if not self.source_dir.is_dir():
            raise FileNotFoundError(f"JaiTTS inference source not found: {self.source_dir}")

        cache_dir = self.work_dir / "cache" / "cached_path"
        temp_dir = self.work_dir / "tmp"
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("CACHED_PATH_CACHE_ROOT", str(cache_dir))
        os.environ.setdefault("WANDB_MODE", "disabled")
        # Scope temporary files to this project process instead of the user profile.
        os.environ["TEMP"] = str(temp_dir)
        os.environ["TMP"] = str(temp_dir)
        tempfile.tempdir = str(temp_dir)
        for stream in (sys.stdout, sys.stderr):
            if stream is not None and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except (OSError, ValueError):
                    pass
        if str(self.source_dir) not in sys.path:
            sys.path.insert(0, str(self.source_dir))

        import imageio_ffmpeg
        import torch
        from pydub import AudioSegment
        from flowtts.inference import AudioConfig, FlowTTSPipeline, ModelConfig

        AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_config = ModelConfig(
            language="th",
            model_type="F5",
            checkpoint=str(checkpoint),
            vocab_file=str(vocab),
            device=device,
            use_ema=True,
        )
        audio_config = AudioConfig(nfe_step=MODE_STEPS[self.mode], cfg_strength=2.0)
        self._pipeline = FlowTTSPipeline(
            model_config=model_config,
            audio_config=audio_config,
            temp_dir=str(self.work_dir / "results" / "jai-temp"),
        )

    def _load_reference(self, path: Path, text: str, _mtime_ns: int, _size: int) -> _ReferenceAudio:
        """Run FlowTTS's existing reference cleanup once per version of a clip."""
        import torchaudio
        from flowtts.infer.utils_infer import preprocess_ref_audio_text
        from flowtts.inference import remove_silence_edges
        from pydub import AudioSegment

        audio = AudioSegment.from_file(path)
        duration = min(float(audio.duration_seconds), 12.0)
        trimmed = self._pipeline._process_audio_silence(audio)
        trimmed = remove_silence_edges(trimmed) + AudioSegment.silent(
            duration=self._pipeline.audio_config.silence_padding,
        )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            trimmed.export(temporary, format="wav").close()
            reference, text = preprocess_ref_audio_text(str(temporary), text, show_info=lambda _: None)
            try:
                waveform, sample_rate = torchaudio.load(reference)
            finally:
                Path(reference).unlink(missing_ok=True)
        finally:
            temporary.unlink(missing_ok=True)
        return _ReferenceAudio(waveform, sample_rate, text, duration)

    def _reference(self, profile: VoiceProfile) -> _ReferenceAudio:
        path = Path(profile.reference_audio)
        stamp = path.stat()
        return self._cached_reference(path, profile.reference_text, stamp.st_mtime_ns, stamp.st_size)

    def _render(self, text: str, reference: _ReferenceAudio, speed: float = 1.0) -> bytes:
        import soundfile as sf
        from f5_tts.model.utils import seed_everything
        from flowtts.infer.utils_infer import chunk_text, infer_batch_process

        waveform, sample_rate, ref_text, _ = reference
        config = self._pipeline.audio_config
        model = self._pipeline.model
        seed = self._pipeline.model_config.seed
        model.seed = seed if seed != -1 else random.randrange(4294967295)
        seed_everything(model.seed)
        seconds = waveform.shape[-1] / sample_rate
        max_chars = int(len(ref_text.encode("utf-8")) / seconds * (22 - seconds))
        batches = chunk_text(text, max_chars=max_chars)
        # The single-chunk path runs the same sampler and vocoder without an
        # executor or the unused spectrogram copy back from CUDA.
        single = len(batches) == 1
        generated = infer_batch_process(
            (waveform, sample_rate), ref_text, batches, model.ema_model, model.vocoder,
            mel_spec_type=model.mel_spec_type, progress=None,
            target_rms=config.target_rms, cross_fade_duration=config.cross_fade_duration,
            nfe_step=config.nfe_step, cfg_strength=config.cfg_strength, sway_sampling_coef=0.0,
            speed=speed, device=model.device, streaming=single, chunk_size=sys.maxsize,
        )
        audio, rate, *_ = next(generated)
        if audio is None:
            raise ValueError("JaiTTS did not generate any audio")
        output = BytesIO()
        sf.write(output, audio, rate, format="WAV", subtype="PCM_16")
        return output.getvalue()

    def warmup(self) -> None:
        """Run one silent throwaway inference to initialize CUDA/model kernels."""
        with self._synthesis_lock:
            self._warmup()

    def _warmup(self) -> None:
        mode = self.mode
        if mode in self._warmed_up_modes:
            return
        profile = self.voice_store.default_voice()
        self._prepare()
        self._pipeline.audio_config.nfe_step = MODE_STEPS[mode]
        self._render("ทดสอบระบบเสียง", self._reference(profile))
        self._warmed_up_modes.add(mode)

    def speak(self, text: str, speaker: str | None = None) -> None:
        """Generate and play one subtitle synchronously."""
        prepared = self.prepare_speech(text, speaker)
        if prepared is not None:
            prepared(Event())

    def prepare_speech(self, text: str, speaker: str | None = None) -> PreparedSpeech | None:
        """Synthesize a line and retain its playable WAV in memory."""
        return self._prepare_speech(text, speaker, preview=False)

    def preview_text(self, text: str, stopped: Event) -> None:
        prepared = self._prepare_speech(text, None, preview=True)
        if prepared is not None:
            prepared(stopped)

    def _prepare_speech(self, text: str, speaker: str | None, *, preview: bool) -> PreparedSpeech | None:
        if not text.strip():
            return None
        if not preview and self.pronunciation_dictionary is not None:
            text = self.pronunciation_dictionary.apply(text)
            if not speech_text_key(text):
                return None
        with self._synthesis_lock:
            profile = self.voice_store.default_voice() if preview else self.voice_store.for_speaker(speaker)
            self._prepare()
            self._pipeline.audio_config.nfe_step = MODE_STEPS[self.mode]
            reference = self._reference(profile)

            text_length = len(speech_text_key(text))
            short = 0 < text_length <= PROTECTED_SPEECH_LENGTH
            generation_text = text
            generation_speed = 1.0
            if short:
                # JaiTTS estimates duration from the ratio of UTF-8 text
                # lengths. Reserve room for the model's initial pause
                # and the last syllable, especially with fast references.
                if not generation_text.rstrip().endswith((".", "!", "?", "…", "ฯ")):
                    generation_text = generation_text.rstrip() + "."
                # The upstream model overrides its speed when the text is
                # fewer than ten UTF-8 bytes. Punctuation adds no words.
                while len(generation_text.encode("utf-8")) < 10:
                    generation_text += "."
                reference_seconds = reference.original_seconds
                reference_bytes = len(profile.reference_text.strip().encode("utf-8")) + 3
                target_seconds = 0.85 + 0.075 * text_length
                estimated_seconds = (
                    0.9 * reference_seconds * len(generation_text.encode("utf-8")) / reference_bytes
                )
                generation_speed = min(1.0, estimated_seconds / target_seconds)

            original_wav = self._render(generation_text, reference, generation_speed)
            if short:
                peak, active_seconds, tail_seconds = self._wav_activity(original_wav)
                # A single stop consonant or interjection can be voiced for
                # only 100–150 ms. Avoid stretching it into a repeated word.
                minimum_activity = min(
                    0.7, 0.08 + 0.012 * text_length + 0.028 * max(0, text_length - 5)
                )
                too_short = peak < SHORT_SPEECH_MIN_PEAK or active_seconds < minimum_activity
                if too_short or tail_seconds < 0.03:
                    retry_text = generation_text
                    if retry_text.endswith("."):
                        retry_text = retry_text.rstrip(".") + "..."
                        while len(retry_text.encode("utf-8")) < 10:
                            retry_text += "."
                    # Keep the duration estimate stable when only punctuation
                    # changes. Extend slightly only if the first attempt lacks speech.
                    retry_speed = generation_speed * (
                        len(retry_text.encode("utf-8")) / len(generation_text.encode("utf-8"))
                    )
                    if too_short:
                        retry_speed *= 0.85
                    retry_wav = self._render(retry_text, reference, retry_speed)
                    retry_peak, retry_active, retry_tail = self._wav_activity(retry_wav)
                    if (
                        retry_peak >= SHORT_SPEECH_MIN_PEAK
                        and (
                            (too_short and retry_active > active_seconds)
                            or (
                                retry_active >= minimum_activity
                                and tail_seconds < 0.03
                                and retry_tail >= tail_seconds + 0.015
                            )
                        )
                    ):
                        original_wav = retry_wav

            # Keep the original audio so playback speed can respond to new
            # captions arriving after this line finishes synthesizing.
            if short:
                original_wav = self._pad_short_wav(original_wav)

        def play(stopped: Event) -> None:
            import winsound

            with self._playback_lock:
                if stopped.is_set():
                    return
                speed = min(self.playback_speed, 1.0) if short else (
                    self.playback_speed if preview else self._effective_playback_speed(text)
                )
                playback_wav = (
                    original_wav if abs(speed - 1.0) < 0.01
                    else self._time_stretch(original_wav, speed)
                )
                playback_wav = shape_playback_wav(playback_wav)
                if not stopped.is_set():
                    if preview:
                        self._play_preview_wav(playback_wav, stopped)
                    else:
                        winsound.PlaySound(playback_wav, winsound.SND_MEMORY | winsound.SND_NODEFAULT)

        return play

    @staticmethod
    def _wav_activity(wav_bytes: bytes) -> tuple[float, float, float]:
        import numpy as np

        with wave.open(BytesIO(wav_bytes), "rb") as wav:
            sample_rate = wav.getframerate()
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
            channels = wav.getnchannels()
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)
        peak = float(np.max(np.abs(pcm), initial=0))
        block = max(1, sample_rate // 50)
        if len(pcm) < block:
            return peak, 0.0, 0.0
        levels = np.sqrt(np.mean(pcm[:len(pcm) // block * block].reshape(-1, block) ** 2, axis=1))
        active = np.flatnonzero(levels > max(0.0015, float(np.max(levels)) * 0.05))
        if not len(active):
            return peak, 0.0, len(pcm) / sample_rate
        return peak, len(active) * block / sample_rate, max(
            0.0, (len(pcm) - (int(active[-1]) + 1) * block) / sample_rate
        )

    @staticmethod
    def _pad_short_wav(wav_bytes: bytes) -> bytes:
        """Retain speech, add safe playback edges, and lift very quiet words."""
        import numpy as np

        output = BytesIO()
        with wave.open(BytesIO(wav_bytes), "rb") as src, wave.open(output, "wb") as dst:
            dst.setparams(src.getparams())
            frames = src.readframes(src.getnframes())
            rate = src.getframerate()
            frame_size = src.getsampwidth() * src.getnchannels()
            # Remove only long, nearly silent lead-in, keeping 100 ms
            # before the first non-silent sample.
            if src.getsampwidth() == 2:
                pcm = np.frombuffer(frames, dtype="<i2").astype(np.int32).reshape(-1, src.getnchannels())
                audible = np.flatnonzero(np.max(np.abs(pcm), axis=1) > 32)
                if len(audible):
                    trim = max(0, int(audible[0]) - int(rate * 0.1))
                    pcm = pcm[trim:]
                    peak = np.max(np.abs(pcm), initial=0)
                    if 0 < peak < 0.12 * 32768:
                        pcm = np.round(pcm * min(4.0, 0.12 * 32768 / peak))
                    frames = pcm.astype("<i2").tobytes()
            dst.writeframes(b"\0" * (int(rate * 0.06) * frame_size))
            dst.writeframes(frames)
            dst.writeframes(b"\0" * (int(rate * 0.15) * frame_size))
        return output.getvalue()

    def _effective_playback_speed(self, text: str) -> float:
        speed = self.playback_speed
        pending = max(0, self._pending_jobs_provider())
        if len(text) >= 70:
            speed = max(speed, 1.12)
        if len(text) >= 130:
            speed = max(speed, 1.22)
        if pending >= 1:
            speed = max(speed, 1.30)
        if pending >= 2:
            speed = max(speed, 1.40)
        if pending >= 3:
            speed = max(speed, 1.50)
        return min(speed, 1.50)

    @staticmethod
    def _time_stretch(wav_path: Path | bytes, speed: float) -> bytes:
        """Run the playback tempo filter in-process and return a PCM WAV."""
        import av

        output = BytesIO()
        output_samples = 0
        media_input = BytesIO(wav_path) if isinstance(wav_path, bytes) else str(wav_path)
        with av.open(media_input) as source, wave.open(output, "wb") as wav:
            frames = source.decode(audio=0)
            first = next(frames, None)
            if first is None:
                raise ValueError("JaiTTS returned a WAV with no audio frames")
            wav.setparams((len(first.layout.channels), 2, first.sample_rate, 0, "NONE", "not compressed"))
            graph = av.filter.Graph()
            graph.link_nodes(
                graph.add_abuffer(
                    sample_rate=first.sample_rate, format=first.format.name,
                    layout=first.layout.name, time_base=first.time_base,
                ),
                graph.add("atempo", f"{speed:.3f}"),
                graph.add("aformat", "sample_fmts=s16"),
                graph.add("abuffersink"),
            )
            graph.configure()

            def drain() -> None:
                nonlocal output_samples
                while True:
                    try:
                        frame = graph.pull()
                    except (av.error.BlockingIOError, av.error.EOFError):
                        return
                    wav.writeframesraw(frame.to_ndarray().tobytes())
                    output_samples += frame.samples

            graph.push(first)
            drain()
            for frame in frames:
                graph.push(frame)
                drain()
            graph.push(None)
            drain()
        # Very short utterances can fall below the tempo filter's window.
        if output_samples:
            return output.getvalue()
        return wav_path if isinstance(wav_path, bytes) else wav_path.read_bytes()

    def preview_reference(self, profile_id: str, stopped: Event | None = None) -> None:
        """Play a selected reference clip through the same serialized audio lock."""
        profile = self.voice_store.get(profile_id)
        if profile is None:
            raise ValueError("Voice profile is not available")
        reference_audio = Path(profile.reference_audio)
        if not reference_audio.is_file():
            raise FileNotFoundError(f"Voice reference not found: {reference_audio}")
        stop_event = stopped or Event()
        with self._playback_lock:
            if not stop_event.is_set():
                playback_wav = shape_playback_wav(reference_audio.read_bytes())
                self._play_preview_wav(playback_wav, stop_event)

    def _play_preview_wav(self, wav_bytes: bytes, stopped: Event) -> None:
        # winsound requires a file for cancellable, asynchronous previews.
        if stopped.is_set():
            return
        temp_dir = self.work_dir / "tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".wav", dir=temp_dir, delete=False) as stream:
            wav_path = Path(stream.name)
        try:
            wav_path.write_bytes(wav_bytes)
            self._play_preview_file(wav_path, stopped)
        finally:
            wav_path.unlink(missing_ok=True)

    @staticmethod
    def _play_preview_file(wav_path: Path, stopped: Event) -> None:
        """Allow cancelling only a preview while holding the playback lock."""
        import soundfile as sf
        import winsound

        if stopped.is_set():
            return
        duration = sf.info(str(wav_path)).duration
        winsound.PlaySound(
            str(wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
        )
        try:
            stopped.wait(duration + 0.05)
        finally:
            winsound.PlaySound(None, 0)
