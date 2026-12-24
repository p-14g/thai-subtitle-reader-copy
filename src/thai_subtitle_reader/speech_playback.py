"""Match playback loudness across voices and improve subtitle intelligibility."""

from functools import lru_cache
from io import BytesIO
import wave

import numpy as np
from scipy.signal import butter, iirpeak, lfilter, sosfilt


# Active-speech RMS measured from the Voice_actor clip โต๊ะพันธมิตร22.
TARGET_RMS = 10 ** (-16.9 / 20)
MAX_GAIN = 10 ** (9 / 20)
PEAK_KNEE = 10 ** (-3 / 20)
PEAK_CEILING = 10 ** (-1 / 20)


@lru_cache(maxsize=8)
def _filters(sample_rate: int):
    high_pass = butter(2, 75, btype="highpass", fs=sample_rate, output="sos")
    presence = iirpeak(min(2800, sample_rate * 0.35), Q=0.85, fs=sample_rate)
    return high_pass, presence


def shape_playback_wav(wav_bytes: bytes) -> bytes:
    """Adjust 16-bit PCM playback in place in time, preserving every frame."""
    with wave.open(BytesIO(wav_bytes), "rb") as source:
        if source.getsampwidth() != 2 or source.getnframes() == 0:
            return wav_bytes
        params = source.getparams()
        audio = np.frombuffer(source.readframes(params.nframes), dtype="<i2")
    pcm = audio.astype(np.float64).reshape(-1, params.nchannels) / 32768

    high_pass, (presence_b, presence_a) = _filters(params.framerate)
    filtered = sosfilt(high_pass, pcm, axis=0)
    filtered += (10 ** (1.8 / 20) - 1) * lfilter(presence_b, presence_a, filtered, axis=0)

    frame_length = max(1, params.framerate // 20)
    starts = np.arange(0, len(filtered), frame_length)
    lengths = np.diff(starts, append=len(filtered))
    power = np.mean(filtered ** 2, axis=1)
    mean_power = np.add.reduceat(power, starts) / lengths
    threshold = max(0.005 ** 2, float(mean_power.max()) * 0.15 ** 2)
    active = mean_power >= threshold
    if not active.any():
        return wav_bytes
    rms = np.sqrt(np.average(mean_power[active], weights=lengths[active]))
    filtered *= min(TARGET_RMS / rms, MAX_GAIN)

    # Leave natural dynamics below the knee and softly limit highest peaks.
    peaks = np.abs(filtered) > PEAK_KNEE
    width = PEAK_CEILING - PEAK_KNEE
    peak_values = filtered[peaks]
    filtered[peaks] = np.sign(peak_values) * (
        PEAK_KNEE + width * np.tanh((np.abs(peak_values) - PEAK_KNEE) / width)
    )

    output = BytesIO()
    with wave.open(output, "wb") as destination:
        destination.setparams(params)
        destination.writeframes(np.rint(filtered * 32768).astype("<i2").tobytes())
    return output.getvalue()
