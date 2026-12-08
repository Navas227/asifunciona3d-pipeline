import asyncio
import os
from typing import Optional

import edge_tts
from moviepy.editor import AudioFileClip
import numpy as np
from scipy import signal
from scipy.io import wavfile

VOICE_NAME = "es-ES-AlvaroNeural"
VOICE_RATE = "+12%"
SAMPLE_RATE = 44100


async def _synthesize_edge_tts_async(
    text: str,
    out_mp3_path: str,
    voice: str = VOICE_NAME,
    rate: str = VOICE_RATE,
) -> list[dict]:
    """Stream edge-tts audio to MP3 and collect WordBoundary timestamps in seconds."""
    communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
    word_timings: list[dict] = []

    with open(out_mp3_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            chunk_type = chunk.get("type")
            if chunk_type == "audio":
                audio_file.write(chunk["data"])
            elif chunk_type == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                word_timings.append(
                    {
                        "word": chunk["text"],
                        "start": start_s,
                        "end": start_s + max(dur_s, 0.05),
                    }
                )

    return word_timings


def _fallback_word_timings(text: str, duration: float) -> list[dict]:
    """Distribute words evenly over duration if WordBoundary metadata is absent."""
    words = [w for w in text.strip().split() if w]
    if not words or duration <= 0:
        return []
    step = duration / len(words)
    return [
        {
            "word": word,
            "start": idx * step,
            "end": (idx + 1) * step,
        }
        for idx, word in enumerate(words)
    ]


def synthesize_narration(
    text: str,
    out_mp3_path: str,
    voice: str = VOICE_NAME,
    rate: str = VOICE_RATE,
) -> tuple[str, list[dict], float]:
    """
    Generate Spanish narration MP3 with edge-tts and return (path, word_timings, duration_s).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_mp3_path)), exist_ok=True)
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("El texto de narración está vacío.")

    word_timings = asyncio.run(
        _synthesize_edge_tts_async(clean_text, out_mp3_path, voice=voice, rate=rate)
    )

    clip = AudioFileClip(out_mp3_path)
    try:
        duration = float(clip.duration or 0.0)
    finally:
        clip.close()

    if not word_timings:
        word_timings = _fallback_word_timings(clean_text, duration)

    return out_mp3_path, word_timings, duration


def _to_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Convert mono float32 signal to stereo (N, 2) with optional pan in [-1, 1]."""
    pan_clamped = float(np.clip(pan, -1.0, 1.0))
    left_gain = np.sqrt(0.5 * (1.0 - pan_clamped))
    right_gain = np.sqrt(0.5 * (1.0 + pan_clamped))
    stereo = np.column_stack((mono * left_gain, mono * right_gain))
    return stereo.astype(np.float32)


def synth_clack(
    duration: float = 0.16,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Synthesize a crisp metallic mechanical clack impact (stereo float32)."""
    n_samples = max(int(duration * sr), 1)
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(seed)

    # Inharmonic metallic modes with rapid decay
    modes = (
        (920.0, 42.0, 0.45),
        (1680.0, 58.0, 0.35),
        (2850.0, 75.0, 0.25),
        (4620.0, 110.0, 0.18),
    )
    body = np.zeros(n_samples, dtype=np.float64)
    for freq, decay, amp in modes:
        body += amp * np.sin(2.0 * np.pi * freq * t) * np.exp(-decay * t)

    # Low punch thud
    thud = 0.45 * np.sin(2.0 * np.pi * 155.0 * t * np.exp(-14.0 * t)) * np.exp(-32.0 * t)

    # Short metallic transient burst
    noise = rng.standard_normal(n_samples)
    sos = signal.butter(3, [1200.0, 7500.0], btype="bandpass", fs=sr, output="sos")
    transient = signal.sosfilt(sos, noise) * np.exp(-95.0 * t) * 0.6

    mono = body + thud + transient
    attack_len = min(int(0.002 * sr), n_samples)
    if attack_len > 1:
        mono[:attack_len] *= np.linspace(0.0, 1.0, attack_len)

    peak = np.max(np.abs(mono)) or 1.0
    mono = (mono / peak) * 0.85
    return _to_stereo(mono)


def synth_whoosh(
    duration: float = 0.48,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = 101,
) -> np.ndarray:
    """Synthesize a kinetic air-sweep whoosh transition (stereo float32)."""
    n_samples = max(int(duration * sr), 1)
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(seed)

    noise = rng.standard_normal(n_samples)
    sos_low = signal.butter(2, [180.0, 900.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(2, [700.0, 2600.0], btype="bandpass", fs=sr, output="sos")
    sos_high = signal.butter(2, [1800.0, 5200.0], btype="bandpass", fs=sr, output="sos")

    band_low = signal.sosfilt(sos_low, noise)
    band_mid = signal.sosfilt(sos_mid, noise)
    band_high = signal.sosfilt(sos_high, noise)

    u = t / max(duration, 1e-6)
    w_low = np.sin(np.pi * np.clip(u * 1.15, 0.0, 1.0)) ** 1.4
    w_mid = np.sin(np.pi * u) ** 1.8
    w_high = np.sin(np.pi * np.clip((u - 0.15) / 0.85, 0.0, 1.0)) ** 2.0

    envelope = np.sin(np.pi * u) ** 1.3
    mono = (0.55 * w_low * band_low + 0.75 * w_mid * band_mid + 0.50 * w_high * band_high) * envelope

    peak = np.max(np.abs(mono)) or 1.0
    mono = (mono / peak) * 0.72
    return _to_stereo(mono)


def synth_hiss(
    duration: float = 0.52,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = 202,
) -> np.ndarray:
    """Synthesize a pressurized pneumatic steam/air hiss (stereo float32)."""
    n_samples = max(int(duration * sr), 1)
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(seed)

    noise = rng.standard_normal(n_samples)
    sos_hp = signal.butter(3, 2800.0, btype="highpass", fs=sr, output="sos")
    sos_peak = signal.butter(2, [4200.0, 7200.0], btype="bandpass", fs=sr, output="sos")

    filtered = 0.65 * signal.sosfilt(sos_hp, noise) + 0.45 * signal.sosfilt(sos_peak, noise)
    attack = np.minimum(t / 0.025, 1.0)
    decay = np.exp(-4.8 * t)
    fade_out = np.minimum((duration - t) / 0.04, 1.0)
    mono = filtered * attack * decay * np.maximum(fade_out, 0.0)

    peak = np.max(np.abs(mono)) or 1.0
    mono = (mono / peak) * 0.58
    return _to_stereo(mono)


def synth_ambient_drone(
    duration: float,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = 303,
) -> np.ndarray:
    """Synthesize a deep sub-bass technological ambient drone (stereo float32)."""
    n_samples = max(int(duration * sr), 1)
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(seed)

    lfo_a = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.18 * t)
    lfo_b = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.11 * t + 1.1)

    sub = 0.65 * np.sin(2.0 * np.pi * 55.0 * t)
    detuned = 0.35 * np.sin(2.0 * np.pi * 55.35 * t + 0.4 * np.sin(2.0 * np.pi * 0.15 * t))
    fifth = 0.28 * lfo_a * np.sin(2.0 * np.pi * 82.41 * t)
    octave = 0.22 * lfo_b * np.sin(2.0 * np.pi * 110.0 * t)

    air = rng.standard_normal(n_samples)
    sos_lp = signal.butter(3, 180.0, btype="lowpass", fs=sr, output="sos")
    rumble = 0.45 * signal.sosfilt(sos_lp, air)

    mono = sub + detuned + fifth + octave + rumble

    fade_s = min(0.6, duration * 0.2)
    fade_n = max(int(fade_s * sr), 1)
    if fade_n * 2 < n_samples:
        mono[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
        mono[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    peak = np.max(np.abs(mono)) or 1.0
    mono = (mono / peak) * 0.22
    return _to_stereo(mono)


def save_wav(audio_array: np.ndarray, wav_path: str, sr: int = SAMPLE_RATE) -> str:
    """Write float32 [-1, 1] audio array to a 16-bit PCM WAV file."""
    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    clipped = np.clip(audio_array, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(wav_path, sr, pcm16)
    return wav_path
