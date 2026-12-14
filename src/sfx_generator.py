import os
import wave
import numpy as np

SAMPLE_RATE = 44100


def _write_wav(path: str, samples: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    peak = np.max(np.abs(samples)) if samples.size else 1.0
    if peak > 0:
        samples = samples / peak * 0.88
    pcm = np.int16(np.clip(samples, -1.0, 1.0) * 32767)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def ensure_sfx_assets(sfx_dir: str = "assets/sfx") -> dict[str, str]:
    """Genera los 4 archivos .wav de ingeniería/HUD si aún no existen en disco."""
    paths = {
        "whoosh": os.path.join(sfx_dir, "whoosh.wav"),
        "impact": os.path.join(sfx_dir, "impact.wav"),
        "click": os.path.join(sfx_dir, "click.wav"),
        "riser": os.path.join(sfx_dir, "riser.wav"),
    }
    rng = np.random.default_rng(42)

    # 1. WHOOSH METÁLICO (0.38s) - para punch_in y cambios de escena
    if not os.path.exists(paths["whoosh"]):
        dur = 0.38
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        env = np.sin(np.pi * (t / dur)) ** 1.6
        noise = rng.normal(0, 1, t.shape)
        # Filtro paso-banda simple por diferencia + resonancia metálica
        metal = np.sin(2 * np.pi * (320 - 180 * (t / dur)) * t) * 0.35
        filtered = np.convolve(noise, np.ones(18) / 18, mode="same") - np.convolve(noise, np.ones(90) / 90, mode="same")
        _write_wav(paths["whoosh"], (filtered * 1.4 + metal) * env)

    # 2. IMPACTO GRAVE (0.55s) - para shake_hit y revelaciones clave
    if not os.path.exists(paths["impact"]):
        dur = 0.55
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        freq = 120 * np.exp(-9.5 * t) + 34
        phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        sub = np.tanh(1.8 * np.sin(phase)) * np.exp(-6.2 * t)
        punch = rng.normal(0, 0.5, t.shape) * np.exp(-38.0 * t)
        _write_wav(paths["impact"], sub + punch)

    # 3. CLIC MECÁNICO HUD (0.09s) - para pointer_label
    if not os.path.exists(paths["click"]):
        dur = 0.09
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        env = np.exp(-65.0 * t)
        ping = np.sin(2 * np.pi * 2450 * t) + 0.6 * np.sin(2 * np.pi * 4100 * t)
        snap = rng.normal(0, 0.7, t.shape) * np.exp(-140.0 * t)
        _write_wav(paths["click"], (ping * 0.7 + snap) * env)

    # 4. RISER DE TENSIÓN (0.90s) - para cierre o clímax
    if not os.path.exists(paths["riser"]):
        dur = 0.90
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        env = (t / dur) ** 2.2 * np.exp(-12.0 * np.maximum(0, t - (dur - 0.06)))
        freq = 140 + 520 * (t / dur) ** 2
        phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        tone = np.sin(phase) + 0.35 * np.sin(2 * phase)
        _write_wav(paths["riser"], tone * env)

    return paths


if __name__ == "__main__":
    generated = ensure_sfx_assets()
    print("SFX generados:", generated)
