"""Procedural soundtrack: an original music bed + transition whooshes, mixed under narration."""

import math
import random
import wave
from array import array
from pathlib import Path

SAMPLE_RATE = 24000
BPM = 100.0
# A minor -> F -> C -> G, two bars each.
CHORDS = [
    (110.00, 130.81, 164.81),
    (87.31, 110.00, 130.81),
    (130.81, 164.81, 196.00),
    (98.00, 123.47, 146.83),
]


def _read_mono(path: Path) -> array:
    with wave.open(str(path), "rb") as r:
        if r.getsampwidth() != 2 or r.getnchannels() != 1 or r.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Expected 24 kHz mono 16-bit WAV: {path}")
        data = array("h")
        data.frombytes(r.readframes(r.getnframes()))
    return data


def _music_bed(n: int, rng: random.Random) -> list[float]:
    beat = 60.0 / BPM
    bar = beat * 4
    out = [0.0] * n
    two_pi = 2.0 * math.pi
    for i in range(n):
        t = i / SAMPLE_RATE
        chord = CHORDS[int(t / (bar * 2)) % len(CHORDS)]
        beat_pos = (t % beat) / beat
        tau_beat = t % beat
        # Kick with pitch drop; also drives sidechain ducking of the pad.
        kick_env = math.exp(-22.0 * tau_beat)
        kick_phase = two_pi * (48.0 * tau_beat + 9.0 * (1 - math.exp(-30.0 * tau_beat)))
        kick = 0.55 * kick_env * math.sin(kick_phase)
        duck = 1.0 - 0.6 * math.exp(-6.0 * tau_beat)
        pad = 0.0
        for f in chord:
            pad += math.sin(two_pi * f * t) + 0.35 * math.sin(two_pi * f * 2.003 * t)
        pad *= 0.07 * duck * (0.85 + 0.15 * math.sin(two_pi * 0.25 * t))
        # Eighth-note pluck arpeggio.
        eighth = beat / 2
        step = int(t / eighth)
        tau8 = t - step * eighth
        note = chord[step % 3] * 4
        pluck = 0.16 * math.exp(-9.0 * tau8) * math.sin(two_pi * note * t)
        # Off-beat hats.
        hat = 0.0
        if 0.5 <= beat_pos < 0.58:
            hat = 0.05 * math.exp(-60.0 * (tau_beat - beat * 0.5)) * (rng.random() * 2 - 1)
        out[i] = kick + pad + pluck + hat
    # Fade in/out.
    fade = int(0.8 * SAMPLE_RATE)
    for i in range(min(fade, n)):
        g = i / fade
        out[i] *= g
        out[n - 1 - i] *= g
    return out


def _whoosh(out: list[float], center_s: float, rng: random.Random, gain: float = 0.22) -> None:
    half = int(0.22 * SAMPLE_RATE)
    c = int(center_s * SAMPLE_RATE)
    lp = 0.0
    for k in range(-half, half):
        i = c + k
        if 0 <= i < len(out):
            x = (k + half) / (2 * half)
            env = math.sin(math.pi * x) ** 2
            alpha = 0.04 + 0.5 * x  # filter opens as the whoosh passes
            lp += alpha * ((rng.random() * 2 - 1) - lp)
            out[i] += gain * env * lp


def _hit(out: list[float], at_s: float, gain: float = 0.5) -> None:
    """Short impact (sub drop + bright ping) for animation beats."""
    start = int(at_s * SAMPLE_RATE)
    phase = 0.0
    for k in range(int(0.45 * SAMPLE_RATE)):
        i = start + k
        if i >= len(out):
            break
        t = k / SAMPLE_RATE
        phase += 2 * math.pi * (45.0 + 90.0 * math.exp(-18.0 * t)) / SAMPLE_RATE
        ping = 0.25 * math.exp(-14.0 * t) * math.sin(2 * math.pi * 1318.5 * t)
        out[i] += gain * (math.exp(-8.0 * t) * math.sin(phase) + ping)


def mix_soundtrack(
    narration_wav: Path,
    out_path: Path,
    total_seconds: float,
    transition_times: list[float],
    hit_times: list[float] | None = None,
    music: bool = True,
    seed: int = 7,
    sections: list[tuple[float, float]] | None = None,
) -> Path:
    """``sections`` is ``(start_seconds, music_level)`` per scene: the bed rises and falls with the arc."""
    rng = random.Random(seed)
    voice = _read_mono(narration_wav)
    n = max(int(total_seconds * SAMPLE_RATE), len(voice))
    bed = _music_bed(n, rng) if music else [0.0] * n
    for t in transition_times:
        _whoosh(bed, t, rng)
    for t in hit_times or []:
        _hit(bed, t)

    # Duck music under narration (20 ms RMS follower, smoothed).
    block = int(0.02 * SAMPLE_RATE)
    env = 0.0
    section_level = sections[0][1] if sections else 1.0
    mixed = array("h", bytes(2 * n))
    for b0 in range(0, n, block):
        seg = voice[b0 : b0 + block]
        rms = math.sqrt(sum(s * s for s in seg) / len(seg)) / 32768.0 if len(seg) else 0.0
        target = 1.0 if rms > 0.01 else 0.0
        env += (target - env) * (0.5 if target > env else 0.08)
        level = 1.0
        if sections:
            now = b0 / SAMPLE_RATE
            target_level = next((lv for st, lv in reversed(sections) if st <= now), sections[0][1])
            section_level += (target_level - section_level) * 0.02  # ~1 s glide between stages
            level = section_level
        music_gain = (0.55 - 0.33 * env) * level
        for i in range(b0, min(b0 + block, n)):
            v = (voice[i] / 32768.0) if i < len(voice) else 0.0
            s = v * 0.95 + bed[i] * music_gain
            s = math.tanh(s * 1.1)
            mixed[i] = int(max(-1.0, min(1.0, s)) * 32767)

    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(mixed.tobytes())
    return out_path
