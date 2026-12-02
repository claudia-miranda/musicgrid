"""Synthetic, copyright-free demo songs.

Two short songs that share the vi–I–V–II progression a semitone apart, the
same relationship as the Wonderwall / Boulevard of Broken Dreams idea:

* ``demo_a``: F#m – A – E – B at 88 BPM
* ``demo_b``: Fm – Ab – Eb – Bb at 82 BPM

Each is written as separate stems (drums, bass, guitar, vocals), so the whole
pipeline can be tried without separating real recordings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .audio import SR, Song
from .harmony import Chord, parse_chord

PROGRESSION_A = ["F#m", "A", "E", "B"]
PROGRESSION_B = ["Fm", "Ab", "Eb", "Bb"]


def _env(n: int, attack: float = 0.01, release: float = 0.08, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    a = np.clip(t / attack, 0, 1)
    r = np.clip((n / sr - t) / release, 0, 1)
    return a * r


def _tone(freq: float, n: int, harmonics: int = 1, vibrato: float = 0.0, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    phase = 2 * np.pi * freq * t + (vibrato * np.sin(2 * np.pi * 5.5 * t) if vibrato else 0)
    return sum(np.sin(k * phase) / k for k in range(1, harmonics + 1))


def _midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _place(buf: np.ndarray, x: np.ndarray, at: int) -> None:
    end = min(at + len(x), len(buf))
    if end > at:
        buf[at:end] += x[: end - at]


def make_song(
    progression: list[str], bpm: float, n_bars: int = 8, lead_in: float = 0.5, seed: int = 0, sr: int = SR
) -> tuple[dict[str, torch.Tensor], list[tuple[float, float, int]]]:
    """Render stems and return them with the melody as (start, end, midi) notes."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    total = int((lead_in + (n_bars + 1) * 4 * beat) * sr)
    drums, bass, guitar, vocals = (np.zeros(total) for _ in range(4))
    melody = []
    chords: list[Chord] = [parse_chord(c) for c in progression]
    contour = [0, 1, 2, 1]  # chord-tone index per beat: root, third, fifth, third

    def at(t: float) -> int:
        return int(round(t * sr))

    for bar in range(n_bars + 1):  # one extra bar so the last bar has an end boundary
        chord = chords[bar % len(chords)]
        root_midi = 36 + (chord.root - 4) % 12 + 4  # bass between E2 and D#3
        for b in range(4):
            t0 = lead_in + (bar * 4 + b) * beat
            n_beat = int(beat * sr)
            # drums: kick on 1 and 3 (accent on 1), snare on 2 and 4, eighth hats
            if b in (0, 2):
                n = int(0.25 * sr)
                tt = np.arange(n) / sr
                kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)
                _place(drums, kick * (1.0 if b == 0 else 0.7), at(t0))
            else:
                n = int(0.18 * sr)
                snare = rng.standard_normal(n) * np.exp(-np.arange(n) / sr * 25) * 0.4
                _place(drums, snare, at(t0))
            for h in (0.0, 0.5):
                n = int(0.04 * sr)
                _place(drums, rng.standard_normal(n) * np.exp(-np.arange(n) / sr * 120) * 0.08, at(t0 + h * beat))
            if bar == n_bars:
                continue
            # bass: root on every beat
            _place(bass, 0.5 * _tone(_midi_hz(root_midi), n_beat, 3) * _env(n_beat), at(t0))
            # guitar: strummed triad in the C4 octave
            strum = sum(_tone(_midi_hz(60 + pc - (12 if pc > 7 else 0)), n_beat, 4) for pc in chord.pcs)
            _place(guitar, 0.12 * strum * _env(n_beat, 0.005, 0.15), at(t0))
            # vocals: chord tones with a little vibrato, around A4
            pcs = chord.pcs
            midi = 64 + (pcs[contour[b]] - 4) % 12
            n_note = int(0.9 * beat * sr)
            _place(vocals, 0.3 * _tone(_midi_hz(midi), n_note, 2, vibrato=0.3) * _env(n_note, 0.03, 0.1), at(t0))
            melody.append((t0, t0 + 0.9 * beat, midi))

    stems = {
        name: torch.from_numpy(np.stack([x, x]).astype(np.float32))
        for name, x in (("drums", drums), ("bass", bass), ("guitar", guitar), ("vocals", vocals))
    }
    return stems, melody


def write_demo_songs(root: str | Path = "work") -> list[Path]:
    root = Path(root)
    paths = []
    for name, prog, bpm, seed in (("demo_a", PROGRESSION_A, 88.0, 1), ("demo_b", PROGRESSION_B, 82.0, 2)):
        stems, _ = make_song(prog, bpm, seed=seed)
        song = Song(root / name, stems)
        song.save_stems()
        paths.append(song.path)
    return paths
