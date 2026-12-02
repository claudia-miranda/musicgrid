"""Notes, keys and chords.

* ``extract_notes`` turns a stem into note events with Spotify's Basic Pitch
  (or librosa's pYIN as a light monophonic fallback).
* ``estimate_key`` uses Krumhansl–Kessler key profiles.
* ``detect_chords`` reads the chords an accompaniment stem is playing.
* ``suggest_chords`` proposes chords to harmonise a vocal line: each grid cell
  is scored against candidate chords in the key (diatonic chords plus common
  pop borrowings such as V/V and bVII), and a Viterbi pass picks a path that
  prefers changing chord on the bar line and falling-fifth root motion.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .grid import Grid

SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
QUALITIES = {"maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6)}
SUFFIX = {"maj": "", "min": "m", "dim": "dim"}

# Krumhansl & Kessler (1982) probe-tone profiles.
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Candidate chords for harmonising a melody, relative to the major-mode tonic:
# (offset, quality, roman numeral, prior weight).
CANDIDATES = [
    (0, "maj", "I", 1.0),
    (2, "min", "ii", 0.8),
    (4, "min", "iii", 0.5),
    (5, "maj", "IV", 1.0),
    (7, "maj", "V", 1.0),
    (9, "min", "vi", 0.95),
    (11, "dim", "vii°", 0.2),
    (2, "maj", "II", 0.45),   # V/V
    (4, "maj", "III", 0.45),  # V/vi
    (9, "maj", "VI", 0.3),    # V/ii
    (10, "maj", "bVII", 0.4),  # borrowed from mixolydian / minor
    (5, "min", "iv", 0.3),    # borrowed from minor
]


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int  # MIDI note number
    amplitude: float = 1.0


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class 0-11
    mode: str  # "major" | "minor"

    @property
    def major_tonic(self) -> int:
        """Tonic of the major key with the same notes (relative major)."""
        return self.tonic if self.mode == "major" else (self.tonic + 3) % 12

    @property
    def prefers_flats(self) -> bool:
        return self.major_tonic in (5, 10, 3, 8, 1, 6)  # F Bb Eb Ab Db Gb

    def name(self) -> str:
        names = FLATS if self.prefers_flats else SHARPS
        return f"{names[self.tonic]} {self.mode}"

    def transpose(self, semitones: int) -> "Key":
        return Key((self.tonic + semitones) % 12, self.mode)


@dataclass(frozen=True)
class Chord:
    root: int
    quality: str

    @property
    def pcs(self) -> tuple[int, ...]:
        return tuple((self.root + i) % 12 for i in QUALITIES[self.quality])

    def name(self, flats: bool = False) -> str:
        return (FLATS if flats else SHARPS)[self.root] + SUFFIX[self.quality]

    def transpose(self, semitones: int) -> "Chord":
        return Chord((self.root + semitones) % 12, self.quality)


def parse_chord(name: str) -> Chord:
    """Parse names like 'F#m', 'Bb', 'Bdim'."""
    for q, suf in sorted(SUFFIX.items(), key=lambda kv: -len(kv[1])):
        if suf and name.endswith(suf):
            root, quality = name[: -len(suf)], q
            break
    else:
        root, quality = name, "maj"
    pc = SHARPS.index(root) if root in SHARPS else FLATS.index(root)
    return Chord(pc, quality)


# --------------------------------------------------------------------- notes


def extract_notes(path: str | Path, backend: str = "basic-pitch") -> list[Note]:
    """Transcribe an audio file (typically the vocal stem) into notes."""
    if backend == "basic-pitch":
        try:
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import predict
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "Basic Pitch is not installed (pip install 'musicgrid[notes]'); "
                "or use backend='pyin'"
            ) from e
        _, _, events = predict(str(path), ICASSP_2022_MODEL_PATH)
        return sorted(Note(float(s), float(e), int(p), float(a)) for s, e, p, a, *_ in events)
    if backend == "pyin":
        return _pyin_notes(path)
    raise ValueError(f"unknown backend {backend!r}")


def _pyin_notes(path: str | Path, min_dur: float = 0.08) -> list[Note]:
    import librosa

    y, sr = librosa.load(str(path), sr=22_050, mono=True)
    hop = 256
    f0, voiced, prob = librosa.pyin(y, fmin=65.0, fmax=1050.0, sr=sr, hop_length=hop)
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    midi = np.where(voiced, np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))), -1).astype(int)
    notes, i = [], 0
    while i < len(midi):
        if midi[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(midi) and midi[j + 1] == midi[i]:
            j += 1
        start, end = float(times[i]), float(times[j]) + hop / sr
        if end - start >= min_dur:
            notes.append(Note(start, end, int(midi[i]), float(np.nanmean(prob[i : j + 1]))))
        i = j + 1
    return notes


def pitch_class_histograms(notes: list[Note], boundaries: np.ndarray, onset_boost: float = 0.5) -> np.ndarray:
    """Duration x amplitude weighted pitch-class profile for each grid cell.

    Notes that start near the beginning of a cell (on the strong beat) get
    extra weight, as they shape the harmony more than passing notes.
    """
    n = len(boundaries) - 1
    H = np.zeros((n, 12))
    for note in notes:
        lo = max(np.searchsorted(boundaries, note.start, side="right") - 1, 0)
        hi = min(np.searchsorted(boundaries, note.end, side="left"), n)
        for c in range(lo, hi):
            a, b = boundaries[c], boundaries[c + 1]
            overlap = min(note.end, b) - max(note.start, a)
            if overlap <= 0:
                continue
            w = overlap * note.amplitude
            if a <= note.start < a + 0.15 * (b - a):
                w *= 1.0 + onset_boost
            H[c, note.pitch % 12] += w
    return H


def estimate_key(profile: np.ndarray) -> tuple[Key, float]:
    """Best-correlating key for a 12-bin pitch-class profile."""
    best, best_r = Key(0, "major"), -np.inf
    for mode, ref in (("major", KK_MAJOR), ("minor", KK_MINOR)):
        for t in range(12):
            r = np.corrcoef(profile, np.roll(ref, t))[0, 1]
            if r > best_r:
                best, best_r = Key(t, mode), r
    return best, float(best_r)


def key_from_audio(y: np.ndarray, sr: int) -> tuple[Key, float]:
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    return estimate_key(chroma.mean(axis=1))


# -------------------------------------------------------------------- chords


def _fit(h: np.ndarray, chord: Chord, scale: set[int] | None) -> float:
    """How well a pitch-class profile (summing to 1) sits on a chord."""
    tones = set(chord.pcs)
    score = 0.0
    for pc in range(12):
        if pc in tones:
            score += h[pc] * (1.2 if pc == chord.root else 1.0)
        elif scale is None or pc in scale:
            score += 0.25 * h[pc]
        else:
            score -= 0.75 * h[pc]
    return score


def _viterbi(emission: np.ndarray, chords: list[Chord], bar_start: np.ndarray) -> list[int]:
    """Best chord path. emission: (cells, chords) log-scores."""
    n, k = emission.shape
    roots = np.array([c.root for c in chords])
    fifth_down = ((roots[:, None] - roots[None, :]) % 12 == 7).astype(float)  # from i to j
    same = np.eye(k)
    score = emission[0].copy()
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        stay = 0.2 if bar_start[t] else 1.5  # changing chord mid-bar is discouraged
        trans = stay * same + 0.3 * fifth_down * (1 - same)
        total = score[:, None] + trans
        back[t] = total.argmax(0)
        score = total.max(0) + emission[t]
    path = [int(score.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]


def _normalise(H: np.ndarray) -> np.ndarray:
    s = H.sum(axis=1, keepdims=True)
    return np.divide(H, s, out=np.zeros_like(H), where=s > 0)


def suggest_chords(
    notes: list[Note], grid: Grid, key: Key | None = None, beta: float = 4.0, top_k: int = 3
) -> dict:
    """Suggest a chord for every cell of the grid to go under a melody."""
    b = grid.boundaries
    H = pitch_class_histograms(notes, b)
    if key is None:
        key, _ = estimate_key(H.sum(axis=0) + 1e-9)
    T = key.major_tonic
    scale = {(T + d) % 12 for d in MAJOR_SCALE}
    chords = [Chord((T + off) % 12, q) for off, q, _, _ in CANDIDATES]
    romans = [r for _, _, r, _ in CANDIDATES]
    log_prior = np.log([p for *_, p in CANDIDATES])
    P = _normalise(H)
    fit = np.array([[_fit(h, c, scale) for c in chords] for h in P])
    emission = beta * fit + log_prior
    bar_start = np.array([grid.is_bar_start(i) for i in range(grid.n_cells)])
    path = _viterbi(emission, chords, bar_start)
    flats = key.prefers_flats
    cells = []
    for i, j in enumerate(path):
        order = np.argsort(-emission[i])[:top_k]
        cells.append(
            {
                "cell": i,
                "start": round(float(b[i]), 3),
                "end": round(float(b[i + 1]), 3),
                "chord": chords[j].name(flats),
                "roman": romans[j],
                "alternatives": [chords[a].name(flats) for a in order if a != j][: top_k - 1],
                "has_melody": bool(H[i].sum() > 0),
            }
        )
    return {"key": key.name(), "cells": cells}


def chroma_per_cell(y: np.ndarray, sr: int, boundaries: np.ndarray, hop_length: int = 2048) -> np.ndarray:
    """Mean CQT chroma of audio inside each grid cell, shape (cells, 12)."""
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    frames = librosa.time_to_frames(boundaries, sr=sr, hop_length=hop_length)
    out = np.zeros((len(boundaries) - 1, 12))
    for i in range(len(out)):
        a, b = frames[i], max(frames[i + 1], frames[i] + 1)
        if a < chroma.shape[1]:
            out[i] = chroma[:, a:b].mean(axis=1)
    return out


def detect_chords(profiles: np.ndarray, grid: Grid, flats: bool = False) -> list[str]:
    """Read the major/minor triads an accompaniment is playing, one per cell.

    ``profiles`` is a (cells, 12) array: ``chroma_per_cell`` of the harmonic
    stems, or ``pitch_class_histograms`` of transcribed notes.
    """
    H = np.asarray(profiles, dtype=float)
    # Chroma is never exactly zero; sharpen it so the strongest notes dominate.
    H = np.maximum(H - H.mean(axis=1, keepdims=True), 0.0)
    chords = [Chord(r, q) for q in ("maj", "min") for r in range(12)]
    P = _normalise(H)
    emission = np.array([[_fit(h, c, None) for c in chords] for h in P]) * 4.0
    bar_start = np.array([grid.is_bar_start(i) for i in range(grid.n_cells)])
    return [chords[j].name(flats) for j in _viterbi(emission, chords, bar_start)]
