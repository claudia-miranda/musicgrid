"""Beat and bar tracking, and the time grid that songs are cut into.

The grid is stored as bar boundaries (in seconds). Every bar can be split into
``subdivision`` equal cells, so ``subdivision=2`` gives half-bars and
``subdivision=beats_per_bar`` gives beats. All block operations index cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    bar_times: np.ndarray
    beats_per_bar: int = 4
    subdivision: int = 1

    def __post_init__(self) -> None:
        self.bar_times = np.asarray(self.bar_times, dtype=float)
        if self.bar_times.ndim != 1 or len(self.bar_times) < 2:
            raise ValueError("need at least two bar boundaries")
        if np.any(np.diff(self.bar_times) <= 0):
            raise ValueError("bar boundaries must be strictly increasing")
        if self.subdivision < 1 or self.beats_per_bar < 1:
            raise ValueError("subdivision and beats_per_bar must be >= 1")

    @property
    def n_bars(self) -> int:
        return len(self.bar_times) - 1

    @property
    def n_cells(self) -> int:
        return self.n_bars * self.subdivision

    @property
    def boundaries(self) -> np.ndarray:
        """Cell boundaries in seconds, length ``n_cells + 1``."""
        s = self.subdivision
        frac = np.arange(s) / s
        starts = self.bar_times[:-1, None] + np.diff(self.bar_times)[:, None] * frac[None, :]
        return np.append(starts.ravel(), self.bar_times[-1])

    def cell(self, i: int) -> tuple[float, float]:
        if not 0 <= i < self.n_cells:
            raise IndexError(f"cell {i} outside grid of {self.n_cells} cells")
        b = self.boundaries
        return float(b[i]), float(b[i + 1])

    def is_bar_start(self, i: int) -> bool:
        return i % self.subdivision == 0

    def with_subdivision(self, subdivision: int) -> "Grid":
        return Grid(self.bar_times, self.beats_per_bar, subdivision)

    def refine(self, factor: int) -> "Grid":
        """Make the grid ``factor`` times finer (bars -> half-bars with factor=2)."""
        return self.with_subdivision(self.subdivision * factor)

    @property
    def tempo(self) -> float:
        """Median tempo in beats per minute."""
        return float(60.0 * self.beats_per_bar / np.median(np.diff(self.bar_times)))

    def to_dict(self) -> dict:
        return {
            "bar_times": [round(float(t), 6) for t in self.bar_times],
            "beats_per_bar": self.beats_per_bar,
            "subdivision": self.subdivision,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Grid":
        return cls(np.asarray(d["bar_times"]), d.get("beats_per_bar", 4), d.get("subdivision", 1))


def estimate_downbeat_phase(cues: list[np.ndarray], beats_per_bar: int) -> int:
    """Pick which beat starts the bar: the phase where the cues are strongest.

    Each cue is one value per beat (e.g. kick-drum accent, amount of harmonic
    change). Cues are standardised and summed. A deliberately simple heuristic;
    it can be overridden on the command line when it guesses wrong.
    """
    total = np.zeros(len(cues[0]))
    for c in cues:
        c = np.asarray(c, dtype=float)
        total += (c - c.mean()) / (c.std() + 1e-9)
    scores = [total[p::beats_per_bar].mean() for p in range(beats_per_bar)]
    return int(np.argmax(scores))


def _at_beats(x: np.ndarray, beats: np.ndarray, width: int = 2) -> np.ndarray:
    """Max of a frame-level curve in a small window around each beat."""
    return np.array([x[max(b - width, 0) : b + width + 1].max(initial=0.0) for b in beats])


def _repair_start(beats: np.ndarray, onset_env: np.ndarray, tol: float = 0.2) -> np.ndarray:
    """Fix the start of the beat list, where trackers are least reliable.

    Drops leading beats that are off the regular pulse, then walks backwards
    one period at a time while there is still an onset where a beat should be.
    """
    period = float(np.median(np.diff(beats)))
    beats = list(beats)
    while len(beats) > 2 and abs((beats[1] - beats[0]) - period) > tol * period:
        beats.pop(0)
    w = max(int(tol * period), 1)
    floor = 0.3 * np.median(onset_env[beats])
    while True:
        guess = int(round(beats[0] - period))
        if guess - w < 0:
            break
        window = onset_env[guess - w : guess + w + 1]
        if window.max() < floor:
            break
        beats.insert(0, guess - w + int(window.argmax()))
    return np.asarray(beats, dtype=int)


def track(
    y: np.ndarray,
    sr: int,
    beats_per_bar: int = 4,
    downbeat_phase: int | None = None,
    hop_length: int = 512,
    y_kick: np.ndarray | None = None,
    y_harmonic: np.ndarray | None = None,
) -> Grid:
    """Track beats with librosa and group them into bars.

    ``y`` is mono audio for beat tracking (drums + bass stems work best).
    Downbeats use two cues when given: low-frequency onsets in ``y_kick``
    (the drum stem) and chroma change in ``y_harmonic`` (chords tend to change
    on the bar line). The partial bar at the end of the song is dropped.
    """
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop_length, trim=False)
    beats = np.asarray(beats, dtype=int)
    # drop beats before the music starts / after it ends
    active = _at_beats(onset_env, beats, 4) > 0.1 * onset_env.max()
    if active.any():
        first, last = np.argmax(active), len(active) - np.argmax(active[::-1])
        beats = beats[first:last]
    if len(beats) < beats_per_bar + 1:
        raise ValueError(f"only {len(beats)} beats found; need at least {beats_per_bar + 1}")
    beats = _repair_start(beats, onset_env)

    if downbeat_phase is None:
        cues = []
        S = np.abs(librosa.stft(y if y_kick is None else y_kick, n_fft=2048, hop_length=hop_length))
        low = librosa.fft_frequencies(sr=sr, n_fft=2048) < 150
        flux = np.r_[0.0, np.maximum(np.diff(np.log1p(S[low]), axis=1), 0).sum(axis=0)]
        cues.append(_at_beats(flux, beats))
        if y_harmonic is not None:
            chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr, hop_length=hop_length)
            sync = librosa.util.sync(chroma, beats, aggregate=np.median)  # segment before each beat, then per beat
            sync = sync / (np.linalg.norm(sync, axis=0, keepdims=True) + 1e-9)
            change = 1.0 - np.sum(sync[:, 1:] * sync[:, :-1], axis=0)  # cosine distance across each beat
            cues.append(change[: len(beats)] if len(change) >= len(beats) else np.r_[change, np.zeros(len(beats) - len(change))])
        downbeat_phase = estimate_downbeat_phase(cues, beats_per_bar)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
    bar_times = beat_times[downbeat_phase::beats_per_bar]
    return Grid(bar_times, beats_per_bar)
