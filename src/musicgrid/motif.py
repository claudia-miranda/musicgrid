"""Motivic cells in symbolic music: find where a cell returns, and how.

A *cell* is a short run of consecutive notes in one voice. Bach reuses cells
under a small set of transformations, which this module searches for:

* ``T``  transposition: the same intervals from a new starting note
* ``I``  inversion: the intervals turned upside down
* ``R``  retrograde: the notes in reverse order
* ``RI`` retrograde inversion
* time scaling: augmentation (x2) and diminution (x1/2) of the rhythm

Intervals are counted in *scale steps* by default, because Bach transposes and
inverts within the key (a major third may come back as a minor third). Each
match records how many intervals differ from an exact transformation, since
Bach also bends cells to fit the harmony.

Everything here works on notes, not audio. Audio comes in through a score
(MIDI) or, later, a transcription by Basic Pitch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TRANSFORMS = ("T", "I", "R", "RI")
TRANSFORM_NAMES = {"T": "transposed", "I": "inverted", "R": "retrograde", "RI": "retrograde inversion"}

# Pitch class (relative to the tonic) -> scale degree 0-6 in a major key.
# Chromatic notes are spelled the way they usually arise in a major-key piece:
# raised 1, 4 and 5 (C#, F#, G# in C) and lowered 3 and 7 (Eb, Bb in C).
DEGREE_OF_PC = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 5, 10: 6, 11: 6}


@dataclass(frozen=True)
class SNote:
    """A score note. Times are in quarter-note beats."""

    onset: float
    duration: float
    pitch: int  # MIDI
    voice: int = 0


def diatonic_number(pitch: int, tonic: int = 0) -> int:
    """Scale-step position of a MIDI pitch (7 steps per octave)."""
    octave, pc = divmod(pitch - tonic, 12)
    return 7 * octave + DEGREE_OF_PC[pc]


@dataclass
class Score:
    voices: list[list[SNote]]
    beats_per_bar: float = 4.0
    tonic: int = 0  # pitch class of the home key (major)
    title: str = ""
    seconds_per_beat: float = 0.5

    def bar_beat(self, onset: float) -> str:
        """'bar:beat' label, both 1-based: '1:1.25' is the second sixteenth of bar 1."""
        bar, beat = divmod(onset, self.beats_per_bar)
        return f"{int(bar) + 1}:{beat + 1:g}"

    def beat_of(self, bar: int, beat: float) -> float:
        """Inverse of ``bar_beat``: 1-based bar and beat to beats from the start."""
        return (bar - 1) * self.beats_per_bar + (beat - 1)

    @property
    def end(self) -> float:
        return max(n.onset + n.duration for v in self.voices for n in v)


def load_midi(path: str | Path, tonic: int = 0) -> Score:
    """Read a MIDI file with one voice per track (as LilyPond/Mutopia write them).

    Each voice is made monophonic: where several notes start together, the top
    note is kept in the highest voice and the bottom note in the others.
    """
    import mido

    mid = mido.MidiFile(str(path))
    tpb = mid.ticks_per_beat
    beats_per_bar, tempo = 4.0, 500_000
    voices = []
    for track in mid.tracks:
        t, active, notes = 0, {}, []
        for msg in track:
            t += msg.time
            if msg.type == "time_signature":
                beats_per_bar = msg.numerator * 4 / msg.denominator
            elif msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                active[msg.note] = t
            elif msg.type in ("note_off", "note_on") and msg.note in active:
                start = active.pop(msg.note)
                notes.append((start / tpb, (t - start) / tpb, msg.note))
        if notes:
            voices.append(notes)
    out = []
    for v, notes in enumerate(voices):
        by_onset: dict[float, tuple] = {}
        for onset, dur, pitch in sorted(notes):
            keep = by_onset.get(onset)
            if keep is None or (pitch > keep[2] if v == 0 else pitch < keep[2]):
                by_onset[onset] = (onset, dur, pitch)
        out.append([SNote(round(o, 4), round(d, 4), p, v) for o, d, p in sorted(by_onset.values())])
    return Score(out, beats_per_bar, tonic, Path(path).stem, tempo / 1e6)


# ------------------------------------------------------------------ cells


@dataclass(frozen=True)
class Cell:
    """Shape of a cell: steps between notes and inter-onset times."""

    steps: tuple[int, ...]  # scale steps (or semitones) between successive notes
    iois: tuple[float, ...]  # time from each note to the next, in beats

    @classmethod
    def from_notes(cls, notes: list[SNote], tonic: int = 0, chromatic: bool = False) -> "Cell":
        h = [n.pitch if chromatic else diatonic_number(n.pitch, tonic) for n in notes]
        return cls(tuple(np.diff(h).tolist()), tuple(np.round(np.diff([n.onset for n in notes]), 4).tolist()))

    def __len__(self) -> int:
        return len(self.steps) + 1

    def transform(self, kind: str, scale: float = 1.0) -> "Cell":
        steps, iois = self.steps, self.iois
        if kind in ("I", "RI"):
            steps = tuple(-s for s in steps)
        if kind in ("R", "RI"):
            steps, iois = tuple(-s for s in reversed(steps)), tuple(reversed(iois))
        return Cell(steps, tuple(i * scale for i in iois))


@dataclass
class Occurrence:
    voice: int
    start: int  # index of the first note in the voice
    length: int
    transform: str  # T, I, R, RI
    scale: float  # 1 = same rhythm, 2 = augmentation, 0.5 = diminution
    shift: int  # scale steps from the seed's first note to this one's (for T)
    mismatches: int  # intervals that differ from the exact transformation
    onset: float = 0.0
    end: float = 0.0
    notes: list[SNote] = field(default_factory=list)
    cell: str = ""  # which named cell this is an occurrence of
    free_step: int | None = None  # actual size of a free interval (seed allowed it to vary)
    seed_step: int | None = None  # that interval's size in the seed
    on_metre: bool = True  # starts at the same point in the bar as the seed (see find_occurrences)

    @property
    def is_seed(self) -> bool:
        return self.transform == "T" and self.shift == 0 and self.scale == 1 and self.mismatches == 0

    def tag(self) -> str:
        """Short tag such as 'a', 'aI', 'bR x2', 'a~' (altered)."""
        t = self.cell + ("" if self.transform == "T" else self.transform)
        t += {2.0: "×2", 0.5: "×½"}.get(self.scale, "")
        if self.free_step is not None and self.free_step != self.seed_step:
            t += "*"
        return t + ("~" if self.mismatches else "")

    def label(self) -> str:
        parts = [TRANSFORM_NAMES[self.transform]]
        if self.scale == 2:
            parts.append("augmented")
        elif self.scale == 0.5:
            parts.append("diminished")
        if self.free_step is not None and self.free_step != self.seed_step:
            parts.append(f"final interval now {interval_name(self.free_step)} (was {interval_name(self.seed_step)})")
        if self.mismatches:
            parts.append(f"{self.mismatches} interval{'s' if self.mismatches > 1 else ''} altered")
        return ", ".join(parts)


def interval_name(steps: int) -> str:
    """Name of a diatonic interval given in scale steps, e.g. -4 -> 'a fifth down'."""
    names = ["unison", "second", "third", "fourth", "fifth", "sixth", "seventh", "octave"]
    n = abs(steps)
    name = names[n] if n < len(names) else f"{n + 1}th"
    article = "an" if name[0] in "aeiou" else "a"
    return name if steps == 0 else f"{article} {name} {'up' if steps > 0 else 'down'}"


def find_occurrences(
    score: Score,
    seed: Cell,
    seed_first_pitch: int | None = None,
    transforms: tuple[str, ...] = TRANSFORMS,
    scales: tuple[float, ...] = (0.5, 1.0, 2.0),
    max_mismatch: int | None = None,
    max_step_error: int = 1,
    chromatic: bool = False,
    free_last: bool = False,
    prune: bool = True,
    seed_onset: float | None = None,
    metre_period: float | None = None,
) -> list[Occurrence]:
    """Every place a transformed version of ``seed`` appears in the score.

    A window matches when its rhythm equals the transformed rhythm exactly and
    at most ``max_mismatch`` of its intervals differ, each by at most
    ``max_step_error`` steps. Where windows overlap with the same transform,
    the one with fewer mismatches wins. By default one altered interval is
    allowed per four intervals, so short cells must match exactly (a 4-note
    cell with one free interval matches too much by chance).

    ``free_last`` lets the seed's final interval take any size (rhythm and the
    other intervals must still match). Bach does this with the subject's middle
    cell in Invention No. 1, whose closing leap changes from statement to
    statement. In a retrograde the free interval comes first.

    ``seed_onset`` (the seed's first onset, in beats) marks each match as on or
    off the metre. A match is on the metre when it starts at the same point
    within a ``metre_period`` (default: half a bar) as the seed does, with that
    offset doubled for an augmentation and halved for a diminution. In a
    stepwise sequence the same intervals can be read from several starting
    notes, and pruning prefers the reading that keeps the seed's metric
    position. Off-metre matches are kept when nothing better overlaps them.
    """
    k = len(seed)
    if max_mismatch is None:
        max_mismatch = (k - 1) // 4
    first_h = None if seed_first_pitch is None else diatonic_number(seed_first_pitch, score.tonic)
    period = metre_period or score.beats_per_bar / 2
    found: list[Occurrence] = []
    for v, notes in enumerate(score.voices):
        h = np.array([n.pitch if chromatic else diatonic_number(n.pitch, score.tonic) for n in notes])
        on = np.array([n.onset for n in notes])
        steps, iois = np.diff(h), np.round(np.diff(on), 4)
        for i in range(len(notes) - k + 1):
            win_steps, win_iois = steps[i : i + k - 1], iois[i : i + k - 1]
            for kind in transforms:
                for s in scales:
                    target = seed.transform(kind, s)
                    if not np.allclose(win_iois, target.iois, atol=1e-3):
                        continue
                    err = np.abs(win_steps - np.array(target.steps))
                    free = None
                    if free_last and k > 2:
                        free = k - 2 if kind in ("T", "I") else 0
                        err[free] = 0
                    if err.max(initial=0) > max_step_error or (err > 0).sum() > max_mismatch:
                        continue
                    shift = int(h[i] - first_h) if first_h is not None else 0
                    o = Occurrence(v, i, k, kind, s, shift, int((err > 0).sum()), float(on[i]),
                                   float(on[i + k - 1] + notes[i + k - 1].duration), notes[i : i + k])
                    if free is not None:
                        o.free_step, o.seed_step = int(win_steps[free]), int(target.steps[free])
                    if seed_onset is not None:
                        off = (on[i] - (seed_onset % period) * s) % period
                        o.on_metre = bool(min(off, period - off) < 1e-3)
                    found.append(o)
    return _prune(found) if prune else found


def find_cells(score: Score, cells: dict[str, tuple], **kw) -> list[Occurrence]:
    """Search for several named cells at once.

    ``cells`` maps a name to (cell shape, first pitch of the seed) or to
    (cell shape, first pitch, options), where options are extra arguments for
    ``find_occurrences`` for that cell only, e.g. ``{"free_last": True}`` or
    ``{"seed_onset": 0.25}``. Matches of different cells compete for the same
    notes: exact matches beat altered ones, then matches on the seed's metric
    position beat those off it, then longer cells beat shorter ones.
    """
    found = []
    for name, spec in cells.items():
        cell, first = spec[0], spec[1]
        opts = {**kw, **(spec[2] if len(spec) > 2 else {})}
        for o in find_occurrences(score, cell, first, prune=False, **opts):
            o.cell = name
            found.append(o)
    return _prune(found)


def _prune(occ: list[Occurrence]) -> list[Occurrence]:
    """Drop a match if a better one in the same voice overlaps it."""
    varied = lambda o: o.free_step is not None and o.free_step != o.seed_step
    order = sorted(occ, key=lambda o: (o.mismatches, not o.on_metre, varied(o), -o.length, o.scale != 1, TRANSFORMS.index(o.transform)))
    kept: list[Occurrence] = []
    taken: dict[int, set[int]] = {}
    for o in order:
        span = set(range(o.start, o.start + o.length))
        used = taken.setdefault(o.voice, set())
        if len(span & used) > 1:  # cells may chain through one shared note, no more
            continue
        kept.append(o)
        used |= span
    return sorted(kept, key=lambda o: (o.onset, o.voice))


def seed_from_score(score: Score, voice: int, start_beat: float, n_notes: int) -> tuple[Cell, list[SNote]]:
    """The cell of ``n_notes`` notes in ``voice`` starting at ``start_beat``."""
    notes = score.voices[voice]
    i = next(j for j, n in enumerate(notes) if n.onset >= start_beat - 1e-6)
    cell_notes = notes[i : i + n_notes]
    return Cell.from_notes(cell_notes, score.tonic), cell_notes


def coverage(score: Score, occ: list[Occurrence]) -> float:
    """Fraction of all notes that belong to some occurrence of the cell."""
    total = sum(len(v) for v in score.voices)
    covered = {(o.voice, o.start + j) for o in occ for j in range(o.length)}
    return len(covered) / total


# --------------------------------------------------------- making variants


def realise(cell: Cell, first: SNote, tonic: int = 0, key_pcs: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)) -> list[SNote]:
    """Turn a cell shape back into notes, in the key, starting from ``first``."""
    scale = sorted({(tonic + pc) % 12 for pc in key_pcs})
    h0 = diatonic_number(first.pitch, tonic)

    def pitch_of(h: int) -> int:
        octave, deg = divmod(h, 7)
        return tonic + 12 * octave + (scale[deg] - tonic) % 12

    hs = np.cumsum([h0, *cell.steps])
    times = np.cumsum([first.onset, *cell.iois])
    dur = min(cell.iois) if cell.iois else first.duration
    return [SNote(float(t), float(dur), int(pitch_of(int(h))), first.voice) for t, h in zip(times, hs)]


def synth(notes: list[SNote], seconds_per_beat: float = 0.5, sr: int = 44_100) -> np.ndarray:
    """A plain plucked-string sound for listening to cells (mono float32)."""
    if not notes:
        return np.zeros(0, dtype=np.float32)
    end = max(n.onset + n.duration for n in notes) * seconds_per_beat + 0.6
    out = np.zeros(int(end * sr) + 1)
    for n in notes:
        f = 440.0 * 2 ** ((n.pitch - 69) / 12)
        length = int((n.duration * seconds_per_beat + 0.35) * sr)
        t = np.arange(length) / sr
        tone = sum(np.sin(2 * np.pi * f * k * t) * (0.6**k) for k in range(1, 6))
        env = np.exp(-t * 3.0) * np.clip(t / 0.004, 0, 1)
        a = int(n.onset * seconds_per_beat * sr)
        out[a : a + length] += 0.15 * tone * env
    peak = np.abs(out).max()
    return (out / peak * 0.9 if peak > 0 else out).astype(np.float32)
