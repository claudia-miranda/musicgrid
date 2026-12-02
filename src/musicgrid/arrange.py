"""Blocks and arrangements.

An ``Arrangement`` is a list of slots on an output timeline. Each slot holds
one or more ``Layer``s, and each layer points at one grid cell of one song,
with a choice of stems, a transposition and a gain. So a slot can stack the
vocals of bar 5 of song A over the drums and bass of bar 2 of song B.

Rendering is block by block: every layer is cut out, transposed and
time-stretched to the slot length with Pedalboard, summed, then the slots are
overlap-added with short linear crossfades so contiguous blocks join without
clicks.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .audio import Song
from .pitch import shift


@dataclass
class Layer:
    source: str
    cell: int
    stems: list[str] | None = None  # None = all stems
    semitones: float = 0.0
    gain: float = 1.0


@dataclass
class Slot:
    layers: list[Layer] = field(default_factory=list)


class Arrangement:
    def __init__(
        self,
        songs: dict[str, Song],
        slots: list[Slot] | None = None,
        subdivision: int = 1,
        tempo: float | None = None,
        crossfade_ms: float = 8.0,
    ):
        self.songs = songs
        self.slots = slots or []
        self.subdivision = subdivision
        self.tempo = tempo  # target BPM; None follows the first layer of each slot
        self.crossfade_ms = crossfade_ms
        sample_rates = {s.sr for s in songs.values()}
        if len(sample_rates) > 1:
            raise ValueError(f"songs have different sample rates: {sample_rates}")
        self.sr = sample_rates.pop() if sample_rates else 44_100

    # ------------------------------------------------------------ building

    @classmethod
    def from_song(cls, songs: dict[str, Song], source: str, subdivision: int = 1, **kw) -> "Arrangement":
        """The song as it is: one slot per cell, all stems."""
        grid = cls._grid(songs[source], subdivision)
        slots = [Slot([Layer(source, i)]) for i in range(grid.n_cells)]
        return cls(songs, slots, subdivision, **kw)

    @staticmethod
    def _grid(song: Song, subdivision: int):
        if song.grid is None:
            raise ValueError(f"{song.path.name} has no grid; run `musicgrid analyse` first")
        return song.grid.with_subdivision(subdivision)

    def __len__(self) -> int:
        return len(self.slots)

    # ------------------------------------------------------------- editing

    def duplicate(self, i: int, to: int | None = None) -> "Arrangement":
        """Copy slot ``i`` and insert the copy at ``to`` (default: right after it)."""
        self.slots.insert(i + 1 if to is None else to, copy.deepcopy(self.slots[i]))
        return self

    def move(self, i: int, to: int) -> "Arrangement":
        self.slots.insert(to, self.slots.pop(i))
        return self

    def remove(self, i: int) -> "Arrangement":
        del self.slots[i]
        return self

    def transpose(self, i: int, semitones: float, layer: int | None = None) -> "Arrangement":
        """Change the key of one block (all its layers, or just one)."""
        layers = self.slots[i].layers if layer is None else [self.slots[i].layers[layer]]
        for lay in layers:
            lay.semitones += semitones
        return self

    def transpose_source(self, source: str, semitones: float) -> "Arrangement":
        """Change the key of every block taken from one song."""
        for slot in self.slots:
            for lay in slot.layers:
                if lay.source == source:
                    lay.semitones += semitones
        return self

    def refine(self, factor: int) -> "Arrangement":
        """Make the grid finer: every slot becomes ``factor`` slots (bars -> half-bars)."""
        new = []
        for slot in self.slots:
            for k in range(factor):
                new.append(Slot([Layer(l.source, l.cell * factor + k, l.stems, l.semitones, l.gain) for l in slot.layers]))
        self.slots = new
        self.subdivision *= factor
        return self

    # ----------------------------------------------------------- rendering

    def _cell_times(self, layer: Layer) -> tuple[float, float]:
        return self._grid(self.songs[layer.source], self.subdivision).cell(layer.cell)

    def slot_length(self, i: int) -> int:
        slot = self.slots[i]
        if self.tempo:
            anchor = self.songs[slot.layers[0].source].grid
            beats = anchor.beats_per_bar / self.subdivision
            return int(round(beats * 60.0 / self.tempo * self.sr))
        a, b = self._cell_times(slot.layers[0])
        return int(round((b - a) * self.sr))

    def render_slot(self, i: int, tail: int = 0) -> torch.Tensor:
        """Render one block to ``slot_length + tail`` samples."""
        n = self.slot_length(i)
        out = torch.zeros(2, n + tail)
        for lay in self.slots[i].layers:
            song = self.songs[lay.source]
            a, b = self._cell_times(lay)
            ratio = (b - a) * self.sr / n  # source seconds per output sample
            seg = song.segment(a, b + tail * ratio / self.sr, lay.stems)
            out += lay.gain * shift(seg, self.sr, lay.semitones, target_len=n + tail)
        return out

    def render(self) -> torch.Tensor:
        if not self.slots:
            return torch.zeros(2, 0)
        xf = int(self.crossfade_ms * self.sr / 1000)
        lengths = [self.slot_length(i) for i in range(len(self))]
        out = torch.zeros(2, sum(lengths) + xf)
        ramp = torch.linspace(0.0, 1.0, xf) if xf else torch.zeros(0)
        pos = 0
        for i, n in enumerate(lengths):
            block = self.render_slot(i, tail=xf)
            if xf:
                if i > 0:
                    block[:, :xf] *= ramp
                block[:, -xf:] *= 1.0 - ramp
            out[:, pos : pos + n + xf] += block
            pos += n
        return out[:, : pos]

    # --------------------------------------------------------------- plans

    def to_plan(self, sources: dict[str, str]) -> dict:
        return {
            "sources": sources,
            "subdivision": self.subdivision,
            "tempo": self.tempo,
            "slots": [{"layers": [asdict(l) for l in s.layers]} for s in self.slots],
        }

    @classmethod
    def from_plan(cls, plan: dict | str | Path, base: Path | None = None) -> "Arrangement":
        """Build from a JSON plan (see ``examples/``). ``repeat`` on a slot duplicates it."""
        if not isinstance(plan, dict):
            base = Path(plan).parent if base is None else base
            plan = json.loads(Path(plan).read_text())
        base = base or Path(".")
        songs = {}
        for name, p in plan["sources"].items():
            path = Path(p)
            songs[name] = Song.load(path if path.is_absolute() else base / path)
        slots = []
        for s in plan["slots"]:
            slot = Slot([Layer(**l) for l in s["layers"]])
            slots.extend(copy.deepcopy(slot) for _ in range(s.get("repeat", 1)))
        return cls(songs, slots, plan.get("subdivision", 1), plan.get("tempo"), plan.get("crossfade_ms", 8.0))
