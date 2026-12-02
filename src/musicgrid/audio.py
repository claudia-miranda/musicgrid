"""Audio I/O and the Song folder format.

A song folder looks like::

    work/my_song/
        stems/vocals.wav  stems/drums.wav  stems/bass.wav  stems/guitar.wav ...
        analysis.json      # grid, key, chords

Audio is held as ``torch.Tensor`` of shape ``(channels, samples)`` at one
sample rate (44.1 kHz by default) so songs can be mixed together.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .grid import Grid

SR = 44_100


def load_audio(path: str | Path, sr: int = SR) -> torch.Tensor:
    """Load a file as a stereo float tensor ``(2, samples)`` at ``sr``."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T.copy())
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if file_sr != sr:
        import torchaudio.functional as AF

        wav = AF.resample(wav, file_sr, sr)
    return wav


def save_audio(path: str | Path, wav: torch.Tensor, sr: int = SR) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    peak = float(wav.abs().max()) if wav.numel() else 0.0
    if peak > 1.0:  # avoid hard clipping on export
        wav = wav / peak
    sf.write(str(path), wav.detach().cpu().numpy().T, sr, subtype="PCM_16")


@dataclass
class Song:
    path: Path
    stems: dict[str, torch.Tensor]
    sr: int = SR
    grid: Grid | None = None
    analysis: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return max(s.shape[-1] for s in self.stems.values())

    def mix(self, stems: list[str] | None = None) -> torch.Tensor:
        names = list(self.stems) if stems is None else stems
        missing = [n for n in names if n not in self.stems]
        if missing:
            raise KeyError(f"{self.path.name} has no stems {missing}; has {list(self.stems)}")
        out = torch.zeros(2, self.n_samples)
        for n in names:
            s = self.stems[n]
            out[:, : s.shape[-1]] += s
        return out

    def segment(self, start: float, end: float, stems: list[str] | None = None) -> torch.Tensor:
        """Audio between two times in seconds, zero-padded past the end of the song."""
        a, b = int(round(start * self.sr)), int(round(end * self.sr))
        mix = self.mix(stems)
        out = torch.zeros(2, b - a)
        lo, hi = max(a, 0), min(b, mix.shape[-1])
        if hi > lo:
            out[:, lo - a : hi - a] = mix[:, lo:hi]
        return out

    @classmethod
    def load(cls, path: str | Path, sr: int = SR) -> "Song":
        path = Path(path)
        stem_dir = path / "stems"
        files = sorted(stem_dir.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"no stems in {stem_dir}")
        stems = {f.stem: load_audio(f, sr) for f in files}
        analysis = {}
        grid = None
        meta = path / "analysis.json"
        if meta.exists():
            analysis = json.loads(meta.read_text())
            if "grid" in analysis:
                grid = Grid.from_dict(analysis["grid"])
        return cls(path, stems, sr, grid, analysis)

    def save_stems(self) -> None:
        for name, wav in self.stems.items():
            save_audio(self.path / "stems" / f"{name}.wav", wav, self.sr)

    def save_analysis(self) -> None:
        if self.grid is not None:
            self.analysis["grid"] = self.grid.to_dict()
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "analysis.json").write_text(json.dumps(self.analysis, indent=2))

    def mono(self, stems: list[str] | None = None) -> np.ndarray:
        return self.mix(stems).mean(0).numpy()
