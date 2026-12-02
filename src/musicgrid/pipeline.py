"""End-to-end analysis: stems -> grid -> key -> chords."""
from __future__ import annotations

from pathlib import Path

from .audio import Song
from .grid import track
from .harmony import chroma_per_cell, detect_chords, extract_notes, key_from_audio, suggest_chords

RHYTHM_STEMS = ("drums", "bass")
NON_HARMONIC = ("drums", "vocals")


def _present(song: Song, names) -> list[str]:
    return [n for n in names if n in song.stems]


def analyse(
    source: str | Path,
    out_dir: str | Path | None = None,
    model: str = "htdemucs_6s",
    beats_per_bar: int = 4,
    downbeat_phase: int | None = None,
) -> Song:
    """Analyse an audio file (separating it first) or an existing song folder."""
    source = Path(source)
    if source.is_dir():
        song = Song.load(source)
    else:
        from .separate import separate

        out = Path(out_dir) if out_dir else Path("work") / source.stem
        song = Song(out, separate(source, model))
        song.save_stems()

    rhythm = _present(song, RHYTHM_STEMS) or None
    harmonic = [n for n in song.stems if n not in NON_HARMONIC] or None
    y = song.mono(harmonic)
    kick = song.mono(["drums"]) if "drums" in song.stems else None
    song.grid = track(song.mono(rhythm), song.sr, beats_per_bar, downbeat_phase, y_kick=kick, y_harmonic=y)
    key, confidence = key_from_audio(y, song.sr)
    profiles = chroma_per_cell(y, song.sr, song.grid.boundaries)

    song.analysis.update(
        tempo=round(song.grid.tempo, 2),
        key=key.name(),
        key_confidence=round(confidence, 3),
        chords=detect_chords(profiles, song.grid, flats=key.prefers_flats),
    )
    song.save_analysis()
    return song


def harmonise(song: Song, backend: str = "basic-pitch", stem: str = "vocals", subdivision: int = 1) -> dict:
    """Transcribe the vocal line and suggest chords under it, cell by cell."""
    from .harmony import Key, SHARPS, FLATS

    path = song.path / "stems" / f"{stem}.wav"
    notes = extract_notes(path, backend)
    key = None
    if "key" in song.analysis:
        name, mode = song.analysis["key"].split()
        key = Key((SHARPS.index(name) if name in SHARPS else FLATS.index(name)), mode)
    result = suggest_chords(notes, song.grid.with_subdivision(subdivision), key)
    result["n_notes"] = len(notes)
    song.analysis["suggested_chords"] = result
    song.save_analysis()
    return result
