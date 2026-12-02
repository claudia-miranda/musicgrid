from pathlib import Path

import numpy as np
import pytest
import torch

from musicgrid import Arrangement, Grid, Key, Layer, Note, Slot, Song, estimate_key, suggest_chords, track
from musicgrid.demo import PROGRESSION_A, PROGRESSION_B, make_song
from musicgrid.harmony import KK_MINOR, chroma_per_cell, detect_chords, key_from_audio, parse_chord
from musicgrid.pitch import shift

SR = 44_100


def peak_hz(x: torch.Tensor, sr: int = SR) -> float:
    x = x.mean(0).numpy() if x.ndim == 2 else x.numpy()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[spec.argmax()])


def sine(freq: float, seconds: float) -> torch.Tensor:
    t = torch.arange(int(seconds * SR)) / SR
    return torch.sin(2 * torch.pi * freq * t).repeat(2, 1)


@pytest.fixture(scope="module")
def demo_a(tmp_path_factory):
    stems, melody = make_song(PROGRESSION_A, 88.0, seed=1)
    song = Song(tmp_path_factory.mktemp("a") / "demo_a", stems)
    song.grid = track(
        song.mono(["drums", "bass"]), SR, y_kick=song.mono(["drums"]), y_harmonic=song.mono(["guitar", "bass"])
    )
    return song, melody


# ------------------------------------------------------------------ grid


def test_grid_subdivision_and_refine():
    g = Grid(np.array([0.0, 2.0, 4.0]))
    assert g.n_cells == 2
    half = g.refine(2)
    assert half.n_cells == 4
    np.testing.assert_allclose(half.boundaries, [0, 1, 2, 3, 4])
    beats = g.with_subdivision(4)
    assert beats.cell(5) == (2.5, 3.0)
    assert beats.is_bar_start(4) and not beats.is_bar_start(5)
    assert g.tempo == pytest.approx(120.0)
    assert Grid.from_dict(g.to_dict()).n_bars == 2


def test_grid_rejects_bad_boundaries():
    with pytest.raises(ValueError):
        Grid(np.array([0.0, 1.0, 1.0]))


def test_tracking_finds_tempo_and_downbeats(demo_a):
    song, melody = demo_a
    g = song.grid
    assert g.tempo == pytest.approx(88.0, rel=0.03)
    assert g.n_bars >= 7
    # the first bar line should sit on the first downbeat (0.5 s lead-in)
    assert g.bar_times[0] == pytest.approx(0.5, abs=0.05)


# --------------------------------------------------------------- harmony


def test_key_profile_roundtrip():
    key, r = estimate_key(np.roll(KK_MINOR, 6))
    assert key == Key(6, "minor") and r > 0.99
    assert key.name() == "F# minor"
    assert Key(5, "minor").name() == "F minor"
    assert Key(5, "minor").major_tonic == 8  # Ab


def test_chord_names_and_transpose():
    assert parse_chord("F#m").transpose(-1).name(flats=True) == "Fm"
    assert parse_chord("B").transpose(-1).name(flats=True) == "Bb"
    assert parse_chord("Bdim").pcs == (11, 2, 5)


def test_suggest_chords_recovers_vi_I_V_II(demo_a):
    song, melody = demo_a
    notes = [Note(s, e, m) for s, e, m in melody]
    res = suggest_chords(notes, song.grid, key=Key(9, "major"))
    chords = [c["chord"] for c in res["cells"][:8]]
    assert chords == PROGRESSION_A * 2
    assert [c["roman"] for c in res["cells"][:4]] == ["vi", "I", "V", "II"]


def test_key_from_accompaniment(demo_a):
    """The pipeline reads the key from the harmonic stems (a melody alone is ambiguous).

    F#m-A-E-B uses exactly the notes of E major, so pitch content alone reads it
    as ii-IV-I-V in E; hearing A as home gives vi-I-V-II. Both are fine here.
    """
    song, melody = demo_a
    key, _ = key_from_audio(song.mono(["guitar", "bass"]), SR)
    assert key.name() in ("A major", "F# minor", "E major")
    res = suggest_chords([Note(s, e, m) for s, e, m in melody], song.grid, key=key)
    assert [c["chord"] for c in res["cells"][:4]] == PROGRESSION_A


def test_detect_chords_from_audio(demo_a):
    song, _ = demo_a
    prof = chroma_per_cell(song.mono(["guitar", "bass"]), SR, song.grid.boundaries)
    chords = detect_chords(prof, song.grid)
    assert chords[:8] == PROGRESSION_A * 2


# ------------------------------------------------------------ transposing


def test_shift_transposes_pitch():
    x = sine(440.0, 1.0)
    up = shift(x, SR, 1.0)
    assert up.shape == x.shape
    assert peak_hz(up) == pytest.approx(440.0 * 2 ** (1 / 12), rel=0.01)


def test_shift_stretches_without_changing_pitch():
    x = sine(330.0, 1.0)
    y = shift(x, SR, 0.0, target_len=int(1.25 * SR))
    assert y.shape[-1] == int(1.25 * SR)
    assert peak_hz(y) == pytest.approx(330.0, rel=0.01)


# ------------------------------------------------------------ arrangement


def tone_song(tmp_path: Path) -> Song:
    """4 bars of 1 s, each bar a different sine, as one stem."""
    freqs = [220.0, 330.0, 440.0, 550.0]
    x = torch.cat([sine(f, 1.0) for f in freqs], dim=1)
    s = Song(tmp_path / "tones", {"lead": x, "pad": 0.0 * x})
    s.grid = Grid(np.arange(5.0))
    return s


def test_block_editing(tmp_path):
    songs = {"t": tone_song(tmp_path)}
    arr = Arrangement.from_song(songs, "t")
    assert [s.layers[0].cell for s in arr.slots] == [0, 1, 2, 3]
    arr.duplicate(1).move(4, 0).remove(1)
    assert [s.layers[0].cell for s in arr.slots] == [3, 1, 1, 2]
    arr.transpose(0, 2)
    assert arr.slots[0].layers[0].semitones == 2 and arr.slots[1].layers[0].semitones == 0
    arr.refine(2)
    assert len(arr) == 8 and arr.subdivision == 2
    assert [s.layers[0].cell for s in arr.slots[:2]] == [6, 7]
    assert arr.slots[1].layers[0].semitones == 2


def test_render_reproduces_untouched_song(tmp_path):
    song = tone_song(tmp_path)
    arr = Arrangement.from_song({"t": song}, "t")
    out = arr.render()
    ref = song.mix()
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-4)


def test_render_moves_and_transposes_blocks(tmp_path):
    song = tone_song(tmp_path)
    arr = Arrangement(
        {"t": song},
        [Slot([Layer("t", 3)]), Slot([Layer("t", 0, semitones=12)]), Slot([Layer("t", 0, stems=["pad"])])],
    )
    out = arr.render()
    assert out.shape[-1] == 3 * SR
    assert peak_hz(out[:, 1000 : SR - 1000]) == pytest.approx(550.0, rel=0.01)
    assert peak_hz(out[:, SR + 2000 : 2 * SR - 2000]) == pytest.approx(440.0, rel=0.01)
    assert out[:, 2 * SR + 1000 :].abs().max() < 1e-3


def test_render_fits_other_tempo(tmp_path):
    song = tone_song(tmp_path)  # 1 s bars of 4 beats = 240 BPM
    arr = Arrangement.from_song({"t": song}, "t", tempo=480.0)  # 4 beats at 480 BPM = 0.5 s
    out = arr.render()
    assert out.shape[-1] == pytest.approx(2.0 * SR, abs=4)
    assert peak_hz(out[:, 2000 : SR // 2 - 2000]) == pytest.approx(220.0, rel=0.03)


def test_plan_roundtrip(tmp_path):
    song = tone_song(tmp_path)
    song.save_stems()
    song.save_analysis()
    plan = {
        "sources": {"t": str(song.path)},
        "slots": [{"layers": [{"source": "t", "cell": 2}], "repeat": 3}],
    }
    arr = Arrangement.from_plan(plan)
    assert len(arr) == 3 and arr.render().shape[-1] == 3 * SR
