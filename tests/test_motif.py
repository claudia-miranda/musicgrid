from pathlib import Path

import pytest

from musicgrid.motif import Cell, SNote, Score, coverage, diatonic_number, find_cells, find_occurrences, interval_name, load_midi, realise, seed_from_score

INVENTION = Path(__file__).resolve().parents[1] / "data" / "scores" / "bach-invention-01.mid"
C_MAJOR = (60, 62, 64, 65, 67, 69, 71)


def line(pitches, start=0.0, dur=0.25, voice=0):
    return [SNote(start + i * dur, dur, p, voice) for i, p in enumerate(pitches)]


def test_diatonic_numbers():
    assert [diatonic_number(p) for p in C_MAJOR] == list(range(35, 42))
    assert diatonic_number(66) == diatonic_number(65)  # F# counts as a raised F
    assert diatonic_number(70) == diatonic_number(71)  # Bb counts as a lowered B


def test_transform_algebra():
    c = Cell((1, 1, 1, -2, 1, -2), (0.25,) * 6)
    assert c.transform("R").transform("R") == c
    assert c.transform("I").transform("I") == c
    assert c.transform("RI") == c.transform("R").transform("I")
    assert c.transform("T", 2.0).iois == (0.5,) * 6


def test_finds_planted_transformations():
    seed = [60, 62, 64, 65, 62, 64, 60]  # C D E F D E C
    first = line(seed)
    inverted = line([69, 67, 65, 64, 67, 65, 69], start=4)  # diatonic inversion from A
    retro = line(seed[::-1], start=8)
    aug = line([67, 69, 71, 72, 69, 71, 67], start=12, dur=0.5)  # transposed to G, augmented
    filler = line([50, 57, 52, 59], start=20, dur=1.0)
    score = Score([first + inverted + retro + aug + filler])
    cell = Cell.from_notes(first)
    occ = find_occurrences(score, cell, 60)
    tags = [(o.onset, o.transform, o.scale, o.mismatches) for o in occ]
    assert (0.0, "T", 1.0, 0) in tags
    assert (4.0, "I", 1.0, 0) in tags
    assert (8.0, "R", 1.0, 0) in tags
    assert (12.0, "T", 2.0, 0) in tags
    assert len(occ) == 4
    assert occ[3].shift == 4  # G is four scale steps above C


def test_altered_interval_is_reported():
    seed = line([60, 62, 64, 65, 62, 64, 60])  # C D E F D E C
    bent = line([67, 69, 71, 72, 69, 71, 69], start=4)  # ends on A instead of G: last step -1, not -2
    broken = line([60, 64, 62, 65, 62, 64, 60], start=8)  # two intervals wrong: not a match
    score = Score([seed + bent + broken])
    occ = find_occurrences(score, Cell.from_notes(seed), 60)
    assert [(o.onset, o.mismatches) for o in occ] == [(0.0, 0), (4.0, 1)]
    assert occ[1].tag() == "~" and "1 interval altered" in occ[1].label()


def test_realise_roundtrip():
    notes = line([60, 62, 64, 65, 62, 64, 60])
    cell = Cell.from_notes(notes)
    again = realise(cell, notes[0])
    assert [n.pitch for n in again] == [60, 62, 64, 65, 62, 64, 60]
    assert [n.pitch for n in realise(cell.transform("I"), notes[0])] == [60, 59, 57, 55, 59, 57, 60]


@pytest.mark.skipif(not INVENTION.exists(), reason="score not present")
def test_invention_1_two_cells():
    score = load_midi(INVENTION)
    assert len(score.voices) == 2 and score.end == 22 * 4
    a, an = seed_from_score(score, 0, score.beat_of(1, 1.25), 7)
    b, bn = seed_from_score(score, 0, score.beat_of(1, 3), 4)
    assert [n.pitch for n in an] == [60, 62, 64, 65, 62, 64, 60]
    assert [n.pitch for n in bn] == [67, 72, 71, 72]
    occ = find_cells(score, {"a": (a, an[0].pitch), "b": (b, bn[0].pitch)})
    found = {(score.bar_beat(o.onset), o.voice, o.tag()) for o in occ}
    assert ("1:1.25", 0, "a") in found  # the seed itself
    assert ("1:3.25", 1, "a") in found  # left-hand imitation
    assert ("3:1.25", 0, "aI") in found  # first inversion
    assert ("1:3", 0, "b") in found
    assert sum(o.transform == "I" for o in occ) >= 15
    assert coverage(score, occ) > 0.55


def test_free_last_interval():
    seed = line([62, 64, 60, 67])  # D E C G: up a step, down a third, up a fifth
    other_leaps = line([69, 71, 67, 79], start=2) + line([65, 67, 64, 65], start=4)  # octave; second
    wrong_head = line([62, 65, 64, 67], start=6)  # D F E G: no transform of the head fits
    score = Score([seed + other_leaps + wrong_head])
    cell = Cell.from_notes(seed)
    assert len(find_occurrences(score, cell, 62)) == 1
    occ = find_occurrences(score, cell, 62, free_last=True)
    assert [(o.onset, o.free_step) for o in occ] == [(0.0, 4), (2.0, 7), (4.0, 1)]
    assert occ[1].tag() == "*" and "an octave up" in occ[1].label()
    assert interval_name(-4) == "a fifth down"


@pytest.mark.skipif(not INVENTION.exists(), reason="score not present")
def test_invention_1_three_motifs_with_free_leap():
    score = load_midi(INVENTION)
    cells = {}
    for name, beat in (("1", 1.25), ("2", 2.25), ("3", 3.5)):
        cell, notes = seed_from_score(score, 0, score.beat_of(1, beat), 4)
        cells[name] = (cell, notes[0].pitch, {"free_last": True} if name == "2" else {})
    occ = find_cells(score, cells)
    found = {(score.bar_beat(o.onset), o.voice, o.cell, o.free_step) for o in occ}
    assert ("13:2.25", 0, "2", 7) in found  # the octave leap in bar 13
    assert ("2:4.25", 1, "2", 3) in found  # a fourth, bars 2-3
    assert any(o.cell == "3" and o.transform == "R" and score.bar_beat(o.onset).startswith("20:") for o in occ)
    assert coverage(score, occ) > 0.8


def test_metre_prefers_the_seeds_position_in_the_bar():
    # A falling scale in sixteenths, then a rest. The seed (4 falling notes)
    # starts on the 2nd sixteenth of a half-bar, so the scale should be read
    # in groups starting there, not one note later.
    pitches = [76, 74, 72, 71, 69, 67, 65, 64, 62]  # E D C B A G F E D
    notes = [SNote(0.25 + 0.25 * i, 0.25, p) for i, p in enumerate(pitches)]
    score = Score([notes])
    seed = Cell.from_notes(notes[:4])
    plain = find_occurrences(score, seed, notes[0].pitch, transforms=("T",), scales=(1.0,))
    metric = find_occurrences(score, seed, notes[0].pitch, transforms=("T",), scales=(1.0,), seed_onset=0.25,
                              metre_period=1.0)
    assert [o.start for o in metric] == [0, 4]  # on the beat's 2nd sixteenth, chained through one note
    assert all(o.on_metre for o in metric)
    assert [o.start for o in plain] == [0, 3]  # without the rule: chained one note earlier, off the beat


@pytest.mark.skipif(not INVENTION.exists(), reason="score not present")
def test_invention_1_metre_matches_the_published_analysis():
    score = load_midi(INVENTION)
    cells = {}
    for name, beat in (("1", 1.25), ("2", 2.25), ("3", 3.5)):
        cell, notes = seed_from_score(score, 0, score.beat_of(1, beat), 4)
        opts = {"seed_onset": notes[0].onset, **({"free_last": True} if name == "2" else {})}
        cells[name] = (cell, notes[0].pitch, opts)
    occ = find_cells(score, cells)
    found = {(score.bar_beat(o.onset), o.voice, o.tag()) for o in occ}
    # Bars 3-4, right hand: inverted subject in half-bar units from 3:1.25 (UNISA commentary).
    for start, tag in (("3:1.25", "1I"), ("3:2.25", "2I*"), ("3:3.25", "1I"), ("4:3.25", "1I")):
        assert (start, 0, tag) in found
    # Left hand: B C D E augmented, not C B C D as motif 3.
    assert ("3:1.5", 1, "1×2") in found
    assert ("3:1", 1, "3") not in found
    assert ("19:1.5", 1, "1I×2") in found
    assert coverage(score, occ) > 0.85
