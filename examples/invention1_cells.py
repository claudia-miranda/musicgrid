"""Bach, Invention No. 1 in C major (BWV 772): find its two cells everywhere.

    python examples/invention1_cells.py

Cell a: the seven sixteenths C D E F D E C (bar 1, from the second sixteenth).
Cell b: the eighth notes G C B C that answer it (bar 1, beats 3-4).
Writes docs/invention1_cells.png, a table of occurrences, and audio of the
piece and of the cells' transformations to renders/ (not committed).

A second analysis splits the subject into three 4-note motifs instead:
1 = C D E F, 2 = D E C G, 3 = C B C D (docs/invention1_motifs3*.png). This is
the division in the School of Composition analysis of this invention (its
motifs a, b, c). Motif 2's final leap changes from statement to statement, so
it is searched with its last interval free.
"""
from pathlib import Path

import soundfile as sf

from musicgrid.motif import coverage, find_cells, interval_name, load_midi, realise, seed_from_score, synth
from musicgrid.motifviz import plot_cells

ROOT = Path(__file__).resolve().parents[1]
NAMES = "C C# D Eb E F F# G G# A Bb B".split()

score = load_midi(ROOT / "data" / "scores" / "bach-invention-01.mid")
a, a_notes = seed_from_score(score, voice=0, start_beat=score.beat_of(1, 1.25), n_notes=7)
b, b_notes = seed_from_score(score, voice=0, start_beat=score.beat_of(1, 3), n_notes=4)
occ = find_cells(score, {"a": (a, a_notes[0].pitch, {"seed_onset": a_notes[0].onset}), "b": (b, b_notes[0].pitch, {"seed_onset": b_notes[0].onset})})

print(f"{'voice':<6}{'bar:beat':>9}  {'tag':<6} {'what':<34} notes")
for o in occ:
    hand = "right" if o.voice == 0 else "left"
    print(f"{hand:<6}{score.bar_beat(o.onset):>9}  {o.tag():<6} {o.label():<34} {' '.join(NAMES[n.pitch % 12] for n in o.notes)}")
counts = {}
for o in occ:
    counts[o.tag()] = counts.get(o.tag(), 0) + 1
print(f"\n{len(occ)} occurrences {counts}; the two cells account for {coverage(score, occ):.0%} of all notes")

plot_cells(score, occ, ROOT / "docs" / "invention1_cells.png")
plot_cells(score, occ, ROOT / "docs" / "invention1_cells_bars1-8.png", bars=(1, 8))

# Listen: the whole invention, then each cell in its four mirror forms.
out = ROOT / "renders"
out.mkdir(exist_ok=True)
spb = score.seconds_per_beat
sf.write(out / "invention1.wav", synth([n for v in score.voices for n in v], spb), 44_100)
family = []
t = 0.0
for cell, first in ((a, a_notes[0]), (b, b_notes[0])):
    for kind in ("T", "I", "R", "RI"):
        notes = realise(cell.transform(kind), first.__class__(t, first.duration, first.pitch), score.tonic)
        family += notes
        t = notes[-1].onset + 1.0
    aug = realise(cell.transform("T", 2.0), first.__class__(t, first.duration * 2, first.pitch), score.tonic)
    family += aug
    t = aug[-1].onset + 1.5
sf.write(out / "invention1_cell_family.wav", synth(family, spb), 44_100)
print("wrote docs/invention1_cells*.png and renders/invention1*.wav")

# Second reading: the subject as three 4-note motifs.
three = {}
for name, (bar, beat) in {"1": (1, 1.25), "2": (1, 2.25), "3": (1, 3.5)}.items():
    cell, notes = seed_from_score(score, voice=0, start_beat=score.beat_of(bar, beat), n_notes=4)
    three[name] = (cell, notes[0].pitch, {"seed_onset": notes[0].onset, **({"free_last": True} if name == "2" else {})})
occ3 = find_cells(score, three)
counts3 = {}
for o in occ3:
    counts3[o.tag()] = counts3.get(o.tag(), 0) + 1
print(f"\nthree motifs: {len(occ3)} occurrences {counts3}; they account for {coverage(score, occ3):.0%} of all notes")
finals = {}
for o in occ3:
    if o.cell == "2":
        finals[interval_name(o.free_step)] = finals.get(interval_name(o.free_step), 0) + 1
print("motif 2's final interval:", finals)
plot_cells(score, occ3, ROOT / "docs" / "invention1_motifs3.png")
plot_cells(score, occ3, ROOT / "docs" / "invention1_motifs3_bars1-8.png", bars=(1, 8))
