"""Write the two synthetic demo songs to work/ and run the whole pipeline on them.

    python examples/make_demo_songs.py
"""
from pathlib import Path

from musicgrid import Arrangement, save_audio
from musicgrid.demo import write_demo_songs
from musicgrid.pipeline import analyse, harmonise
from musicgrid.viz import plot_blocks

ROOT = Path(__file__).resolve().parents[1]

for path in write_demo_songs(ROOT / "work"):
    song = analyse(path)
    res = harmonise(song, backend="pyin")
    plot_blocks(song, path / "blocks.png")
    an = song.analysis
    print(f"{path.name}: {song.grid.n_bars} bars @ {an['tempo']:.1f} BPM, key {an['key']}")
    print("  heard   :", " ".join(an["chords"]))
    print("  suggest :", " ".join(f"{c['chord']}({c['roman']})" for c in res["cells"]))

# Block editing through the Python API: take demo_b, shift it up a semitone,
# double its first bar, move the last bar to the front, then go to half-bars.
arr = Arrangement.from_plan(ROOT / "examples" / "demo_mashup.json")
save_audio(ROOT / "renders" / "demo_mashup.wav", arr.render(), arr.sr)

edit = Arrangement.from_song(arr.songs, "b").transpose_source("b", 1)
edit.duplicate(0).move(len(edit) - 1, 0).refine(2)
edit.duplicate(3)  # repeat one half-bar: a stutter edit
save_audio(ROOT / "renders" / "demo_edit.wav", edit.render(), edit.sr)
print(f"rendered renders/demo_mashup.wav ({len(arr)} blocks) and renders/demo_edit.wav ({len(edit)} half-bar blocks)")
