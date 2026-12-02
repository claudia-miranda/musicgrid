# musicgrid

**Songs as a grid of blocks: stems down the side, bars along the top.**

`musicgrid` splits a song into stems (vocals, drums, bass, guitar, piano, other)
and cuts every stem into one-bar blocks on a beat-tracked time grid. You can
then duplicate and move blocks, make the grid finer (half-bars, beats), change
the key of individual blocks, and ask for chords to go under the vocal line.

It's a small research and arranging tool. It comes from directing an a cappella
choir and writing arrangements, where most of the work is cutting a song into
sections, moving them around and reharmonising them.

![blocks of a demo song](docs/blocks_demo_a.png)

## Motivic cells: Bach, Invention No. 1

Bach builds whole pieces from a few small cells, which he brings back
transposed, inverted, reversed, and stretched or compressed in time. `musicgrid
cells` takes one or more seed cells from a score and finds every transformed
occurrence: **T** transposed, **I** inverted, **R** retrograde, **RI**
retrograde inversion, **×2 / ×½** augmented or diminished. Intervals are counted
in scale steps, because Bach transposes and inverts within the key. Small
alterations, where Bach bends a cell to fit the harmony, are allowed and
reported.

Invention No. 1 in C major (BWV 772) is built from two cells:

* **a**: the seven sixteenths C D E F D E C at the start of bar 1;
* **b**: the eighth notes G C B C that answer it.

```bash
musicgrid cells data/scores/bach-invention-01.mid --cell a=0:1:1.25:7 --cell b=0:1:3:4
python examples/invention1_cells.py   # table, piano rolls, and audio of each cell's transformations
```

![Invention No. 1, bars 1-8, cells highlighted](docs/invention1_cells_bars1-8.png)

It finds 41 occurrences (18 of **a**, 19 of **a** inverted, 4 of **b**), which
together account for 60% of the notes. The inversion of **a** takes over in
bar 3 and drives the falling sequences. Grey notes are not yet explained by
either cell: some of them are probably fragments of a cell, such as its first
four notes, which the finder does not search for yet.

### A second reading: three motifs

The same subject can be cut into three 4-note motifs instead: **1** = C D E F,
**2** = D E C G, **3** = C B C D. This is the division given in the
[School of Composition analysis](https://www.schoolofcomposition.com/bach-invention-1-analysis/)
of this invention, where they are motifs a, b and c.

That analysis also notes that Bach keeps motif 2's opening (up a step, down a
third) but changes its final leap from statement to statement. So motif 2 is
searched with its last interval free (`free_last`).

In a stepwise sequence the same intervals can be read starting from several
different notes, so the finder also uses metre. Each seed's position in the
half-bar is recorded (the subject starts on the second sixteenth), and where two
readings overlap, the finder prefers the one that keeps that position. This is
how the [UNISA Grade 6 commentary](https://www.unisa.ac.za/static/corporate_web/Content/About/Directorate%20Music/Documents/Recommended%20reading%20list%20Grade%206%20Analysis%20Bach%20Invention%20No.%201%20in%20C,%20BWV%20772.pdf)
and [teoria.com](https://www.teoria.com/en/articles/BWV772/) divide the
sequences. With both rules, the three motifs are found 100 times and account for
88% of the notes. The notes left over are cadences, links into new keys, and the
countermotif (motif 3) with its last note changed. Motif 2's final interval
comes out as a second 37 times (the School of Composition analysis calls this
the most common form), the original fifth 5 times, a fourth 4 times, an octave
once (bar 13), and a diminished fifth, changing direction, once (bar 14). From bar 3
on, each falling group of sixteenths is motif 1 inverted followed by motif 2
inverted, and the left hand's rising eighth notes are motif 1 augmented. Motif 3
returns in retrograde in bar 20, as the analysis says.

![Invention No. 1, bars 1-8, three motifs](docs/invention1_motifs3_bars1-8.png)

A four-note scale is a common shape, so some of motif 1's matches may be
coincidence rather than Bach's design. Telling the two apart is a job for the
roadmap's next steps.

### A hand-checked annotation

[data/annotations/bach-invention-01.motifs.json](data/annotations/bach-invention-01.motifs.json)
lists all 100 motif statements, each with its hand, position, notes, transform,
speed and final interval. Every one was checked by hand against the score. The
file also records the notes no motif covers and what they are, read against the
published analyses: cadences into G major, A minor and C major, links into new
keys, two statements of the countermotif with an altered last note (bars 2 and
8), and one bar of free counterpoint (bar 20).

In three places the published analyses disagree, and the file keeps both
readings. Each tag holds the reading that matches the intervals exactly, and an
`alternatives` entry holds the other reading, with who gives it and why. In the
left hand of bars 9 and 10, E F D E is motif 2 augmented, or (UNISA) the
countermotif inverted and modified. In bar 20, F E D E is motif 3 in retrograde
(the finder and the School of Composition), or (UNISA) the third step of a
sequence of augmented, inverted motif 1, with its last note altered. In each case
an exact match to one motif competes with a looser match that fits the sequence
or the counterpoint better. These are cases a rule based only on intervals can't
decide, and they are kept as genuine ambiguity rather than forced into one label.
This is the first labelled piece for training a motif model.

### From a recording

[examples/invention1_recording.py](examples/invention1_recording.py) runs the
same analysis on a real performance: Luis Kolodin's piano recording from IMSLP
(CC BY-SA 4.0, fetched locally and not committed; see
[data/recordings.md](data/recordings.md)).

1. **Transcribe** with Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch):
   568 notes for the score's 455. Within 100 ms, precision is 71%, recall 88%
   and F1 79%. 60 of the extra notes are octave or twelfth ghosts of real notes.
2. **Align** the transcription to the score with dynamic time warping. This
   takes only the timing from the score (about 57 quarter notes per minute);
   the pitches and the split into hands come from the audio.
3. **Clean and split into hands:** drop the ghosts and quantise to sixteenths.
   Then a beam search decides, for the whole piece at once, which hand played
   each note. It keeps each hand's line smooth (leaps cost the square root of
   their size), avoids the hands crossing, and gives a hand no new note while
   its previous one is still sounding. 91% of the score's notes come out in the
   right hand at the right sixteenth, and 14 notes land in the wrong hand.
4. **Find motifs:** 76 of the 100 annotated motifs are recovered, with
   precision 99% (1 spurious motif). Most misses have one or two notes missing
   or wrong. A single wrong note breaks a four-note motif.

The line search fixes the clearest failure of a simpler nearest-pitch rule: in
bar 9 the right hand rests while the left hand climbs to G4, and the simple
rule gave that line to the right hand. Overall it gains little (14 wrong-hand
notes instead of 18, one more motif), because most remaining errors come from
the transcription itself. Sustained notes are detected twice, and notes are
quantised a sixteenth early, so they look like two hands playing together.
Better timing and a motif finder that tolerates a wrong note are the next
targets, and both suit the learned model on the roadmap.

The score is a MIDI file from the [Mutopia Project](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=40)
(CC BY-SA 3.0); see [data/scores/README.md](data/scores/README.md).

## What it does

| | |
|---|---|
| **Stems** | [Demucs](https://github.com/facebookresearch/demucs) `htdemucs_6s` (PyTorch) separates vocals, drums, bass, guitar, piano and other. |
| **Grid** | [librosa](https://librosa.org) tracks beats; downbeats come from kick-drum accents plus harmonic change (chords tend to move on the bar line). `refine(2)` gives half-bars, `with_subdivision(4)` beats. |
| **Blocks** | An `Arrangement` is a list of slots; each slot layers blocks from any song, any stems. `duplicate`, `move`, `remove`, `transpose`, `refine`. |
| **Key changes** | Spotify's [Pedalboard](https://github.com/spotify/pedalboard) `time_stretch` transposes a block and fits it to the target tempo in one pass, so pitch and tempo are independent. |
| **Chords under the vocals** | Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch) transcribes the vocal stem to notes. Each cell gets a pitch-class profile, scored against chords in the key (diatonic plus common pop borrowings: V/V, V/vi, ♭VII, iv), and a Viterbi pass picks the path that prefers changing chord on the bar line and falling-fifth root motion. |
| **Chords in the band** | CQT chroma of the harmonic stems, matched to triads per cell. |
| **Rendering** | Block by block in PyTorch: cut, transpose, stretch, layer, then overlap-add with short crossfades so neighbouring blocks join without clicks. |

## Quick start (no copyrighted audio needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/make_demo_songs.py   # makes two synthetic songs and renders a mashup
pytest
```

The demo writes two synthetic songs that share a vi–I–V–II progression a
semitone apart: `demo_a` is F♯m–A–E–B at 88 BPM and `demo_b` is Fm–A♭–E♭–B♭ at
82 BPM. It analyses both, suggests chords under each vocal line, and renders:

* `renders/demo_mashup.wav`: demo_b's band moved up a semitone and stretched to
  85 BPM, under demo_a's vocals, then the other way round;
* `renders/demo_edit.wav`: one song with blocks duplicated and moved, then
  switched to half-bars, with one half-bar repeated as a stutter.

```
demo_a: 8 bars @ 88.0 BPM, key E major
  heard   : F#m A E B F#m A E B
  suggest : F#m(ii) A(IV) E(I) B(V) F#m(ii) A(IV) E(I) B(V)
demo_b: 8 bars @ 82.0 BPM, key Eb major
  heard   : Fm Ab Eb Bb Fm Ab Eb Bb
  suggest : Fm(ii) Ab(IV) Eb(I) Bb(V) Fm(ii) Ab(IV) Eb(I) Bb(V)
```

The key comes out as E major rather than A major or F♯ minor. That reading is
fair: F♯m–A–E–B uses exactly the notes of E major, where it is ii–IV–I–V.
Calling it vi–I–V–II treats A as home, which is a judgement about emphasis that
pitch content alone can't make. The suggested chords are the same either way.

## Your own songs

```bash
pip install -e ".[separate,notes]"            # Demucs and Basic Pitch
musicgrid analyse path/to/song.wav -o work/song # stems, bars, key, chords
musicgrid chords work/song                      # chords under the vocals
musicgrid show work/song                        # work/song/blocks.png
musicgrid render examples/demo_mashup.json -o renders/mix.wav
```

If the bar lines are a beat out, use `--downbeat N` to choose which beat starts
bar 1. If Basic Pitch isn't installed, `--backend pyin` uses librosa's
monophonic pitch tracker instead.

### Arrangement plans

A plan is JSON: named sources, a grid resolution, an optional target tempo, and
a list of slots. Each slot layers one or more blocks:

```json
{
  "sources": {"a": "../work/demo_a", "b": "../work/demo_b"},
  "subdivision": 1,
  "tempo": 85,
  "slots": [
    {"layers": [{"source": "b", "cell": 4, "stems": ["drums", "bass", "guitar"], "semitones": 1},
                {"source": "a", "cell": 0, "stems": ["vocals"]}]},
    {"layers": [{"source": "a", "cell": 7}], "repeat": 2}
  ]
}
```

The same edits are available from Python:

```python
from musicgrid import Arrangement
arr = Arrangement.from_plan("examples/demo_mashup.json")
arr.duplicate(0).move(5, 1).transpose(2, -2).refine(2)
audio = arr.render()            # torch.Tensor, (2, samples)
```

## The demo idea: Wonderwall × Boulevard of Broken Dreams

Both songs are built on a vi–I–V–II loop: F♯m–A–E–B in Wonderwall and
Fm–A♭–E♭–B♭ in Boulevard of Broken Dreams. Moving Boulevard up one semitone puts
the two songs in the same key, so their blocks can be swapped and layered, and
`tempo` stretches them to a shared BPM.
[`examples/wonderwall_x_boulevard.json`](examples/wonderwall_x_boulevard.json)
is a template for that mashup. **It only works with audio you supply locally;
none is included here.**

## Audio and copyright

* This repository never contains copyrighted audio. `.gitignore` excludes every
  audio format and the `work/` and `renders/` folders.
* Use your own recordings, or local files you are entitled to use, for personal
  experiments. The tool does not download from YouTube or any streaming
  service, and it never will.
* The demo songs in `musicgrid/demo.py` are synthesised from scratch.
* For tests on real performances, openly licensed recordings are fetched into
  `work/` from IMSLP, never committed, and credited in
  [data/recordings.md](data/recordings.md).

## How it was built

> **Disclaimer:** this project was built with the help of agentic AI (Claude
> Code by Anthropic). I set the design, the musical choices and the scope, and I
> reviewed the code. An AI assistant wrote much of the implementation and the
> tests under my direction. Mistakes are mine to fix, so issues are welcome.

## Status and roadmap

Version 0.1. Tested, in `tests/` (25 tests): grid maths, beat and downbeat
tracking, key and chord estimation, Pedalboard transposition and stretching,
block editing and rendering (including a check that an unedited arrangement
reproduces the original song), and the motif finder, both on planted
transformations and on Invention No. 1.

Not yet exercised in CI: the Demucs and Basic Pitch paths, which are optional
installs with large model downloads.

Next:

- [ ] Cell fragments (the head or tail of a cell) and sequences (a cell repeated
      a step higher or lower), to explain more of the grey notes.
- [ ] Discover cells automatically instead of seeding them by hand.
- [ ] Learn cells with a PyTorch model trained on synthetic transformations
      (contrastive: a fragment and its T/I/R/augmented versions should embed
      close together). Test it against expert motif annotations (BPS-Motif,
      MTC-ANN, JKU-PDD) and hand-annotated Bach Inventions, then try it on
      contemporary music via Basic Pitch transcriptions of stems.
- [ ] Lyrics on screen: align the transcribed vocal to lyrics the user supplies,
      and show them on the block grid.
- [ ] Downbeat tracking with a learned PyTorch model instead of the heuristic.
- [ ] A beat grid that follows the tracked beats inside each bar, not equal
      divisions.
- [ ] Seventh chords and voice-leading-aware suggestions (SATB-style output for
      arrangers).
- [ ] A small web UI for dragging blocks.

## Licence

MIT. See [LICENSE](LICENSE).
