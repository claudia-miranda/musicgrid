"""Command line: ``musicgrid analyse | chords | show | render``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="musicgrid", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyse", help="separate stems (if given audio) and find bars, key and chords")
    a.add_argument("source", help="a local audio file, or a song folder that already has stems/")
    a.add_argument("-o", "--out", help="song folder to write (default work/<name>)")
    a.add_argument("--model", default="htdemucs_6s", help="Demucs model (htdemucs_6s has guitar and piano)")
    a.add_argument("--beats-per-bar", type=int, default=4)
    a.add_argument("--downbeat", type=int, default=None, help="force which beat (0-based) starts bar 1")

    c = sub.add_parser("chords", help="suggest chords under the vocal line")
    c.add_argument("song")
    c.add_argument("--backend", default="basic-pitch", choices=["basic-pitch", "pyin"])
    c.add_argument("--stem", default="vocals")
    c.add_argument("--subdivision", type=int, default=1, help="cells per bar (2 = half-bars)")

    s = sub.add_parser("show", help="draw the song as blocks (PNG)")
    s.add_argument("song")
    s.add_argument("-o", "--out", default=None)
    s.add_argument("--subdivision", type=int, default=1)

    r = sub.add_parser("render", help="render an arrangement plan (JSON) to audio")
    r.add_argument("plan")
    r.add_argument("-o", "--out", default="renders/mix.wav")

    m = sub.add_parser("cells", help="find motivic cells and their transformations in a score (MIDI)")
    m.add_argument("score", help="MIDI file, one voice per track")
    m.add_argument("--cell", action="append", required=True, metavar="NAME=VOICE:BAR:BEAT:N",
                   help="a seed cell, e.g. a=0:1:1.25:7 (voice 0, bar 1, beat 1.25, 7 notes); repeat for more cells")
    m.add_argument("--tonic", default="C", help="home key (major), for counting scale steps")
    m.add_argument("-o", "--out", default=None, help="PNG piano roll (default: next to the score)")

    args = p.parse_args(argv)

    if args.cmd == "analyse":
        from .pipeline import analyse

        song = analyse(args.source, args.out, args.model, args.beats_per_bar, args.downbeat)
        an = song.analysis
        print(f"{song.path}: {song.grid.n_bars} bars, {an['tempo']:.1f} BPM, key {an['key']}")
        print("chords per bar:", " | ".join(an["chords"]))

    elif args.cmd == "chords":
        from .audio import Song
        from .pipeline import harmonise

        song = Song.load(args.song)
        res = harmonise(song, args.backend, args.stem, args.subdivision)
        print(f"key {res['key']}, {res['n_notes']} notes")
        for cell in res["cells"]:
            alt = ", ".join(cell["alternatives"])
            mark = "" if cell["has_melody"] else "  (no melody)"
            print(f"{cell['cell']:>4}  {cell['start']:7.2f}s  {cell['chord']:<5} {cell['roman']:<5} or {alt}{mark}")

    elif args.cmd == "show":
        from .audio import Song
        from .viz import plot_blocks

        song = Song.load(args.song)
        out = args.out or str(Path(args.song) / "blocks.png")
        plot_blocks(song, out, args.subdivision)
        print("wrote", out)

    elif args.cmd == "cells":
        from .harmony import FLATS, SHARPS
        from .motif import coverage, find_cells, load_midi, seed_from_score
        from .motifviz import plot_cells

        tonic = SHARPS.index(args.tonic) if args.tonic in SHARPS else FLATS.index(args.tonic)
        score = load_midi(args.score, tonic)
        cells = {}
        for spec in args.cell:
            name, rest = spec.split("=")
            voice, bar, beat, n = rest.split(":")
            cell, notes = seed_from_score(score, int(voice), score.beat_of(int(bar), float(beat)), int(n))
            cells[name] = (cell, notes[0].pitch, {"seed_onset": notes[0].onset})
        occ = find_cells(score, cells)
        for o in occ:
            print(f"voice {o.voice}  {score.bar_beat(o.onset):>8}  {o.tag():<6} {o.label()}")
        print(f"{len(occ)} occurrences; cells cover {coverage(score, occ):.0%} of notes")
        out = args.out or str(Path(args.score).with_suffix(".cells.png"))
        plot_cells(score, occ, out)
        print("wrote", out)

    elif args.cmd == "render":
        from .arrange import Arrangement
        from .audio import save_audio

        arr = Arrangement.from_plan(args.plan)
        wav = arr.render()
        save_audio(args.out, wav, arr.sr)
        print(f"wrote {args.out} ({wav.shape[-1] / arr.sr:.1f}s, {len(arr)} blocks)")


if __name__ == "__main__":
    main()
