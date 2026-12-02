"""Find the motifs of Invention No. 1 in a real performance.

    python examples/invention1_recording.py work/recordings/kolodin-bwv772.wav

1. Transcribe the audio to notes with Spotify's Basic Pitch (ONNX model).
2. Align the transcription to the score with dynamic time warping, which maps
   performance seconds to score beats. Only the timing comes from the score:
   the pitches, and the split into two hands, come from the audio.
3. Score the transcription against the score: note precision and recall.
4. Clean up the transcription (octave ghosts, extra simultaneous notes), split
   it into two hands, quantise to sixteenths and run the motif finder on it.
5. Compare the motifs found with the hand-checked annotation.

The recording is not part of the repository; see data/recordings.md.
Outputs go to work/recordings/ (gitignored).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import librosa
import numpy as np

from musicgrid.motif import Score, SNote, find_cells, load_midi, seed_from_score

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT / "data" / "scores" / "bach-invention-01.mid"
ANNOT = ROOT / "data" / "annotations" / "bach-invention-01.motifs.json"
FPS = 50  # performance frames per second
SPB = 16  # score frames per beat
TOL_S = 0.10  # onset tolerance for note matching, seconds


def transcribe(audio: Path) -> list[tuple[float, float, int, float]]:
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict

    _, midi, notes = predict(str(audio), build_icassp_2022_model_path(FilenameSuffix.onnx))
    midi.write(str(audio.with_suffix(".basicpitch.mid")))
    return sorted((float(a), float(b), int(p), float(v)) for a, b, p, v, *_ in notes)


def roll(onsets, ends, pitches, n_frames, rate):
    """Chroma plus pitch features, with note onsets weighted over sustain."""
    r = np.zeros((12 + 88, n_frames))
    for a, b, p in zip(onsets, ends, pitches):
        i, j = int(a * rate), max(int(a * rate) + 1, int(b * rate))
        for rows, w in (([p % 12], 1.0), ([12 + p - 21], 1.0)):
            r[rows, i:j] += 0.3 * w
            r[rows, i:i + 2] += w
    return r / (np.linalg.norm(r, axis=0, keepdims=True) + 1e-9)


def align(score: Score, perf) -> tuple[np.ndarray, np.ndarray]:
    """DTW path as matching (score beats, performance seconds), monotone."""
    ref = [n for v in score.voices for n in v]
    S = roll([n.onset for n in ref], [n.onset + n.duration for n in ref], [n.pitch for n in ref],
             int(score.end * SPB) + 2, SPB)
    P = roll([a for a, *_ in perf], [b for _, b, *_ in perf], [p for _, _, p, _ in perf],
             int(max(b for _, b, *_ in perf) * FPS) + 2, FPS)
    _, wp = librosa.sequence.dtw(C=1 - S.T @ P, subseq=False)
    wp = wp[::-1]
    beats, secs = wp[:, 0] / SPB, wp[:, 1] / FPS
    # one performance time per score frame (median), then force monotone
    ub = np.unique(beats)
    us = np.array([np.median(secs[beats == b]) for b in ub])
    return ub, np.maximum.accumulate(us)


def match(ref, est, tol):
    """Greedy one-to-one matching on exact pitch and onset within tol."""
    used, hits = set(), []
    for k, (t, p) in enumerate(ref):
        best = None
        for j, (u, q) in enumerate(est):
            if j in used or q != p or abs(u - t) > tol:
                continue
            if best is None or abs(u - t) < abs(est[best][0] - t):
                best = j
        if best is not None:
            used.add(best)
            hits.append((k, best))
    return hits, used


def events(perf, sec2beat) -> list[list[tuple[float, int, float]]]:
    """Transcribed notes grouped by sixteenth: (beat, pitch, end beat), low to high.

    Octave ghosts (a note 12, 19 or 24 semitones above a louder note at the same
    sixteenth) are dropped and repeated pitches merged. At most two notes are
    kept, the top and the bottom one.
    """
    groups: dict[float, list] = {}
    for a, b, p, v in perf:
        q = round(float(sec2beat(a)) * 4) / 4
        groups.setdefault(q, []).append((q, p, v, float(sec2beat(b))))
    out = []
    for q in sorted(groups):
        g = sorted(groups[q], key=lambda n: n[1])
        g = [n for n in g if not any(m[1] in (n[1] - 12, n[1] - 19, n[1] - 24) and m[2] >= n[2] for m in g)]
        g = list({n[1]: n for n in g}.values())
        g = [g[0], g[-1]] if len(g) >= 2 else g
        out.append([(n[0], n[1], n[3]) for n in g])
    return out


def split_nearest(evs) -> list[list[tuple]]:
    """First version: each lone note goes to the hand whose last pitch is nearest."""
    hands, last = [[], []], [72, 48]
    for g in evs:
        if len(g) == 2:
            picks = [(0, g[1]), (1, g[0])]
        else:
            n = g[0]
            hand = 0 if abs(n[1] - last[0]) <= abs(n[1] - last[1]) else 1
            picks = [(hand, n)]
        for hand, n in picks:
            hands[hand].append(n)
            last[hand] = n[1]
    return hands


def split_lines(evs, beam: int = 400, overlap_cost: float = 1.0, drop_cost: float = 5.0,
                repeat_cost: float = 1.5, cross_cost: float = 4.0) -> list[list[tuple]]:
    """Choose the hand of every note at once, so each hand's line is smooth.

    A beam search over the whole piece decides who played each note, minimising
    the leaps within each hand. A leap costs the square root of its size in
    semitones, so an octave (cost 3.5) is not twelve times worse than a step:
    Bach's lines leap often. A leap after a rest of more than a beat counts
    half, since a hand may re-enter anywhere. Extra costs: giving a hand a new
    note while its previous note is still sounding (each hand plays one line),
    and repeating the hand's previous pitch (usually a sustained note detected
    twice), and the hands crossing (a right-hand note below the left hand's
    last note, or the other way round). When two notes start together they go to different hands, the top
    one to the right, or one of them is dropped as a transcription error (a
    re-detected note, or one quantised to the wrong sixteenth) at ``drop_cost``.
    """
    def step(prev, n):
        if prev is None:
            return 0.0
        leap = abs(n[1] - prev[1]) ** 0.5 * (0.5 if n[0] - prev[0] > 1 else 1.0)
        return (leap + (overlap_cost if prev[2] - n[0] > 0.125 else 0.0)
                + (repeat_cost if n[1] == prev[1] else 0.0))

    def lone(r, l, n):
        return [((n, l), [(0, n)]), ((r, n), [(1, n)])]

    # state: (last note of right hand, last note of left hand) -> (cost, back pointer).
    # Each hand starts from a home pitch (G4 and C3), so a hand playing alone at
    # the start is not given to the other hand.
    layers = [{((-1.0, 67, -1.0), (-1.0, 48, -1.0)): (0.0, None, None)}]
    for g in evs:
        new: dict = {}
        for (r, l), (c, *_) in layers[-1].items():
            if len(g) == 2:
                options = [((g[1], g[0]), [(0, g[1]), (1, g[0])])]
                options += [(k, p + [(None, x)]) for keep, x in ((g[0], g[1]), (g[1], g[0]))
                            for k, p in lone(r, l, keep)]
            else:
                options = lone(r, l, g[0])
            for key, picks in options:
                picks = [(h, n) for h, n in picks if h is not None]
                cost = c + (len(g) - len(picks)) * drop_cost
                cost += sum(step(r if h == 0 else l, n) for h, n in picks)
                nr, nl = key
                if nr is not None and nl is not None and nr[1] < nl[1]:
                    cost += cross_cost
                if key not in new or cost < new[key][0]:
                    new[key] = (cost, (r, l), picks)
        layers.append(dict(sorted(new.items(), key=lambda kv: kv[1][0])[:beam]))
    key = min(layers[-1], key=lambda k: layers[-1][k][0])
    hands: list[list[tuple]] = [[], []]
    for layer in reversed(layers[1:]):
        _, prev, picks = layer[key]
        for h, n in picks:
            hands[h].append(n)
        key = prev
    return [sorted(n for n in h if n[0] >= 0) for h in hands]


def to_score(perf, sec2beat, split=split_lines) -> Score:
    """Two monophonic hands from the transcription, quantised to sixteenths."""
    voices: list[list[SNote]] = [[], []]
    for hand, notes in enumerate(split(events(perf, sec2beat))):
        for i, (q, p, _) in enumerate(notes):
            nxt = notes[i + 1][0] if i + 1 < len(notes) else q + 0.25
            voices[hand].append(SNote(q, nxt - q, p, hand))
    return Score(voices)


def seeds(score: Score, annot: dict) -> dict:
    cells = {}
    for name, m in annot["motifs"].items():
        bar, beat = map(float, m["start"].split(":"))
        cell, notes = seed_from_score(score, m["voice"], score.beat_of(int(bar), beat), len(m["notes"]))
        cells[name] = (cell, notes[0].pitch, {"free_last": m["free_last_interval"], "seed_onset": notes[0].onset})
    return cells


def tag_key(voice, motif, transform, scale, beat):
    return (voice, motif, transform, float(scale), round(beat * 4) / 4)


def main(audio: Path) -> None:
    score = load_midi(SCORE)
    annot = json.loads(ANNOT.read_text())
    perf = transcribe(audio)
    beats, secs = align(score, perf)
    beat2sec = lambda b: np.interp(b, beats, secs)
    sec2beat = lambda t: np.interp(t, secs, beats)

    # 1. transcription accuracy, in performance time
    ref = [(float(beat2sec(n.onset)), n.pitch) for v in score.voices for n in v]
    est = [(a, p) for a, _, p, _ in perf]
    hits, used = match(ref, est, TOL_S)
    P, R = len(hits) / len(est), len(hits) / len(ref)
    octave = sum(1 for j, (u, q) in enumerate(est) if j not in used
                 and any(abs(u - t) <= TOL_S and (q - p) in (12, 19, 24) for t, p in ref))
    print(f"Basic Pitch: {len(est)} notes for {len(ref)} in the score")
    print(f"  onset+pitch within {TOL_S * 1000:.0f} ms: precision {P:.0%}, recall {R:.0%}, F1 {2 * P * R / (P + R):.0%}")
    print(f"  {octave} of the {len(est) - len(hits)} extra notes are octave or twelfth ghosts of a real note")
    tempo = 60 * (beats[-1] - beats[0]) / (secs[-1] - secs[0])
    print(f"  average tempo {tempo:.0f} quarter notes per minute")

    # 2. motifs in the transcription vs the annotation
    tscore = to_score(perf, sec2beat)
    ref_notes = {(v, round(n.onset * 4) / 4): n.pitch for v, vs in enumerate(score.voices) for n in vs}
    got = {(v, n.onset): n.pitch for v, vs in enumerate(tscore.voices) for n in vs}
    same = sum(1 for k, p in got.items() if ref_notes.get(k) == p)
    print(f"\nCleaned and split into hands: {sum(map(len, tscore.voices))} notes; "
          f"{same} match the score note in the same hand at the same sixteenth "
          f"({same / len(ref_notes):.0%} of the score)")

    occ = find_cells(tscore, seeds(score, annot))
    found = {tag_key(o.voice, o.cell, o.transform, o.scale, o.onset): o for o in occ}
    truth = {}
    for t in annot["tags"]:
        bar, beat = t["start"].split(":")
        truth[tag_key(t["voice"], t["motif"], t["transform"], t["scale"], score.beat_of(int(bar), float(beat)))] = t
    tp = set(found) & set(truth)
    print(f"Motif finder on the transcription: {len(found)} motifs found, {len(tp)} of the "
          f"{len(truth)} annotated motifs recovered (recall {len(tp) / len(truth):.0%}, "
          f"precision {len(tp) / max(1, len(found)):.0%})")

    def why(t):
        k = (t["voice"], score.beat_of(*map(float, t["start"].split(":"))))
        v, b = t["voice"], k[1]
        idx = t["first_note_index"]
        want = [n.pitch for n in score.voices[v][idx:idx + t["n_notes"]]]
        have = [got.get((v, round(n.onset * 4) / 4)) for n in score.voices[v][idx:idx + t["n_notes"]]]
        bad = sum(1 for a, c in zip(want, have) if a != c)
        return "a note missing or wrong" if bad == 1 else f"{bad} notes missing or wrong" if bad else "notes all present"

    missed = [truth[k] for k in truth if k not in tp]
    reasons = Counter(why(t) for t in missed)
    print("  missed:", dict(reasons))
    for t in missed:
        print(f"    {t['hand']:<5} {t['start']:>8} {t['motif']}{t['transform']} x{t['scale']:g}  {' '.join(t['notes'])}: {why(t)}")
    extra = [found[k] for k in found if k not in tp]
    print(f"  extra: {len(extra)}")
    for o in extra:
        print(f"    {'right' if o.voice == 0 else 'left':<5} {tscore.bar_beat(o.onset):>8} {o.tag():<6} "
              f"{' '.join(librosa.midi_to_note(n.pitch, unicode=False) for n in o.notes)}")

    out = audio.with_suffix(".motifs.json")
    out.write_text(json.dumps({
        "audio": audio.name, "transcription": {"notes": len(est), "precision": P, "recall": R},
        "motifs": {"found": len(found), "recovered": len(tp), "annotated": len(truth)},
        "found": [{"hand": "right" if o.voice == 0 else "left", "start": tscore.bar_beat(o.onset), "tag": o.tag()} for o in occ],
    }, indent=1))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "work" / "recordings" / "kolodin-bwv772.wav")
