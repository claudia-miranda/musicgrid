"""Piano roll of a score with every occurrence of each cell highlighted."""
from __future__ import annotations

from pathlib import Path

from .motif import Occurrence, Score

# One hue family per cell; darker = original direction, lighter = transformed.
# Cells get hue families in name order (a, b, c or 1, 2, 3).
FAMILIES = [
    {"T": "#534AB7", "I": "#AFA9EC", "R": "#26215C", "RI": "#CECBF6"},  # purple
    {"T": "#0F6E56", "I": "#5DCAA5", "R": "#04342C", "RI": "#9FE1CB"},  # teal
    {"T": "#D85A30", "I": "#F0997B", "R": "#712B13", "RI": "#F5C4B3"},  # coral
    {"T": "#993556", "I": "#ED93B1", "R": "#4B1528", "RI": "#F4C0D1"},  # pink
]
FREE = "#c8c8c8"


def plot_cells(score: Score, occ: list[Occurrence], path: str | Path, bars: tuple[int, int] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    bpb = score.beats_per_bar
    lo, hi = (0.0, score.end) if bars is None else ((bars[0] - 1) * bpb, bars[1] * bpb)
    owner = {(o.voice, o.start + j): o for o in occ for j in range(o.length)}
    cells = sorted({o.cell for o in occ})
    family = {c: FAMILIES[i % len(FAMILIES)] for i, c in enumerate(cells)}
    pitches = [n.pitch for v in score.voices for n in v]
    fig, ax = plt.subplots(figsize=(max(8, (hi - lo) * 0.42), 5.2))
    for v, notes in enumerate(score.voices):
        for i, n in enumerate(notes):
            if not lo <= n.onset < hi:
                continue
            o = owner.get((v, i))
            colour = family[o.cell][o.transform] if o else FREE
            ax.add_patch(Rectangle((n.onset, n.pitch - 0.42), n.duration * 0.92, 0.84,
                                   color=colour, ec="black" if o and (o.mismatches or o.scale != 1) else "none", lw=0.6))
    for o in occ:
        if lo <= o.onset < hi:
            top = max(n.pitch for n in o.notes) + 1.2
            ax.text(o.onset, top, o.tag(), fontsize=7, va="bottom")
    for b in range(int(lo // bpb), int(hi // bpb) + 1):
        ax.axvline(b * bpb, color="0.85", lw=0.8, zorder=0)
        if b * bpb < hi:
            ax.text(b * bpb + 0.05, min(pitches) - 3, str(b + 1), fontsize=7, color="0.5")
    ax.set_xlim(lo, hi)
    ax.set_ylim(min(pitches) - 4, max(pitches) + 4)
    names = "C C# D Eb E F F# G G# A Bb B".split()
    ticks = [p for p in range(min(pitches), max(pitches) + 1) if p % 12 == 0]
    ax.set_yticks(ticks, [f"C{p // 12 - 1}" for p in ticks])
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    handles = [Patch(color=family[c][t], label=f"{c}{'' if t == 'T' else ' ' + t}")
               for c in cells for t in ("T", "I", "R", "RI") if any(o.cell == c and o.transform == t for o in occ)]
    handles.append(Patch(color=FREE, label="free counterpoint"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    ax.set_title(f"{score.title}: where the cells return  (I = inverted, R = retrograde, ×2 = augmented, ~ = altered)", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
