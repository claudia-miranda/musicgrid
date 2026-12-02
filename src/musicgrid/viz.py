"""Draw a song as a grid of blocks: one row per stem, one column per cell."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import Song


def block_energy(song: Song, subdivision: int = 1) -> tuple[list[str], np.ndarray]:
    grid = song.grid.with_subdivision(subdivision)
    b = (grid.boundaries * song.sr).round().astype(int)
    names = list(song.stems)
    E = np.zeros((len(names), grid.n_cells))
    for r, name in enumerate(names):
        x = song.stems[name].mean(0).numpy()
        for c in range(grid.n_cells):
            seg = x[b[c] : b[c + 1]]
            E[r, c] = 20 * np.log10(np.sqrt(np.mean(seg**2)) + 1e-6) if len(seg) else -120
    return names, E


def plot_blocks(song: Song, path: str | Path, subdivision: int = 1) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, E = block_energy(song, subdivision)
    n_cells = E.shape[1]
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * n_cells), 0.6 * len(names) + 1.6))
    top = float(E.max())
    ax.imshow(E, aspect="auto", cmap="Greens", vmin=top - 45, vmax=top, interpolation="nearest")
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(np.arange(-0.5, n_cells, subdivision), minor=False, labels=[])
    ax.grid(axis="x", color="white", linewidth=2)
    ax.set_xticks(np.arange(n_cells), minor=True)
    ax.tick_params(axis="x", which="both", length=0)

    detected = song.analysis.get("chords", [])
    suggested = [c["chord"] for c in song.analysis.get("suggested_chords", {}).get("cells", [])]
    if len(detected) == n_cells:
        ax.text(-0.6, -0.65, "heard", ha="right", va="bottom", fontsize=8, color="0.4")
        for c, ch in enumerate(detected):
            ax.text(c, -0.65, ch, ha="center", va="bottom", fontsize=8)
    if len(suggested) == n_cells:
        ax.text(-0.6, len(names) - 0.4, "for vocals", ha="right", va="top", fontsize=8, color="#7a3cff")
        for c, ch in enumerate(suggested):
            ax.text(c, len(names) - 0.4, ch, ha="center", va="top", fontsize=8, color="#7a3cff")
    key = song.analysis.get("key", "")
    tempo = song.analysis.get("tempo")
    title = song.path.name + (f"  ·  {key}" if key else "") + (f"  ·  {tempo:.0f} BPM" if tempo else "")
    ax.set_title(title, pad=24, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
