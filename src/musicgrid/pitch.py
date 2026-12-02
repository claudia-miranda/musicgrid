"""Transposition and time-stretching with Spotify's Pedalboard."""
from __future__ import annotations

import numpy as np
import torch


def _fit_length(x: torch.Tensor, n: int) -> torch.Tensor:
    if x.shape[-1] >= n:
        return x[..., :n]
    return torch.nn.functional.pad(x, (0, n - x.shape[-1]))


def shift(audio: torch.Tensor, sr: int, semitones: float = 0.0, target_len: int | None = None) -> torch.Tensor:
    """Transpose ``audio`` by ``semitones`` and stretch it to ``target_len`` samples.

    Both changes happen in one pass of Pedalboard's ``time_stretch`` (Rubber
    Band), so pitch and tempo are changed independently of each other.
    """
    n_in = audio.shape[-1]
    target_len = n_in if target_len is None else int(target_len)
    stretch = n_in / max(target_len, 1)  # >1 speeds up
    if abs(semitones) < 1e-6 and abs(stretch - 1.0) < 1e-4:
        return _fit_length(audio.clone(), target_len)
    if n_in == 0:
        return torch.zeros(audio.shape[0], target_len)

    import pedalboard

    x = np.ascontiguousarray(audio.detach().cpu().numpy(), dtype=np.float32)
    if hasattr(pedalboard, "time_stretch"):
        y = pedalboard.time_stretch(
            x, float(sr), stretch_factor=float(stretch), pitch_shift_in_semitones=float(semitones)
        )
    else:  # older Pedalboard: pitch only, then resample-free length fit
        y = pedalboard.Pedalboard([pedalboard.PitchShift(semitones=float(semitones))])(x, sr)
    return _fit_length(torch.from_numpy(np.asarray(y, dtype=np.float32)), target_len)
