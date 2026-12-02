"""Stem separation with Demucs (Hybrid Transformer Demucs, PyTorch).

The default model ``htdemucs_6s`` gives six stems: vocals, drums, bass,
guitar, piano and other. ``htdemucs`` gives four (no guitar/piano).
"""
from __future__ import annotations

from pathlib import Path

import torch

from .audio import SR, load_audio


def separate(
    path: str | Path, model_name: str = "htdemucs_6s", device: str | None = None
) -> dict[str, torch.Tensor]:
    """Separate an audio file into stems, returned at the project sample rate."""
    try:
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("stem separation needs Demucs: pip install 'musicgrid[separate]'") from e
    import torchaudio.functional as AF

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = get_model(model_name)
    model.eval()
    wav = load_audio(path, sr=model.samplerate)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(model, ((wav - mean) / std)[None], device=device, split=True, overlap=0.25, progress=True)[0]
    sources = sources.cpu() * std + mean
    out = {}
    for name, src in zip(model.sources, sources):
        out[name] = AF.resample(src, model.samplerate, SR) if model.samplerate != SR else src
    return out
