"""musicgrid: songs as stems x bars, for rearranging, transposing and harmonising."""
from .arrange import Arrangement, Layer, Slot
from .audio import Song, load_audio, save_audio
from .grid import Grid, track
from .harmony import Chord, Key, Note, detect_chords, estimate_key, suggest_chords

__all__ = [
    "Arrangement", "Layer", "Slot", "Song", "load_audio", "save_audio", "Grid", "track",
    "Chord", "Key", "Note", "detect_chords", "estimate_key", "suggest_chords",
]
__version__ = "0.1.0"
