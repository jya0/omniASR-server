"""Type aliases for functional programming patterns.

This module defines domain-specific types for clarity and type safety.
All types are pure data - no behavior, no side effects.
"""

from typing import Callable, Iterator, Literal
from dataclasses import dataclass
import numpy as np

# =============================================================================
# Audio Types
# =============================================================================

# Audio samples: Float32 normalized to [-1.0, 1.0]
Audio = np.ndarray

# Audio transformation function (pure: Audio -> Audio)
AudioTransform = Callable[[Audio], Audio]

# Sample rate in Hz
SampleRate = int


# =============================================================================
# VAD Types
# =============================================================================

# VAD state machine modes
VADMode = Literal["IDLE", "PRE_SPEECH", "SPEECH", "HANGOVER"]

# Constants for VAD modes (for backward compatibility)
IDLE = "IDLE"
PRE_SPEECH = "PRE_SPEECH"
SPEECH = "SPEECH"
HANGOVER = "HANGOVER"


# =============================================================================
# Transcription Types
# =============================================================================

# Transcription text
Text = str

# Language code (e.g., "eng_Latn", "ara_Arab")
LanguageCode = str | None
