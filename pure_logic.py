"""Pure functions for omniASR streaming - no I/O, no state mutation, no globals.

This module contains ONLY pure functions that:
- Always return the same output for the same input
- Have no side effects (no I/O, no mutation, no randomness)
- Have no dependency on global mutable state

All config values are passed as explicit parameters.
"""

from dataclasses import dataclass
from typing import Callable
from functools import reduce, lru_cache
from collections import Counter
from difflib import SequenceMatcher
import re
import numpy as np

from fp_types import Audio, VADMode, IDLE, PRE_SPEECH, SPEECH, HANGOVER
from result import Result, Ok, Err, ErrorCode


# =============================================================================
# Audio Processing (Pure)
# =============================================================================

def normalize_audio(audio: Audio) -> Audio:
    """
    Normalize audio to float32 in range [-1.0, 1.0].
    
    Pure: input -> output, no side effects.
    """
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if len(audio) > 0 and np.abs(audio).max() > 1.0:
        audio = audio / 32768.0
    return audio


def get_rms(audio: Audio) -> float:
    """
    Calculate RMS energy of audio.
    
    Pure: input -> output.
    """
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))


def energy_gate(audio: Audio, threshold: float) -> bool:
    """
    Check if audio has enough energy to be speech.
    
    Pure: (audio, threshold) -> bool
    
    Returns:
        True if audio should be processed (energy above threshold)
        False if audio is too quiet (likely silence/noise)
    """
    return get_rms(audio) >= threshold


# =============================================================================
# Text Validation (Pure)
# =============================================================================

# Blocklist of known hallucination phrases
BLOCKLIST = (
    "noise",
    "Amara.org",
    "Subtitles by",
    "Translated by",
    "Copyright",
)


def is_blocklisted(text: str) -> bool:
    """
    Check if text contains blocklisted phrases.
    
    Pure: text -> bool
    """
    lower_text = text.lower()
    return any(phrase.lower() in lower_text for phrase in BLOCKLIST)


def check_character_ratio(text: str, min_ratio: float = 0.8) -> bool:
    """
    Check if text contains mostly valid characters (Arabic/English).
    
    Pure: (text, min_ratio) -> bool
    
    Returns:
        True if valid character ratio is above min_ratio
    """
    if not text:
        return True
    
    # Match Arabic, English, digits, whitespace, and common punctuation
    valid_pattern = re.compile(r'[\u0600-\u06FFa-zA-Z0-9\s.,?!\'":;()\-]')
    valid_chars = len(valid_pattern.findall(text))
    total_chars = len(text)
    
    return total_chars == 0 or (valid_chars / total_chars) >= min_ratio


def check_word_repetition(
    text: str,
    max_consecutive_repeat: int,
    max_same_word_ratio: float
) -> bool:
    """
    Check for abnormal word repetition patterns.
    
    Pure: (text, max_repeat, max_ratio) -> bool
    
    Returns:
        True if text looks normal
        False if suspicious repetition pattern detected
    """
    if not text or len(text.strip()) < 3:
        return False  # Too short is suspicious
    
    words = text.lower().split()
    if len(words) < 2:
        return True  # Too few words to check
    
    # Check consecutive repetition
    repeat_count = 1
    for i in range(1, len(words)):
        if words[i] == words[i-1]:
            repeat_count += 1
            if repeat_count > max_consecutive_repeat:
                return False
        else:
            repeat_count = 1
    
    # Check overall same-word ratio
    if len(words) >= 4:
        word_counts = Counter(words)
        _, top_count = word_counts.most_common(1)[0]
        ratio = top_count / len(words)
        
        if ratio > max_same_word_ratio and top_count >= 3:
            return False
    
    return True


def check_speaking_rate(
    word_count: int,
    audio_duration: float,
    max_words_per_second: float
) -> bool:
    """
    Check if speaking rate is humanly possible.
    
    Pure: (word_count, duration, max_rate) -> bool
    
    Returns:
        True if speaking rate is plausible
        False if rate exceeds human capability (>9 words/sec)
    """
    if audio_duration <= 0.1:
        return True  # Too short to measure
    
    words_per_second = word_count / audio_duration
    return words_per_second <= max_words_per_second


def validate_text(
    text: str,
    audio_duration: float | None,
    max_consecutive_repeat: int,
    max_same_word_ratio: float,
    max_words_per_second: float
) -> Result[str]:
    """
    Validate transcription text for hallucinations.
    
    Pure: (text, duration, config...) -> Result[str]
    
    Returns:
        Ok(text) if text is valid
        Err with code if hallucination detected
    """
    if not text:
        return Ok("")  # Empty is valid
    
    text = text.strip()
    
    # Blocklist check
    if is_blocklisted(text):
        return Err("Blocked phrase detected", ErrorCode.BLOCKLIST)
    
    # Character ratio check
    if not check_character_ratio(text):
        return Err("Invalid character ratio", ErrorCode.INVALID_PATTERN)
    
    # Word repetition check
    if not check_word_repetition(text, max_consecutive_repeat, max_same_word_ratio):
        return Err("Abnormal word repetition", ErrorCode.HALLUCINATION)
    
    # Speaking rate check
    if audio_duration is not None:
        word_count = len(text.split())
        if not check_speaking_rate(word_count, audio_duration, max_words_per_second):
            return Err("Impossible speaking rate", ErrorCode.TOO_FAST)
    
    return Ok(text)


# =============================================================================
# LocalAgreement (Pure)
# =============================================================================

@dataclass(frozen=True)
class LocalAgreementState:
    """Immutable state for LocalAgreement algorithm."""
    history: tuple[str, ...]
    confirmed: str
    
    @classmethod
    def initial(cls) -> "LocalAgreementState":
        """Create initial state."""
        return cls(history=(), confirmed="")


@dataclass(frozen=True)
class AgreementResult:
    """Result from LocalAgreement processing."""
    confirmed_text: str
    pending_text: str
    is_final: bool
    
    @property
    def full_text(self) -> str:
        """Get full text (confirmed + pending)."""
        if self.confirmed_text and self.pending_text:
            return f"{self.confirmed_text} {self.pending_text}".strip()
        return self.confirmed_text or self.pending_text


@lru_cache(maxsize=256)
def get_common_prefix(text1: str, text2: str) -> str:
    """
    Get the longest common prefix between two texts (word-level).
    
    Pure & Cached: same inputs always produce same output.
    """
    words1 = text1.split()
    words2 = text2.split()
    
    common = []
    for w1, w2 in zip(words1, words2):
        if w1.lower() == w2.lower():
            common.append(w1)
        else:
            break
    
    return " ".join(common)


def texts_agree(text1: str, text2: str, min_ratio: float) -> bool:
    """
    Check if two texts agree (similar enough).
    
    Pure: (text1, text2, min_ratio) -> bool
    """
    if not text1 or not text2:
        return False
    
    t1 = text1.lower().strip()
    t2 = text2.lower().strip()
    
    if t1 == t2:
        return True
    
    if t1.startswith(t2) or t2.startswith(t1):
        return True
    
    ratio = SequenceMatcher(None, t1, t2).ratio()
    return ratio >= min_ratio


def find_agreed_prefix(history: tuple[str, ...], min_agreement: int) -> str | None:
    """
    Find prefix that all recent transcriptions agree on.
    
    Pure: (history, min_agreement) -> prefix or None
    """
    if len(history) < min_agreement:
        return None
    
    recent = history[-min_agreement:]
    
    if not recent[0]:
        return None
    
    # Use reduce to find common prefix across all
    result = reduce(
        lambda acc, text: get_common_prefix(acc, text) if acc else "",
        recent[1:],
        recent[0]
    )
    
    if not result:
        return None
    
    # Verify all agree on this prefix
    for text in recent:
        if not text.lower().startswith(result.lower()):
            return None
    
    return result


def local_agreement_process(
    state: LocalAgreementState,
    transcription: str,
    is_final: bool,
    min_agreement: int,
    prefix_match_ratio: float
) -> tuple[LocalAgreementState, AgreementResult]:
    """
    Process a new transcription and return confirmed/pending text.
    
    Pure: (state, transcription, is_final, config...) -> (new_state, result)
    """
    transcription = transcription.strip()
    
    if is_final:
        # Final transcription - confirm everything
        full_text = state.confirmed
        if transcription:
            if transcription.startswith(state.confirmed):
                pending = transcription[len(state.confirmed):].strip()
            else:
                pending = transcription
            if pending:
                full_text = f"{state.confirmed} {pending}".strip() if state.confirmed else pending
        
        # Reset state for next utterance
        new_state = LocalAgreementState.initial()
        return new_state, AgreementResult(
            confirmed_text=full_text,
            pending_text="",
            is_final=True
        )
    
    # Add to history
    new_history = state.history + (transcription,)
    
    # Trim history to avoid unbounded growth
    max_history = min_agreement * 3
    if len(new_history) > max_history:
        new_history = new_history[-min_agreement * 2:]
    
    # Find agreed prefix
    agreed_prefix = find_agreed_prefix(new_history, min_agreement)
    
    new_confirmed = state.confirmed
    if agreed_prefix and len(agreed_prefix) > len(state.confirmed):
        new_confirmed = agreed_prefix
        new_history = ()  # Reset history after confirmation
    
    # Pending is what's beyond confirmed in latest transcription
    if transcription.lower().startswith(new_confirmed.lower()):
        pending = transcription[len(new_confirmed):].strip()
    else:
        pending = transcription
    
    new_state = LocalAgreementState(history=new_history, confirmed=new_confirmed)
    
    return new_state, AgreementResult(
        confirmed_text=new_confirmed,
        pending_text=pending,
        is_final=False
    )


# =============================================================================
# VAD State Machine (Pure)
# =============================================================================

@dataclass(frozen=True)
class VADState:
    """Immutable state for VAD state machine."""
    mode: VADMode
    candidate_buffer: tuple[np.ndarray, ...]
    candidate_duration: float
    hangover_samples: int
    
    @classmethod
    def initial(cls) -> "VADState":
        """Create initial state."""
        return cls(
            mode=IDLE,
            candidate_buffer=(),
            candidate_duration=0.0,
            hangover_samples=0
        )


def vad_process(
    state: VADState,
    audio: np.ndarray,
    is_speech_raw: bool,
    min_speech_duration: float,
    silence_duration: float,
    sample_rate: int
) -> tuple[VADState, list[np.ndarray], bool]:
    """
    Process audio chunk through VAD state machine.
    
    Pure: (state, audio, is_speech, config...) -> (new_state, chunks, speech_ended)
    
    State transitions:
    - IDLE + speech -> PRE_SPEECH
    - PRE_SPEECH + enough duration -> SPEECH
    - PRE_SPEECH + silence -> IDLE
    - SPEECH + silence -> HANGOVER
    - HANGOVER + speech -> SPEECH
    - HANGOVER + enough silence -> IDLE (speech_ended=True)
    """
    audio_duration = len(audio) / sample_rate
    silence_samples = int(silence_duration * sample_rate)
    
    match (state.mode, is_speech_raw):
        case ("IDLE", True):
            # Start collecting potential speech
            return (
                VADState(
                    mode=PRE_SPEECH,
                    candidate_buffer=(audio,),
                    candidate_duration=audio_duration,
                    hangover_samples=0
                ),
                [],
                False
            )
        
        case ("IDLE", False):
            # Still idle, drop audio
            return state, [], False
        
        case ("PRE_SPEECH", True):
            # Continue collecting
            new_duration = state.candidate_duration + audio_duration
            new_buffer = state.candidate_buffer + (audio,)
            
            if new_duration >= min_speech_duration:
                # Confirmed speech! Flush buffer
                return (
                    VADState(
                        mode=SPEECH,
                        candidate_buffer=(),
                        candidate_duration=0.0,
                        hangover_samples=0
                    ),
                    list(new_buffer),
                    False
                )
            else:
                # Keep collecting
                return (
                    VADState(
                        mode=PRE_SPEECH,
                        candidate_buffer=new_buffer,
                        candidate_duration=new_duration,
                        hangover_samples=0
                    ),
                    [],
                    False
                )
        
        case ("PRE_SPEECH", False):
            # False alarm, discard and return to idle
            return VADState.initial(), [], False
        
        case ("SPEECH", True):
            # Continuing speech
            return state, [audio], False
        
        case ("SPEECH", False):
            # Speech ended, enter hangover
            return (
                VADState(
                    mode=HANGOVER,
                    candidate_buffer=(),
                    candidate_duration=0.0,
                    hangover_samples=len(audio)
                ),
                [audio],
                False
            )
        
        case ("HANGOVER", True):
            # Speech resumed
            return (
                VADState(
                    mode=SPEECH,
                    candidate_buffer=(),
                    candidate_duration=0.0,
                    hangover_samples=0
                ),
                [audio],
                False
            )
        
        case ("HANGOVER", False):
            # Continuing silence
            new_hangover = state.hangover_samples + len(audio)
            
            if new_hangover >= silence_samples:
                # Hangover finished, end of utterance
                return VADState.initial(), [audio], True
            else:
                # Keep hanging over
                return (
                    VADState(
                        mode=HANGOVER,
                        candidate_buffer=(),
                        candidate_duration=0.0,
                        hangover_samples=new_hangover
                    ),
                    [audio],
                    False
                )
        
        case _:
            # Fallback (shouldn't happen)
            return state, [], False


# =============================================================================
# Audio Buffer (Pure)
# =============================================================================

@dataclass(frozen=True)
class AudioBufferState:
    """Immutable state for audio buffer."""
    segments: tuple[np.ndarray, ...]
    total_samples: int
    
    @classmethod
    def initial(cls) -> "AudioBufferState":
        """Create empty buffer state."""
        return cls(segments=(), total_samples=0)
    
    @property
    def duration(self) -> float:
        """Duration in seconds (assuming 16kHz)."""
        return self.total_samples / 16000


@dataclass(frozen=True)
class AudioChunk:
    """A chunk of audio with metadata."""
    audio: np.ndarray
    start_time: float
    end_time: float
    is_final: bool = False


def buffer_add(
    state: AudioBufferState,
    audio: np.ndarray,
    max_samples: int
) -> AudioBufferState:
    """
    Add audio to buffer, trimming if needed.
    
    Pure: (state, audio, max_samples) -> new_state
    """
    new_segments = state.segments + (audio,)
    new_total = state.total_samples + len(audio)
    
    # Trim if too large
    if new_total > max_samples:
        # Concatenate and keep only recent
        full = np.concatenate(new_segments) if new_segments else np.array([])
        keep_samples = max_samples // 2
        if len(full) > keep_samples:
            trimmed = full[-keep_samples:]
            return AudioBufferState(
                segments=(trimmed,),
                total_samples=len(trimmed)
            )
    
    return AudioBufferState(segments=new_segments, total_samples=new_total)


def buffer_get_window(
    state: AudioBufferState,
    sample_rate: int
) -> AudioChunk | None:
    """
    Get all accumulated audio as a chunk.
    
    Pure: (state, sample_rate) -> AudioChunk or None
    """
    if not state.segments or state.total_samples == 0:
        return None
    
    full = np.concatenate(state.segments)
    
    return AudioChunk(
        audio=full,
        start_time=0.0,
        end_time=len(full) / sample_rate,
        is_final=False
    )


def buffer_clear() -> AudioBufferState:
    """
    Return empty buffer state.
    
    Pure: () -> empty_state
    """
    return AudioBufferState.initial()


# =============================================================================
# Pipeline Composition (Pure)
# =============================================================================

def compose(*transforms: Callable[[Audio], Audio]) -> Callable[[Audio], Audio]:
    """
    Compose multiple audio transforms into one.
    
    Pure: (*transforms) -> combined_transform
    
    Usage:
        pipeline = compose(normalize_audio, apply_filter, apply_gate)
        result = pipeline(audio)
    """
    def pipeline(audio: Audio) -> Audio:
        for transform in transforms:
            audio = transform(audio)
        return audio
    return pipeline
