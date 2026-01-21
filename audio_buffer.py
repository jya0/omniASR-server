"""Audio buffer with overlap chunking for streaming ASR."""

import numpy as np
from dataclasses import dataclass
from config import config


try:
    from ten_vad import TenVad
except ImportError:
    TenVad = None


class TenVADWrapper:
    """Wrapper for TenVAD handling buffering and conversion."""
    
    def __init__(self, hop_size: int = 256, threshold: float = 0.5):
        if TenVad is None:
            raise ImportError("TenVAD not installed. Use 'rms' VAD type or install ten-vad.")
            
        self.vad = TenVad(hop_size, threshold)
        self.hop_size = hop_size
        self._buffer = np.array([], dtype=np.int16)
        
    def is_speech(self, audio: np.ndarray) -> bool:
        """
        Check if audio chunk contains speech.
        
        Args:
            audio: Float32 audio chunk (-1.0 to 1.0)
            
        Returns:
            True if any frame in the chunk is detected as speech.
        """
        # Convert to int16
        audio_int16 = (audio * 32768).astype(np.int16)
        
        # Add to buffer
        self._buffer = np.concatenate([self._buffer, audio_int16])
        
        # Process all complete frames
        has_speech = False
        
        while len(self._buffer) >= self.hop_size:
            frame = self._buffer[:self.hop_size]
            self._buffer = self._buffer[self.hop_size:]
            
            _, is_speech_frame = self.vad.process(frame)
            if is_speech_frame:
                has_speech = True
                
        return has_speech

    def reset(self):
        """Reset buffer."""
        self._buffer = np.array([], dtype=np.int16)

@dataclass
class AudioChunk:
    """A chunk of audio with metadata."""
    audio: np.ndarray
    start_time: float  # start time in the stream
    end_time: float    # end time in the stream
    is_final: bool = False  # is this the final chunk (silence detected)?


class AudioBuffer:
    """
    Ring buffer for audio with Growing Window approach for streaming ASR.

    Uses pure functions internally for testability - buffer operations
    are delegated to pure_logic module.
    
    Handles:
    - Accumulating incoming audio
    - Returning entire buffer window for processing
    - Tracking timestamps
    """

    def __init__(
        self,
        sample_rate: int = None,
        max_duration: float = None,
    ):
        self.sample_rate = sample_rate or config.audio.sample_rate
        self.max_duration = max_duration or config.streaming.max_buffer_duration
        self.max_samples = int(self.max_duration * self.sample_rate)

        # Import pure state class
        from pure_logic import AudioBufferState
        
        # Buffer state - use immutable state from pure_logic
        self._state = AudioBufferState.initial()
        self._stream_time = 0.0

    def add(self, audio: np.ndarray) -> None:
        """Add audio samples to the buffer. Delegates to pure function."""
        from pure_logic import buffer_add
        
        audio = np.asarray(audio, dtype=np.float32).flatten()
        self._state = buffer_add(self._state, audio, self.max_samples)
        self._stream_time = self._state.total_samples / self.sample_rate

    def get_current_window(self) -> AudioChunk | None:
        """
        Get all accumulated audio in the buffer (Growing Window).
        Delegates to pure function.
        """
        from pure_logic import buffer_get_window
        
        chunk = buffer_get_window(self._state, self.sample_rate)
        if chunk is None:
            return None
        
        # Convert from pure_logic.AudioChunk to local AudioChunk
        return AudioChunk(
            audio=chunk.audio,
            start_time=chunk.start_time,
            end_time=chunk.end_time,
            is_final=chunk.is_final
        )

    def clear(self) -> None:
        """Clear the buffer. Delegates to pure function."""
        from pure_logic import buffer_clear
        self._state = buffer_clear()

    @property
    def duration(self) -> float:
        """Total duration of audio in buffer."""
        return self._state.total_samples / self.sample_rate
    
    # Backward compatibility
    @property
    def _total_samples(self) -> int:
        """Get total samples (for backward compatibility)."""
        return self._state.total_samples
    
    @property
    def _buffer(self) -> list[np.ndarray]:
        """Get buffer segments (for backward compatibility)."""
        return list(self._state.segments)



class VADState:
    IDLE = 0
    PRE_SPEECH = 1
    SPEECH = 2
    HANGOVER = 3


class VAD:
    """
    Advanced Voice Activity Detection with State Machine.
    Filters short events and manages hangover (silence tail).
    
    Uses pure functions internally for testability - state transitions
    are delegated to pure_logic.vad_process().
    
    States:
    - IDLE: Waiting for speech. Drops audio.
    - PRE_SPEECH: Potential speech detected. Buffering to verify length.
    - SPEECH: Confirmed speech. Passing audio through.
    - HANGOVER: Speech ended, keeping silence tail.
    """

    def __init__(
        self,
        threshold: float = None,
        silence_duration: float = None,
        min_speech_duration: float = None,
        sample_rate: int = None,
    ):
        self.threshold = threshold or config.vad.silence_threshold
        self.silence_duration = silence_duration or config.vad.silence_duration
        self.min_speech_duration = min_speech_duration or config.vad.min_speech_duration
        self.sample_rate = sample_rate or config.audio.sample_rate
        self.vad_type = config.vad.type

        if self.vad_type == "ten_vad":
            self.ten_vad = TenVADWrapper(
                hop_size=config.vad.ten_vad.hop_size,
                threshold=config.vad.ten_vad.threshold
            )
        else:
            self.ten_vad = None

        # Import pure state class
        from pure_logic import VADState as PureVADState
        
        # State Machine - use immutable state from pure_logic
        self._pure_state = PureVADState.initial()
        self._is_speaking = False

    def get_rms(self, audio: np.ndarray) -> float:
        """Calculate RMS energy of audio. Delegates to pure function."""
        from pure_logic import get_rms
        return get_rms(audio)

    def _get_raw_decision(self, audio: np.ndarray) -> bool:
        """Get raw VAD decision for chunk."""
        if self.vad_type == "ten_vad":
            return self.ten_vad.is_speech(audio)
        else:
            rms = self.get_rms(audio)
            return rms > self.threshold

    def process(self, audio: np.ndarray) -> tuple[list[np.ndarray], bool]:
        """
        Process audio chunk through VAD State Machine.
        Delegates to pure_logic.vad_process().

        Returns:
            (chunks, speech_ended):
            - chunks: List of audio chunks to be processed/buffered (if any)
            - speech_ended: True if a confirmed speech segment just finished
        """
        from pure_logic import vad_process
        
        is_speech_raw = self._get_raw_decision(audio)
        
        # Delegate to pure function
        new_state, output_chunks, speech_ended = vad_process(
            state=self._pure_state,
            audio=audio,
            is_speech_raw=is_speech_raw,
            min_speech_duration=self.min_speech_duration,
            silence_duration=self.silence_duration,
            sample_rate=self.sample_rate
        )
        
        # Update internal state
        self._pure_state = new_state
        
        # Update speaking flag based on state
        from pure_logic import IDLE
        self._is_speaking = (new_state.mode != IDLE)
        
        return output_chunks, speech_ended

    def reset(self) -> None:
        """Reset VAD state."""
        from pure_logic import VADState as PureVADState
        self._pure_state = PureVADState.initial()
        self._is_speaking = False
        if self.ten_vad:
            self.ten_vad.reset()

    @property
    def is_speaking(self) -> bool:
        """Check if currently in speech OR hangover."""
        return self._is_speaking
    
    # Backward compatibility properties
    @property
    def state(self) -> int:
        """Get current state (for backward compatibility)."""
        # Map pure state mode to legacy VADState constants
        mode_to_int = {"IDLE": 0, "PRE_SPEECH": 1, "SPEECH": 2, "HANGOVER": 3}
        return mode_to_int.get(self._pure_state.mode, 0)

