"""Unit tests for VAD state machine pure functions.

Tests all state transitions in the VAD reducer:
- IDLE -> PRE_SPEECH -> SPEECH -> HANGOVER -> IDLE
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pure_logic import (
    VADState,
    vad_process,
    IDLE,
    PRE_SPEECH,
    SPEECH,
    HANGOVER,
)


# Test constants
SAMPLE_RATE = 16000
MIN_SPEECH_DURATION = 0.2  # 200ms
SILENCE_DURATION = 0.5  # 500ms


def make_audio(duration_sec: float) -> np.ndarray:
    """Create test audio of specified duration."""
    samples = int(duration_sec * SAMPLE_RATE)
    return np.random.randn(samples).astype(np.float32) * 0.1


class TestVADStateInitial:
    """Tests for VADState initialization."""
    
    def test_initial_state(self):
        state = VADState.initial()
        assert state.mode == IDLE
        assert state.candidate_buffer == ()
        assert state.candidate_duration == 0.0
        assert state.hangover_samples == 0


class TestVADIdleState:
    """Tests for IDLE state transitions."""
    
    def test_idle_to_prespeech_on_speech(self):
        state = VADState.initial()
        audio = make_audio(0.1)  # 100ms
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=True,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == PRE_SPEECH
        assert len(new_state.candidate_buffer) == 1
        assert chunks == []  # No output yet
        assert speech_ended == False
    
    def test_idle_stays_idle_on_silence(self):
        state = VADState.initial()
        audio = make_audio(0.1)
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=False,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == IDLE
        assert chunks == []
        assert speech_ended == False


class TestVADPreSpeechState:
    """Tests for PRE_SPEECH state transitions."""
    
    def test_prespeech_to_speech_on_enough_duration(self):
        # Start in PRE_SPEECH with some audio already buffered
        initial_audio = make_audio(0.15)  # 150ms
        state = VADState(
            mode=PRE_SPEECH,
            candidate_buffer=(initial_audio,),
            candidate_duration=0.15,
            hangover_samples=0
        )
        
        # Add more audio to exceed min_speech_duration
        audio = make_audio(0.1)  # 100ms -> total 250ms > 200ms
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=True,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == SPEECH
        assert len(chunks) == 2  # Both buffered chunks flushed
        assert speech_ended == False
    
    def test_prespeech_stays_prespeech_not_enough_duration(self):
        state = VADState(
            mode=PRE_SPEECH,
            candidate_buffer=(make_audio(0.05),),
            candidate_duration=0.05,
            hangover_samples=0
        )
        
        audio = make_audio(0.05)  # Only 100ms total, need 200ms
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=True,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == PRE_SPEECH
        assert len(new_state.candidate_buffer) == 2
        assert chunks == []
    
    def test_prespeech_to_idle_on_silence(self):
        state = VADState(
            mode=PRE_SPEECH,
            candidate_buffer=(make_audio(0.1),),
            candidate_duration=0.1,
            hangover_samples=0
        )
        
        audio = make_audio(0.1)
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=False,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == IDLE
        assert new_state.candidate_buffer == ()  # Discarded
        assert chunks == []


class TestVADSpeechState:
    """Tests for SPEECH state transitions."""
    
    def test_speech_stays_speech_on_speech(self):
        state = VADState(
            mode=SPEECH,
            candidate_buffer=(),
            candidate_duration=0.0,
            hangover_samples=0
        )
        
        audio = make_audio(0.1)
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=True,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == SPEECH
        assert len(chunks) == 1  # Audio passed through
        assert speech_ended == False
    
    def test_speech_to_hangover_on_silence(self):
        state = VADState(
            mode=SPEECH,
            candidate_buffer=(),
            candidate_duration=0.0,
            hangover_samples=0
        )
        
        audio = make_audio(0.1)
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=False,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == HANGOVER
        assert len(chunks) == 1  # Silence tail kept
        assert speech_ended == False


class TestVADHangoverState:
    """Tests for HANGOVER state transitions."""
    
    def test_hangover_to_speech_on_speech(self):
        state = VADState(
            mode=HANGOVER,
            candidate_buffer=(),
            candidate_duration=0.0,
            hangover_samples=1600  # 100ms of silence
        )
        
        audio = make_audio(0.1)
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=True,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == SPEECH
        assert len(chunks) == 1
        assert speech_ended == False
    
    def test_hangover_to_idle_on_enough_silence(self):
        # Already have 400ms of hangover
        state = VADState(
            mode=HANGOVER,
            candidate_buffer=(),
            candidate_duration=0.0,
            hangover_samples=int(0.4 * SAMPLE_RATE)
        )
        
        # Add 200ms more silence -> total 600ms > 500ms threshold
        audio = make_audio(0.2)
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=False,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == IDLE
        assert len(chunks) == 1
        assert speech_ended == True  # Utterance ended!
    
    def test_hangover_stays_hangover_not_enough_silence(self):
        state = VADState(
            mode=HANGOVER,
            candidate_buffer=(),
            candidate_duration=0.0,
            hangover_samples=int(0.1 * SAMPLE_RATE)  # 100ms
        )
        
        audio = make_audio(0.1)  # Only 200ms total, need 500ms
        
        new_state, chunks, speech_ended = vad_process(
            state, audio, is_speech_raw=False,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        assert new_state.mode == HANGOVER
        assert new_state.hangover_samples > state.hangover_samples
        assert speech_ended == False


class TestVADStateImmutability:
    """Tests for state immutability."""
    
    def test_original_state_unchanged(self):
        original = VADState.initial()
        audio = make_audio(0.1)
        
        new_state, _, _ = vad_process(
            original, audio, is_speech_raw=True,
            min_speech_duration=MIN_SPEECH_DURATION,
            silence_duration=SILENCE_DURATION,
            sample_rate=SAMPLE_RATE
        )
        
        # Original should be unchanged
        assert original.mode == IDLE
        assert original.candidate_buffer == ()
        
        # New state should be different
        assert new_state.mode == PRE_SPEECH
        assert len(new_state.candidate_buffer) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
