"""Unit tests for AudioBuffer pure functions.

Tests buffer operations: add, get_window, clear.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pure_logic import (
    AudioBufferState,
    AudioChunk,
    buffer_add,
    buffer_get_window,
    buffer_clear,
)


class TestAudioBufferState:
    """Tests for AudioBufferState initialization."""
    
    def test_initial_state_empty(self):
        state = AudioBufferState.initial()
        assert state.segments == ()
        assert state.total_samples == 0
        assert state.duration == 0.0


class TestBufferAdd:
    """Tests for buffer_add pure function."""
    
    def test_add_to_empty_buffer(self):
        state = AudioBufferState.initial()
        audio = np.ones(1600, dtype=np.float32)  # 100ms at 16kHz
        
        new_state = buffer_add(state, audio, max_samples=16000)
        
        assert new_state.total_samples == 1600
        assert len(new_state.segments) == 1
    
    def test_add_multiple_chunks(self):
        state = AudioBufferState.initial()
        
        # Add first chunk
        state = buffer_add(state, np.ones(1600), max_samples=16000)
        # Add second chunk
        state = buffer_add(state, np.ones(1600), max_samples=16000)
        
        assert state.total_samples == 3200
        assert len(state.segments) == 2
    
    def test_add_trims_when_exceeds_max(self):
        state = AudioBufferState.initial()
        
        # Add large audio that exceeds max
        audio = np.ones(20000, dtype=np.float32)  # 1.25s
        max_samples = 16000  # 1s max
        
        new_state = buffer_add(state, audio, max_samples)
        
        # Should trim to half of max
        assert new_state.total_samples == max_samples // 2
    
    def test_original_state_unchanged(self):
        original = AudioBufferState.initial()
        audio = np.ones(1600)
        
        new_state = buffer_add(original, audio, max_samples=16000)
        
        # Original unchanged (immutability)
        assert original.total_samples == 0
        assert new_state.total_samples == 1600


class TestBufferGetWindow:
    """Tests for buffer_get_window pure function."""
    
    def test_empty_buffer_returns_none(self):
        state = AudioBufferState.initial()
        result = buffer_get_window(state, sample_rate=16000)
        assert result is None
    
    def test_returns_full_buffer_as_chunk(self):
        # Create buffer with some audio
        audio = np.ones(1600, dtype=np.float32)
        state = AudioBufferState(
            segments=(audio,),
            total_samples=1600
        )
        
        chunk = buffer_get_window(state, sample_rate=16000)
        
        assert chunk is not None
        assert isinstance(chunk, AudioChunk)
        assert len(chunk.audio) == 1600
        assert chunk.start_time == 0.0
        assert chunk.end_time == 0.1  # 1600 / 16000 = 0.1s
    
    def test_concatenates_multiple_segments(self):
        audio1 = np.ones(800, dtype=np.float32)
        audio2 = np.ones(800, dtype=np.float32) * 2
        
        state = AudioBufferState(
            segments=(audio1, audio2),
            total_samples=1600
        )
        
        chunk = buffer_get_window(state, sample_rate=16000)
        
        assert len(chunk.audio) == 1600
        # First half should be 1s, second half should be 2s
        assert chunk.audio[0] == 1.0
        assert chunk.audio[800] == 2.0


class TestBufferClear:
    """Tests for buffer_clear pure function."""
    
    def test_returns_empty_state(self):
        state = buffer_clear()
        
        assert state.segments == ()
        assert state.total_samples == 0


class TestAudioChunk:
    """Tests for AudioChunk dataclass."""
    
    def test_chunk_properties(self):
        audio = np.zeros(1600)
        chunk = AudioChunk(
            audio=audio,
            start_time=0.0,
            end_time=0.1,
            is_final=False
        )
        
        assert len(chunk.audio) == 1600
        assert chunk.is_final == False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
