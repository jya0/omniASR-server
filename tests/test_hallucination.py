"""Unit tests for hallucination detection pure functions.

These tests run instantly with no mocks required because
all functions in pure_logic.py are pure.
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pure_logic import (
    get_rms,
    energy_gate,
    is_blocklisted,
    check_character_ratio,
    check_word_repetition,
    check_speaking_rate,
    validate_text,
)
from result import Ok, Err, ErrorCode


class TestGetRms:
    """Tests for get_rms pure function."""
    
    def test_empty_audio_returns_zero(self):
        audio = np.array([])
        assert get_rms(audio) == 0.0
    
    def test_silence_returns_zero(self):
        audio = np.zeros(1600)
        assert get_rms(audio) == 0.0
    
    def test_normalized_sine_wave(self):
        # 1kHz sine wave at full amplitude
        t = np.linspace(0, 0.1, 1600)
        audio = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
        rms = get_rms(audio)
        # RMS of sine wave should be ~0.707
        assert 0.7 < rms < 0.72


class TestEnergyGate:
    """Tests for energy_gate pure function."""
    
    def test_silence_below_threshold(self):
        audio = np.zeros(1600)
        assert energy_gate(audio, threshold=0.01) == False
    
    def test_loud_audio_above_threshold(self):
        audio = np.ones(1600) * 0.5
        assert energy_gate(audio, threshold=0.01) == True
    
    def test_quiet_audio_below_threshold(self):
        audio = np.ones(1600) * 0.005
        assert energy_gate(audio, threshold=0.01) == False
    
    def test_edge_case_near_threshold(self):
        # Audio with RMS near threshold
        audio = np.ones(1600) * 0.02
        assert energy_gate(audio, threshold=0.01) == True


class TestBlocklist:
    """Tests for blocklist checking."""
    
    def test_clean_text_not_blocked(self):
        assert is_blocklisted("Hello world") == False
    
    def test_blocked_phrase_detected(self):
        assert is_blocklisted("Subtitles by Amara.org") == True
    
    def test_case_insensitive_blocking(self):
        assert is_blocklisted("NOISE") == True
        assert is_blocklisted("Noise in the background") == True
    
    def test_partial_match_blocked(self):
        assert is_blocklisted("Visit Amara.org for more") == True


class TestCharacterRatio:
    """Tests for character ratio validation."""
    
    def test_english_text_valid(self):
        assert check_character_ratio("Hello world!") == True
    
    def test_arabic_text_valid(self):
        assert check_character_ratio("مرحبا بالعالم") == True
    
    def test_mixed_text_valid(self):
        assert check_character_ratio("Hello مرحبا 123") == True
    
    def test_empty_text_valid(self):
        assert check_character_ratio("") == True


class TestWordRepetition:
    """Tests for word repetition detection."""
    
    def test_normal_text_passes(self):
        assert check_word_repetition(
            "The quick brown fox jumps",
            max_consecutive_repeat=3,
            max_same_word_ratio=0.4
        ) == True
    
    def test_consecutive_repetition_detected(self):
        assert check_word_repetition(
            "hello hello hello hello",
            max_consecutive_repeat=3,
            max_same_word_ratio=0.4
        ) == False
    
    def test_high_same_word_ratio_detected(self):
        assert check_word_repetition(
            "the the the the other",
            max_consecutive_repeat=5,
            max_same_word_ratio=0.4
        ) == False
    
    def test_too_short_text_fails(self):
        assert check_word_repetition("hi", max_consecutive_repeat=3, max_same_word_ratio=0.4) == False
    
    def test_single_word_passes(self):
        assert check_word_repetition("hello", max_consecutive_repeat=3, max_same_word_ratio=0.4) == True


class TestSpeakingRate:
    """Tests for speaking rate validation."""
    
    def test_normal_rate_passes(self):
        # 5 words per second is normal
        assert check_speaking_rate(
            word_count=5,
            audio_duration=1.0,
            max_words_per_second=9.0
        ) == True
    
    def test_impossible_rate_fails(self):
        # 15 words per second is impossible
        assert check_speaking_rate(
            word_count=15,
            audio_duration=1.0,
            max_words_per_second=9.0
        ) == False
    
    def test_short_duration_passes(self):
        # Very short durations should pass (can't measure accurately)
        assert check_speaking_rate(
            word_count=10,
            audio_duration=0.05,
            max_words_per_second=9.0
        ) == True


class TestValidateText:
    """Integration tests for validate_text."""
    
    def test_valid_text_returns_ok(self):
        result = validate_text(
            text="Hello world, how are you?",
            audio_duration=2.0,
            max_consecutive_repeat=3,
            max_same_word_ratio=0.4,
            max_words_per_second=9.0
        )
        assert isinstance(result, Ok)
        assert result.value == "Hello world, how are you?"
    
    def test_empty_text_returns_ok(self):
        result = validate_text(
            text="",
            audio_duration=1.0,
            max_consecutive_repeat=3,
            max_same_word_ratio=0.4,
            max_words_per_second=9.0
        )
        assert isinstance(result, Ok)
        assert result.value == ""
    
    def test_blocklisted_text_returns_err(self):
        result = validate_text(
            text="Subtitles by Amara.org",
            audio_duration=1.0,
            max_consecutive_repeat=3,
            max_same_word_ratio=0.4,
            max_words_per_second=9.0
        )
        assert isinstance(result, Err)
        assert result.code == ErrorCode.BLOCKLIST
    
    def test_repetitive_text_returns_err(self):
        result = validate_text(
            text="hello hello hello hello",
            audio_duration=1.0,
            max_consecutive_repeat=3,
            max_same_word_ratio=0.4,
            max_words_per_second=9.0
        )
        assert isinstance(result, Err)
        assert result.code == ErrorCode.HALLUCINATION
    
    def test_impossible_speaking_rate_returns_err(self):
        # 20 words in 1 second is impossible
        result = validate_text(
            text="one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
            audio_duration=1.0,
            max_consecutive_repeat=10,
            max_same_word_ratio=0.9,
            max_words_per_second=9.0
        )
        assert isinstance(result, Err)
        assert result.code == ErrorCode.TOO_FAST


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
