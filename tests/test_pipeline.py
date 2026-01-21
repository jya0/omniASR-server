"""Unit tests for pipeline composition.

Tests compose function and audio transforms.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pure_logic import (
    compose,
    normalize_audio,
)


class TestNormalizeAudio:
    """Tests for normalize_audio pure function."""
    
    def test_already_normalized(self):
        audio = np.array([0.5, -0.5, 0.0], dtype=np.float32)
        result = normalize_audio(audio)
        
        np.testing.assert_array_almost_equal(result, audio)
    
    def test_int16_range_normalized(self):
        # Audio in int16 range
        audio = np.array([16384, -16384, 0], dtype=np.float32)
        result = normalize_audio(audio)
        
        # Should be divided by 32768
        assert result[0] == pytest.approx(0.5, abs=0.01)
        assert result[1] == pytest.approx(-0.5, abs=0.01)
    
    def test_flattens_2d_array(self):
        audio = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        result = normalize_audio(audio)
        
        assert result.ndim == 1
        assert len(result) == 4


class TestCompose:
    """Tests for compose higher-order function."""
    
    def test_single_transform(self):
        double = lambda x: x * 2
        pipeline = compose(double)
        
        audio = np.array([1.0, 2.0, 3.0])
        result = pipeline(audio)
        
        np.testing.assert_array_equal(result, [2.0, 4.0, 6.0])
    
    def test_multiple_transforms(self):
        double = lambda x: x * 2
        add_one = lambda x: x + 1
        
        pipeline = compose(double, add_one)
        
        audio = np.array([1.0, 2.0, 3.0])
        result = pipeline(audio)
        
        # First double: [2, 4, 6], then add_one: [3, 5, 7]
        np.testing.assert_array_equal(result, [3.0, 5.0, 7.0])
    
    def test_empty_compose(self):
        pipeline = compose()
        
        audio = np.array([1.0, 2.0, 3.0])
        result = pipeline(audio)
        
        # No transforms = identity
        np.testing.assert_array_equal(result, audio)
    
    def test_compose_with_normalize(self):
        # Real-world example: normalize then scale
        scale = lambda x: x * 0.5
        pipeline = compose(normalize_audio, scale)
        
        audio = np.array([16384, -16384], dtype=np.float32)
        result = pipeline(audio)
        
        # normalize: [0.5, -0.5], scale: [0.25, -0.25]
        assert result[0] == pytest.approx(0.25, abs=0.01)
        assert result[1] == pytest.approx(-0.25, abs=0.01)


class TestPipelineImmutability:
    """Tests that pipelines don't mutate input."""
    
    def test_input_unchanged(self):
        pipeline = compose(lambda x: x * 2)
        
        original = np.array([1.0, 2.0, 3.0])
        original_copy = original.copy()
        
        _ = pipeline(original)
        
        # Original should be unchanged (pipeline shouldn't mutate)
        np.testing.assert_array_equal(original, original_copy)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
