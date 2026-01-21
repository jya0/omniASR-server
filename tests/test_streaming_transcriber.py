"""Unit tests for StreamingTranscriber using dependency injection/mocks."""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streaming import StreamingTranscriber, StreamingResult
from audio_buffer import AudioChunk
from local_agreement import TranscriptionResult


class TestStreamingTranscriber:
    
    @pytest.fixture
    def mock_model(self):
        model = MagicMock()
        # Mock transcribe result
        model.transcribe_audio.return_value = MagicMock(text="Hello world", latency=0.1)
        return model

    @pytest.fixture
    def mock_buffer(self):
        buffer = MagicMock()
        buffer.duration = 2.0
        # Mock window chunk
        buffer.get_current_window.return_value = AudioChunk(
            audio=np.zeros(16000), 
            start_time=0.0, 
            end_time=1.0, 
            is_final=False
        )
        return buffer

    @pytest.fixture
    def mock_vad(self):
        vad = MagicMock()
        # Return chunks, speech_ended=False
        vad.process.return_value = ([np.zeros(1600)], False)
        return vad

    @pytest.fixture
    def mock_agreement(self):
        agreement = MagicMock()
        agreement.process.return_value = TranscriptionResult(
            confirmed_text="Hello",
            pending_text="world",
            is_final=False
        )
        return agreement

    @pytest.fixture
    def mock_hallucination_detector(self):
        detector = MagicMock()
        detector.energy_gate.return_value = True
        detector.is_valid_text.return_value = True
        detector.consistency_check.return_value = True
        return detector

    @pytest.fixture
    def transcriber(self, mock_model, mock_buffer, mock_vad, mock_agreement, mock_hallucination_detector):
        # Create transcriber with injected mocks
        transcriber = StreamingTranscriber(
            model=mock_model,
            buffer=mock_buffer,
            vad=mock_vad,
            agreement=mock_agreement,
            hallucination_detector=mock_hallucination_detector,
            noise_removal_enabled=False  # Disable DF to avoid complex mocking for now
        )
        return transcriber

    def test_process_flow(self, transcriber, mock_buffer, mock_model, mock_agreement):
        """Test standard processing flow."""
        audio = np.zeros(16000)
        
        # Run process
        results = transcriber.process(audio)
        
        # Verify interactions
        
        # 1. Normalization (implicit check, hardly observable with mocks unless checking args)
        
        # 2. VAD processed audio
        assert transcriber.vad.process.call_count == 1
        
        # 3. Buffer added VAD chunks
        assert mock_buffer.add.call_count >= 1
        
        # 4. Buffer window retrieved
        assert mock_buffer.get_current_window.call_count >= 1
        
        # 5. Model transcribed window
        assert mock_model.transcribe_audio.call_count >= 1
        
        # 6. Agreement processed text
        mock_agreement.process.assert_called_with("Hello world", is_final=False)
        
        # 7. Result returned
        assert len(results) == 1
        assert results[0].text == "Hello world"
        assert results[0].confirmed_text == "Hello"

    def test_energy_gating_skips_transcription(self, transcriber, mock_hallucination_detector, mock_model):
        """Test that energy gating stops transcription."""
        # Setup mock to fail energy gate
        mock_hallucination_detector.energy_gate.return_value = False
        # Setup buffer duration to be small (only gates on small duration)
        transcriber.buffer.duration = 0.5
        
        audio = np.zeros(16000)
        results = transcriber.process(audio)
        
        # Should not transcribe
        mock_model.transcribe_audio.assert_not_called()
        # Should return empty
        assert len(results) == 0

    def test_speech_ended_finalizes(self, transcriber, mock_vad, mock_buffer, mock_agreement):
        """Test finalization when VAD reports speech ended."""
        # Setup VAD to report speech ended
        mock_vad.process.return_value = ([np.zeros(1600)], True) # speech_ended=True
        
        audio = np.zeros(16000)
        transcriber.process(audio)
        
        # Should force final processing
        # Verify agreement called with is_final=True
        # Note: it's called twice: once for the regular window, once for finalization
        # or just once if Logic flow determines order.
        
        # In code: 
        # 1. Process content in buffer -> agreement with is_final=False
        # 2. if speech_ended -> get final snapshot -> agreement with is_final=True
        
        calls = mock_agreement.process.call_args_list
        assert len(calls) >= 1
        
        # Check if at least one call had is_final=True
        final_call_exists = any(call.kwargs.get('is_final') is True for call in calls)
        assert final_call_exists
        
        # Buffer and agreement reset
        mock_buffer.clear.assert_called()
        mock_agreement.reset.assert_called()

    def test_hallucination_invalid_text_clears_result(self, transcriber, mock_hallucination_detector, mock_agreement):
        """Test that invalid text is cleared before agreement."""
        # Setup detector to reject text
        mock_hallucination_detector.is_valid_text.return_value = False
        
        audio = np.zeros(16000)
        transcriber.process(audio)
        
        # Agreement should receive empty string
        mock_agreement.process.assert_called_with("", is_final=False)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
