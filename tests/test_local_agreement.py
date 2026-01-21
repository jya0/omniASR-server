"""Unit tests for LocalAgreement pure functions.

Tests the reducer pattern: (state, input) -> (new_state, result)
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pure_logic import (
    LocalAgreementState,
    AgreementResult,
    get_common_prefix,
    texts_agree,
    find_agreed_prefix,
    local_agreement_process,
)


class TestGetCommonPrefix:
    """Tests for get_common_prefix pure function."""
    
    def test_identical_texts(self):
        assert get_common_prefix("hello world", "hello world") == "hello world"
    
    def test_partial_prefix(self):
        assert get_common_prefix("hello world", "hello there") == "hello"
    
    def test_no_common_prefix(self):
        assert get_common_prefix("hello", "goodbye") == ""
    
    def test_empty_string(self):
        assert get_common_prefix("", "hello") == ""
        assert get_common_prefix("hello", "") == ""
    
    def test_case_insensitive(self):
        # When words match case-insensitively, returns first text's case
        assert get_common_prefix("Hello World", "hello world") == "Hello World"
        assert get_common_prefix("hello", "HELLO there") == "hello"


class TestTextsAgree:
    """Tests for texts_agree pure function."""
    
    def test_identical_texts_agree(self):
        assert texts_agree("hello", "hello", min_ratio=0.8) == True
    
    def test_prefix_relationship_agrees(self):
        assert texts_agree("hello", "hello world", min_ratio=0.8) == True
        assert texts_agree("hello world", "hello", min_ratio=0.8) == True
    
    def test_similar_texts_agree(self):
        assert texts_agree("hello world", "hello word", min_ratio=0.8) == True
    
    def test_dissimilar_texts_dont_agree(self):
        assert texts_agree("hello", "goodbye", min_ratio=0.8) == False
    
    def test_empty_texts_dont_agree(self):
        assert texts_agree("", "hello", min_ratio=0.8) == False
        assert texts_agree("hello", "", min_ratio=0.8) == False


class TestFindAgreedPrefix:
    """Tests for find_agreed_prefix pure function."""
    
    def test_not_enough_history(self):
        history = ("hello",)
        assert find_agreed_prefix(history, min_agreement=2) == None
    
    def test_unanimous_agreement(self):
        history = ("hello world", "hello world")
        assert find_agreed_prefix(history, min_agreement=2) == "hello world"
    
    def test_prefix_agreement(self):
        history = ("hello world", "hello there", "hello everyone")
        assert find_agreed_prefix(history, min_agreement=3) == "hello"
    
    def test_no_agreement(self):
        history = ("hello", "goodbye")
        assert find_agreed_prefix(history, min_agreement=2) == None


class TestLocalAgreementProcess:
    """Tests for local_agreement_process reducer function."""
    
    def test_initial_state_no_confirmation(self):
        state = LocalAgreementState.initial()
        new_state, result = local_agreement_process(
            state, "hello", is_final=False,
            min_agreement=2, prefix_match_ratio=0.8
        )
        
        assert result.confirmed_text == ""
        assert result.pending_text == "hello"
        assert result.is_final == False
        assert len(new_state.history) == 1
    
    def test_agreement_confirms_prefix(self):
        # First transcription
        state = LocalAgreementState.initial()
        state, _ = local_agreement_process(
            state, "hello world", is_final=False,
            min_agreement=2, prefix_match_ratio=0.8
        )
        
        # Second transcription agrees
        state, result = local_agreement_process(
            state, "hello world", is_final=False,
            min_agreement=2, prefix_match_ratio=0.8
        )
        
        assert result.confirmed_text == "hello world"
        assert result.pending_text == ""
    
    def test_final_confirms_everything(self):
        state = LocalAgreementState(
            history=("hello",),
            confirmed="hello"
        )
        
        new_state, result = local_agreement_process(
            state, "hello world", is_final=True,
            min_agreement=2, prefix_match_ratio=0.8
        )
        
        assert result.confirmed_text == "hello world"
        assert result.pending_text == ""
        assert result.is_final == True
        # State should reset after final
        assert new_state == LocalAgreementState.initial()
    
    def test_state_is_immutable(self):
        original_state = LocalAgreementState.initial()
        
        new_state, _ = local_agreement_process(
            original_state, "hello", is_final=False,
            min_agreement=2, prefix_match_ratio=0.8
        )
        
        # Original state should be unchanged (immutability)
        assert original_state.history == ()
        assert original_state.confirmed == ""
        
        # New state should have the transcription
        assert len(new_state.history) == 1


class TestAgreementResult:
    """Tests for AgreementResult dataclass."""
    
    def test_full_text_with_both(self):
        result = AgreementResult(
            confirmed_text="hello",
            pending_text="world",
            is_final=False
        )
        assert result.full_text == "hello world"
    
    def test_full_text_only_confirmed(self):
        result = AgreementResult(
            confirmed_text="hello",
            pending_text="",
            is_final=True
        )
        assert result.full_text == "hello"
    
    def test_full_text_only_pending(self):
        result = AgreementResult(
            confirmed_text="",
            pending_text="hello",
            is_final=False
        )
        assert result.full_text == "hello"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
