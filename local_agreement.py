"""
LocalAgreement algorithm for streaming ASR.

Based on whisper_streaming's LocalAgreement-n policy:
- Confirm transcription when n consecutive updates agree on a prefix
- Prevents flickering/unstable output from batch model in streaming mode

This implementation uses pure functions internally for testability,
wrapped in a stateful class for backward compatibility.
"""

from dataclasses import dataclass
from config import config

# Import pure functions from pure_logic module
from pure_logic import (
    LocalAgreementState,
    AgreementResult,
    local_agreement_process,
    get_common_prefix,
    texts_agree,
    find_agreed_prefix,
)


# Re-export TranscriptionResult for backward compatibility
# Use AgreementResult internally but expose as TranscriptionResult
@dataclass
class TranscriptionResult:
    """Result from LocalAgreement processing."""
    confirmed_text: str      # Text that is confirmed (stable)
    pending_text: str        # Text that is pending confirmation
    is_final: bool = False   # Is this the final result (end of utterance)?

    @property
    def full_text(self) -> str:
        """Get full text (confirmed + pending)."""
        if self.confirmed_text and self.pending_text:
            return f"{self.confirmed_text} {self.pending_text}".strip()
        return self.confirmed_text or self.pending_text
    
    @classmethod
    def from_agreement_result(cls, result: AgreementResult) -> "TranscriptionResult":
        """Create from pure AgreementResult."""
        return cls(
            confirmed_text=result.confirmed_text,
            pending_text=result.pending_text,
            is_final=result.is_final
        )


@dataclass
class LocalAgreement:
    """
    LocalAgreement algorithm implementation.

    Confirms text when n consecutive transcriptions agree on a prefix.
    This provides stable streaming output from a batch ASR model.
    
    Uses pure functions internally for testability - all state transitions
    are delegated to pure_logic.local_agreement_process().
    """

    min_agreement: int = None
    prefix_match_ratio: float = None

    # Internal state - now uses immutable state object
    _state: LocalAgreementState = None
    _last_pending: str = ""

    def __post_init__(self):
        if self.min_agreement is None:
            self.min_agreement = config.local_agreement.min_agreement
        if self.prefix_match_ratio is None:
            self.prefix_match_ratio = config.local_agreement.prefix_match_ratio
        self._state = LocalAgreementState.initial()
        self._last_pending = ""

    def process(self, transcription: str, is_final: bool = False) -> TranscriptionResult:
        """
        Process a new transcription and return confirmed/pending text.

        Args:
            transcription: New transcription from ASR model
            is_final: Is this the final transcription (end of utterance)?

        Returns:
            TranscriptionResult with confirmed and pending text
        """
        # Delegate to pure function
        new_state, result = local_agreement_process(
            state=self._state,
            transcription=transcription,
            is_final=is_final,
            min_agreement=self.min_agreement,
            prefix_match_ratio=self.prefix_match_ratio
        )
        
        # Update internal state
        self._state = new_state
        self._last_pending = result.pending_text
        
        # Convert to TranscriptionResult for backward compatibility
        return TranscriptionResult.from_agreement_result(result)

    def reset(self) -> None:
        """Reset state for new utterance."""
        self._state = LocalAgreementState.initial()
        self._last_pending = ""

    @property
    def confirmed(self) -> str:
        """Get currently confirmed text."""
        return self._state.confirmed

    @property
    def has_confirmed(self) -> bool:
        """Check if there's any confirmed text."""
        return bool(self._state.confirmed)
    
    # Expose internal history for backward compatibility (read-only view)
    @property
    def _history(self) -> list[str]:
        """Get history as list (for backward compatibility)."""
        return list(self._state.history)
    
    @property
    def _confirmed(self) -> str:
        """Get confirmed text (for backward compatibility)."""
        return self._state.confirmed
