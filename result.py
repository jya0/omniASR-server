"""Result types for functional error handling.

Instead of raising exceptions, pure functions return Result types.
This makes error paths explicit and testable.

Usage:
    result = validate_text("hello")
    match result:
        case Ok(value):
            print(f"Valid: {value}")
        case Err(error=msg):
            print(f"Invalid: {msg}")
"""

from dataclasses import dataclass
from typing import TypeVar, Generic

T = TypeVar('T')


@dataclass(frozen=True)
class Ok(Generic[T]):
    """Success result containing a value."""
    value: T
    
    def is_ok(self) -> bool:
        return True
    
    def is_err(self) -> bool:
        return False
    
    def unwrap(self) -> T:
        """Get the value. Safe because this is Ok."""
        return self.value
    
    def unwrap_or(self, default: T) -> T:
        """Get value or default. Returns value for Ok."""
        return self.value


@dataclass(frozen=True)
class Err:
    """Error result containing an error message and optional code."""
    error: str
    code: str = "UNKNOWN"
    
    def is_ok(self) -> bool:
        return False
    
    def is_err(self) -> bool:
        return True
    
    def unwrap(self):
        """Raises ValueError - use unwrap_or for safe access."""
        raise ValueError(f"Cannot unwrap Err: {self.error} ({self.code})")
    
    def unwrap_or(self, default: T) -> T:
        """Get value or default. Returns default for Err."""
        return default


# Result is either Ok or Err
Result = Ok[T] | Err


# Common error codes
class ErrorCode:
    """Standard error codes for Result types."""
    EMPTY = "EMPTY"
    BLOCKLIST = "BLOCKLIST"
    LOW_ENERGY = "LOW_ENERGY"
    HALLUCINATION = "HALLUCINATION"
    INVALID_PATTERN = "INVALID_PATTERN"
    TOO_FAST = "TOO_FAST"
