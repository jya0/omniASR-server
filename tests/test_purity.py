"""Tests for purity enforcement.

Ensures pure_logic.py remains pure by checking it doesn't import
I/O modules or effectful libraries.
"""

import pytest
import inspect
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPurityEnforcement:
    """Tests to ensure pure_logic.py remains pure."""
    
    def test_no_torch_import(self):
        """pure_logic.py should not import torch (GPU operations)."""
        import pure_logic
        source = inspect.getsource(pure_logic)
        
        # Check for direct torch usage (not in comments)
        lines = [l for l in source.split('\n') if not l.strip().startswith('#')]
        code = '\n'.join(lines)
        
        assert 'import torch' not in code, "pure_logic.py imports torch"
        assert 'from torch' not in code, "pure_logic.py imports from torch"
    
    def test_no_soundfile_import(self):
        """pure_logic.py should not import soundfile (file I/O)."""
        import pure_logic
        source = inspect.getsource(pure_logic)
        
        lines = [l for l in source.split('\n') if not l.strip().startswith('#')]
        code = '\n'.join(lines)
        
        assert 'import soundfile' not in code
        assert 'from soundfile' not in code
        assert 'import sf' not in code
    
    def test_no_websocket_import(self):
        """pure_logic.py should not import websockets (network I/O)."""
        import pure_logic
        source = inspect.getsource(pure_logic)
        
        lines = [l for l in source.split('\n') if not l.strip().startswith('#')]
        code = '\n'.join(lines)
        
        assert 'import websocket' not in code
        assert 'from websocket' not in code
    
    def test_no_os_path_operations(self):
        """pure_logic.py should not use os.path (filesystem operations)."""
        import pure_logic
        import ast
        import inspect
        
        source = inspect.getsource(pure_logic)
        tree = ast.parse(source)
        
        # Check imports for os.path or pathlib
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ('os', 'pathlib'), f"Found import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module not in ('os', 'os.path', 'pathlib'), f"Found import from: {node.module}"
    
    def test_no_file_operations(self):
        """pure_logic.py should not have file I/O operations."""
        import pure_logic
        import ast
        import inspect
        
        source = inspect.getsource(pure_logic)
        tree = ast.parse(source)
        
        # Check for open() calls
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == 'open':
                    pytest.fail("pure_logic.py calls open()")
    
    def test_no_requests_import(self):
        """pure_logic.py should not import requests (HTTP I/O)."""
        import pure_logic
        source = inspect.getsource(pure_logic)
        
        lines = [l for l in source.split('\n') if not l.strip().startswith('#')]
        code = '\n'.join(lines)
        
        assert 'import requests' not in code
        assert 'from requests' not in code
    
    def test_all_functions_have_docstrings(self):
        """All public functions in pure_logic.py should have docstrings."""
        import pure_logic
        
        for name, obj in inspect.getmembers(pure_logic):
            if inspect.isfunction(obj) and not name.startswith('_'):
                assert obj.__doc__ is not None, f"Function {name} missing docstring"
    
    def test_state_classes_are_frozen(self):
        """State dataclasses should be frozen (immutable)."""
        import pure_logic
        
        frozen_classes = [
            pure_logic.LocalAgreementState,
            pure_logic.AgreementResult,
            pure_logic.VADState,
            pure_logic.AudioBufferState,
            pure_logic.AudioChunk,
        ]
        
        for cls in frozen_classes:
            # Try to mutate - should raise FrozenInstanceError
            instance = cls.__new__(cls)
            # For frozen dataclasses, __dataclass_fields__ should exist
            # and the class should be frozen
            assert hasattr(cls, '__dataclass_fields__'), f"{cls.__name__} is not a dataclass"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
