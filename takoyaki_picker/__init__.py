"""Toramon Takoyaki Picker: find code-switched text in LLM output and flip it back to Japanese."""
from .core import detect, tier1, pick, kind, clause_bounds  # noqa: F401
from .gate import mode as output_mode  # noqa: F401
__version__ = "0.2.0"
