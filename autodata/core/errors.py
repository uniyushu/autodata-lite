class AutodataError(Exception):
    """Base exception for Autodata Lite."""


class LLMError(AutodataError):
    """Raised when an LLM request fails."""


class ParseError(AutodataError):
    """Raised when an agent output cannot be parsed."""
