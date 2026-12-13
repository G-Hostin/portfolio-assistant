"""Portfolio Assistant: a RAG over Gregory Hostin's portfolio, with production concerns (P15)."""

__version__ = "1.0.0"


def main() -> None:
    from .cli import app

    app()
