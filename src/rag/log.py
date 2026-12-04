# src/rag/log.py
import logging
import sys

def setup_logging(level: str = "INFO") -> None:
    """Call once at the entry point (cli.py, service startup, or scripts)."""
    logging.basicConfig(
        level=level,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )