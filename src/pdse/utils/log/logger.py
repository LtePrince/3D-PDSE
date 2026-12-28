"""Use get_logger(__name__) in each module and set_log_level("DEBUG") to enable debug output."""

import logging
from threading import Lock


_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_LOCK = Lock()


def get_logger(name: str = "pdse") -> logging.Logger:
    """Return a named PDSE logger, defaulting to INFO on stderr."""
    base = logging.getLogger("pdse")
    with _LOCK:
        # Reuse application-supplied handlers and share one default across modules.
        if not base.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s"))
            if base.level == logging.NOTSET:
                base.setLevel(logging.INFO)
            base.propagate = False
            base.addHandler(handler)

    if not name or name == base.name:
        return base
    if name.startswith("pdse."):
        return logging.getLogger(name)
    return base.getChild(name)


def set_log_level(level: str) -> None:
    """Set the minimum level inherited by PDSE loggers in this process."""
    level = level.upper()
    if level not in _LEVELS:
        raise ValueError("Log level must be one of " + ", ".join(_LEVELS))
    get_logger().setLevel(level)
