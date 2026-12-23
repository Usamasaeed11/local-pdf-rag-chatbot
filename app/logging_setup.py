"""Logging to the terminal and to a size-limited file in logs/."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from app.config import Settings

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(settings: Settings) -> None:
    root = logging.getLogger("app")
    if getattr(root, "_configured", False):
        return
    root.setLevel(getattr(logging, settings.log_level, logging.INFO))
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    try:
        settings.logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.logs_dir / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError:  # a read-only folder must not stop the app
        root.warning("Could not create the log file; logging to the terminal only.")

    root.propagate = False
    root._configured = True  # type: ignore[attr-defined]
