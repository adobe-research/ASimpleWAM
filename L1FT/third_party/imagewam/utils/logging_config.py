"""Reuse the shared rank-aware logger while preserving ImageWAM defaults."""

import logging

from fastwam.utils.logging_config import get_logger as _get_logger


def get_logger(name: str = __name__, level: int = logging.INFO) -> logging.Logger:
    return _get_logger(name, level)
