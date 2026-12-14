"""Open-source build: no licence keys, no trial limit, no watermark.

The functions keep the old names so the app, the CLI and the job runner work unchanged.
"""
from __future__ import annotations


def status():
    """(licensed, message, exports_left)"""
    return True, "Open source (MIT): no limits.", None


def check_key(key: str = "", secret: bytes = b""):
    return True, "No key needed in the open-source build.", {}


def activate(key: str = ""):
    return True, "No key needed in the open-source build."


def count_export() -> None:
    return None
