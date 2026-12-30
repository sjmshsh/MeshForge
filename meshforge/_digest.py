"""Streaming checksums for input and effective mesh files on Python 3.10+."""

import hashlib
from typing import BinaryIO


def file_hexdigest(stream: BinaryIO, algorithm: str = "sha256") -> str:
    if hasattr(hashlib, "file_digest"):
        return hashlib.file_digest(stream, algorithm).hexdigest()
    digest = hashlib.new(algorithm)
    for block in iter(lambda: stream.read(256 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()
