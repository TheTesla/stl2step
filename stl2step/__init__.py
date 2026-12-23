"""Reverse engineering of STL meshes into compact, meaningful STEP files."""

from stl2step._core import __version__
from stl2step.pipeline import (
    KINDS,
    Options,
    Pattern,
    Report,
    Result,
    Surface,
    convert,
    convert_file,
)

__all__ = [
    "KINDS",
    "Options",
    "Pattern",
    "Report",
    "Result",
    "Surface",
    "__version__",
    "convert",
    "convert_file",
]
