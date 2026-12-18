from pathlib import Path

from tarina.lang import lang

# Tarina detects the system locale when loading a catalog. Keep the host's selection.
_locale = lang.current
try:
    lang.load(Path(__file__).parent)
finally:
    lang.select(_locale)

from .model import Lang as Lang
