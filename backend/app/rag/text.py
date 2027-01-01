"""Word splitting that works for any script, shared by the quote check and keyword search."""

import re
import sys
import unicodedata

# Python's \w leaves out combining marks (category M), which would split Hindi or Tamil words at
# every vowel sign. `re` has no \p{M}, so list them once at import.
_MARKS = "".join(
    c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c).startswith("M")
)
# A word starts with a letter or digit, so a lone mark (the invisible one in "⚠️") isn't a word.
# (?![\x00-\x7f]) skips the long mark list after plain ASCII words (~10x faster on English).
_WORD = re.compile(rf"[^\W_]+(?:(?![\x00-\x7f])[{_MARKS}]+[^\W_]*)*")


def split_words(text: str) -> list[str]:
    """Runs of letters, digits and their combining marks; everything else (and "_") separates."""
    return _WORD.findall(text)
