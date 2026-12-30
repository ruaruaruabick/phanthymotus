"""Pure-Python OpenCC s2hk converter (zero native C++ library dependency)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re

KEEP_YUE_GLYPHS = frozenset("嘅咗喺佢哋唔冇啲嚟㗎喎啦嘛嘢咩畀俾咁噉睇攞拎搵悭啱仲𠮶𩠌")


class PureS2HK:
    """Exact OpenCC s2hk 2-stage maximum-forward-matching converter in pure Python."""

    def __init__(self, table_path: str | Path | None = None) -> None:
        path = Path(table_path) if table_path else Path(__file__).with_name("s2hk_cantonese.json.gz")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        self._norm: dict[str, str] = data["norm"]
        self._s1_phrases: dict[str, str] = data["stage1_phrases"]
        self._s1_chars: dict[str, str] = data["stage1_chars"]
        self._s1_max: int = int(data["stage1_max_len"])
        self._s2_phrases: dict[str, str] = data["stage2_phrases"]
        self._s2_chars: dict[str, str] = data["stage2_chars"]
        self._s2_max: int = int(data["stage2_max_len"])

    @staticmethod
    def _apply_stage(text: str, phrases: dict[str, str], chars: dict[str, str], max_len: int) -> str:
        n = len(text)
        out: list[str] = []
        i = 0
        while i < n:
            matched = False
            upper = min(max_len, n - i)
            for length in range(upper, 1, -1):
                sub = text[i : i + length]
                repl = phrases.get(sub)
                if repl is not None:
                    out.append(repl)
                    i += length
                    matched = True
                    break
            if not matched:
                ch = text[i]
                out.append(chars.get(ch, ch))
                i += 1
        return "".join(out)

    def convert(self, text: str) -> str:
        if not text:
            return text
        if self._norm:
            text = "".join(self._norm.get(ch, ch) for ch in text)
        t1 = self._apply_stage(text, self._s1_phrases, self._s1_chars, self._s1_max)
        return self._apply_stage(t1, self._s2_phrases, self._s2_chars, self._s2_max)

    def convert_cantonese_safe(self, text: str) -> str:
        """Convert Simplified Chinese to HK Traditional while protecting colloquial Cantonese glyphs."""
        if not text:
            return text
        protected = [
            f"\uE000{ord(ch):06X}\uE001" if ch in KEEP_YUE_GLYPHS else ch
            for ch in text
        ]
        hk = self.convert("".join(protected))
        return re.sub(r"\uE000([0-9A-F]{6})\uE001", lambda m: chr(int(m.group(1), 16)), hk)
