"""Build-time self-check for the vendored ZipVoice frontend.

Runs on the interpreter the image actually ships, after the source COPY:

    python3 -m plugins.zipvoice_frontend

It tokenizes one phrase per routing branch (zh / en / yue / mix) with the
package's own ``tokens.txt`` and asserts every id lands inside the 367-token
ZipVoice vocabulary (0..366). That catches a half-installed dependency set
(``piper_phonemize`` / ``pypinyin`` / ``cn2an``) or a missing frozen asset at
build time rather than on the first synthesis.
"""

import sys
from pathlib import Path

from .tokenizer_slim import MultiLingualTokenizer

_TOKEN_FILE = Path(__file__).resolve().with_name("tokens.txt")
_CASES = ("[zh] 你好", "[en] hello", "[yue] 你好", "[mix] 你好 hello")


def self_check() -> None:
    tokenizer = MultiLingualTokenizer(token_file=str(_TOKEN_FILE))
    for text in _CASES:
        tokens = tokenizer.texts_to_tokens([text])[0]
        assert tokens, f"no tokens produced for {text!r}"
        ids = tokenizer.texts_to_token_ids([text])[0]
        assert ids, f"no token ids produced for {text!r}"
        out_of_range = [i for i in ids if not 0 <= i <= 366]
        assert not out_of_range, (
            f"token ids outside the 367-token vocabulary for {text!r}: "
            f"{out_of_range}"
        )
    print(f"[build] zipvoice frontend ok on Python {sys.version.split()[0]}")


if __name__ == "__main__":
    self_check()
