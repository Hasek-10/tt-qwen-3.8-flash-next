# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Longer prompts for the round engine's acceptance statistics, built off-chip from files already on the box (b1/ROWS_PROGRAM.md 5.14).

The captured prompt is 51 tokens of mixed prose and code.  How many drafts a round keeps depends on the text, so the statistics also
run on prompts of a few hundred tokens of prose, source code and structured text: the first ``--tokens`` tokens of each source,
tokenized with the checkpoint's tokenizer, written as ``NAME.json`` (``{"name": .., "source": .., "ids": [..]}``), which
``rounds.py --prompt-ids`` takes.  No device is opened.

    mkprompt.py --out DIR [--tokens 256]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CHECKPOINT = "/data/Qwen3.8-Flash-Next"
HERE = Path(__file__).resolve().parent
SOURCES = {
    "prose": Path(CHECKPOINT) / "README.md",  # the model card: English prose with a few lists
    "code": HERE / "mtp5.py",  # Python source with docstrings
    "struct": Path(CHECKPOINT) / "config.json",  # JSON
}


def build(out: Path, tokens: int, sources: dict[str, Path] = SOURCES, tokenizer=None) -> dict[str, list[int]]:
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    made = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        ids = [int(t) for t in tokenizer(path.read_text(errors="replace"))["input_ids"]][:tokens]
        if len(ids) < tokens:
            raise SystemExit(f"mkprompt: {path} has {len(ids)} tokens, fewer than {tokens}")
        (out / f"{name}.json").write_text(json.dumps({"name": name, "source": str(path), "ids": ids}))
        made[name] = ids
        print(f"mkprompt: {name}: {len(ids)} tokens of {path}", flush=True)
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=256)
    a = ap.parse_args(argv)
    build(Path(a.out), a.tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
