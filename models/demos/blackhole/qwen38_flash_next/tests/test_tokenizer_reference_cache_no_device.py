# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""chat.load_checkpoint_tokenizer keeps the reference serialization's digest between starts and still refuses a
rewritten backend (a small word-level tokenizer in a temporary directory stands in for the checkpoint's)."""

from __future__ import annotations

import json
import sys

import pytest

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from models.demos.blackhole.qwen38_flash_next import chat  # noqa: E402


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    model = tokenizers.models.WordLevel(vocab={"<unk>": 0, "a": 1, "b": 2, "<eos>": 3, "<pad>": 4}, unk_token="<unk>")
    tokenizer = tokenizers.Tokenizer(model)
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    root = tmp_path / "checkpoint"
    root.mkdir()
    config = {"eos_token": "<eos>", "pad_token": "<pad>", "model_max_length": 128}
    (root / "tokenizer_config.json").write_text(json.dumps(config))
    # The file is the backend transformers builds from it (its added special tokens, its post-processor), as the
    # checkpoint's tokenizer.json is: the loader's comparison then holds.
    staged = root / "staged.json"
    tokenizer.save(str(staged))
    built = transformers.PreTrainedTokenizerFast(tokenizer_file=str(staged), **config)
    built.backend_tokenizer.save(str(root / "tokenizer.json"))
    staged.unlink()
    (root / "chat_template.jinja").write_text("{% for m in messages %}{{ m['content'] }}{% endfor %}")
    monkeypatch.setenv(chat.TOKENIZER_CACHE_VARIABLE, str(tmp_path / "cache"))
    parses: list[str] = []
    real = tokenizers.Tokenizer.from_file

    def counting(path):
        if (
            sys._getframe(1).f_globals.get("__name__") == chat.__name__
        ):  # the loader's reference parse, not transformers'
            parses.append(path)
        return real(path)

    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(counting))
    return root, tmp_path / "cache", parses


def test_the_reference_is_parsed_once_then_its_digest_vouches(checkpoint) -> None:
    root, cache, parses = checkpoint
    first = chat.load_checkpoint_tokenizer(root)
    assert len(parses) == 1 and len(list(cache.glob("tokenizer-reference-*.sha256"))) == 1
    second = chat.load_checkpoint_tokenizer(root)
    assert len(parses) == 1  # no reference parse
    assert second.backend_tokenizer.to_str() == first.backend_tokenizer.to_str()
    assert second.encode("a b") == first.encode("a b")


def test_a_wrong_or_unreadable_cache_entry_parses_the_reference_again(checkpoint) -> None:
    root, cache, parses = checkpoint
    chat.load_checkpoint_tokenizer(root)
    (entry,) = cache.glob("tokenizer-reference-*.sha256")
    entry.write_text("0" * 64 + "\n")
    chat.load_checkpoint_tokenizer(root)
    assert len(parses) == 2 and entry.read_text().strip() != "0" * 64  # rewritten after the comparison agreed
    entry.unlink()
    entry.mkdir()  # unreadable as a file
    chat.load_checkpoint_tokenizer(root)
    assert len(parses) == 3


def test_a_changed_tokenizer_file_gets_its_own_entry(checkpoint) -> None:
    root, cache, parses = checkpoint
    chat.load_checkpoint_tokenizer(root)
    document = json.loads((root / "tokenizer.json").read_text())
    document["model"]["vocab"]["c"] = 5
    (root / "tokenizer.json").write_text(json.dumps(document))
    chat.load_checkpoint_tokenizer(root)
    assert len(parses) == 2 and len(list(cache.glob("tokenizer-reference-*.sha256"))) == 2


def test_a_rewritten_backend_is_refused_even_with_a_cache_entry(checkpoint, monkeypatch, expect_error) -> None:
    root, _, parses = checkpoint
    chat.load_checkpoint_tokenizer(root)  # the entry for the file's own serialization

    class Rewriting(transformers.PreTrainedTokenizerFast):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.backend_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()

    monkeypatch.setattr(transformers, "PreTrainedTokenizerFast", Rewriting)
    with expect_error(chat.Qwen38ChatFormatError, "refusing to serve"):
        chat.load_checkpoint_tokenizer(root)
    assert len(parses) == 2  # the digest did not vouch, so the reference was parsed and compared
