# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The tt/ CPU oracle on capture.py's prompt through all 48 layers (no device): every layer's output residual, the final
hidden state and the logits of every position, for the full-decode checks.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.oracle_full --out DIR"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.persistent.capture import CHECKPOINT, PROMPT
from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38TextModelOracle


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(f"{CHECKPOINT}/tokenizer.json").encode(PROMPT).ids
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Qwen38Checkpoint(Path(CHECKPOINT))
    oracle = Qwen38TextModelOracle(checkpoint, Qwen38Placement(checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3)))
    saved, t0 = {}, time.time()

    def observer(index, hidden, state, aux):
        saved[f"layer{index}"] = hidden[0].float().numpy().astype(np.float32)  # [tokens, 4 x 2560]: the layer's output residual
        oracle._layers.pop(index, None)  # drop the weights
        print(f"layer {index} done at {time.time() - t0:.1f} s", flush=True)

    with torch.no_grad():
        result = oracle.forward(torch.tensor([ids]), logits_to_keep=len(ids), layer_observer=observer)
        embedded = oracle.model_io.embed(torch.tensor([ids])).repeat(1, 1, checkpoint.config.residual_branches)
    np.savez(out / "oracle.npz", ids=np.array(ids), embedded=embedded[0].float().numpy(), hidden=result.hidden_states[0].float().numpy(),
             logits=result.logits[0].float().numpy(), **saved)
    print("tokens", len(ids), "logits", tuple(result.logits.shape), "hidden", tuple(result.hidden_states.shape), "saved", out / "oracle.npz")


if __name__ == "__main__":
    main()
