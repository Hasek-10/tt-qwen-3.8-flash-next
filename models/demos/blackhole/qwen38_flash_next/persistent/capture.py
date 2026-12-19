# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Real inputs for the functional layer, from the tt/ CPU oracle (no device): run a short English prompt through the
first layers and save, at each wanted layer, the residuals that enter the attention and the MLP gated-residual reads, the
attention block's output, and everything the oracle derives from them (BF16 checkpoint weights, not the BF4 experts).

    python -m models.demos.blackhole.qwen38_flash_next.persistent.capture --layers 2,12 --out DIR"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38TextModelOracle

CHECKPOINT = "/data/Qwen3.8-Flash-Next"
PROMPT = (
    "The tide had gone out further than anyone in the village could remember, and the old harbour lay open like a "
    "book nobody had read. def mean(values): return sum(values) / len(values). In 1905 the paper gave three reasons."
)


class Done(Exception):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(f"{CHECKPOINT}/tokenizer.json").encode(PROMPT).ids
    layers = sorted(int(x) for x in a.layers.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Qwen38Checkpoint(Path(CHECKPOINT))
    placement = Qwen38Placement(checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3))
    oracle = Qwen38TextModelOracle(checkpoint, placement)
    for index in layers:
        layer = oracle.layer(index)
        read, write = layer.mlp_gr.read, layer.mlp_gr.write
        seen = {}

        def spy_read(residual, read=read, seen=seen):
            block, state = read(residual)
            seen.update(residual=residual, block_in=block, injection=state.injection)
            return block, state

        def spy_write(output, state, write=write, seen=seen):
            result = write(output, state)
            seen.update(moe_out=output, residual_out=result)
            return result

        layer.mlp_gr.read, layer.mlp_gr.write = spy_read, spy_write
        a_read, a_write = layer.attention_gr.read, layer.attention_gr.write

        def spy_attn_read(residual, read=a_read, seen=seen):
            block, state = read(residual)
            seen.update(attn_residual=residual, attn_block_in=block, attn_injection=state.injection)
            return block, state

        def spy_attn_write(output, state, write=a_write, seen=seen):
            seen.update(attn_out=output)
            return write(output, state)

        layer.attention_gr.read, layer.attention_gr.write = spy_attn_read, spy_attn_write
        layer._spy = seen
    t0 = time.time()

    def observer(index, hidden, state, aux):
        print(f"layer {index} done at {time.time() - t0:.1f} s", flush=True)
        if index in layers:
            s = {k: v[0].float().numpy() for k, v in oracle.layer(index)._spy.items()}
            s.update(logits=aux.routing.logits.float().numpy(), scores=aux.routing.scores.float().numpy(),
                     indices=aux.routing.indices.numpy(), ids=np.array(ids))
            np.savez(out / f"layer{index}.npz", **s)
        oracle._layers.pop(index, None)  # drop the weights
        if index == layers[-1]:
            raise Done

    try:
        with torch.no_grad():
            oracle.forward(torch.tensor([ids]), layer_observer=observer)
    except Done:
        pass
    print("tokens", len(ids), "saved", sorted(p.name for p in out.glob("*.npz")))


if __name__ == "__main__":
    main()
