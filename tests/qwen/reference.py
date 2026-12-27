"""Prepare a fixed Qwen3-0.6B inference fixture or check a Blood run."""
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "The capital of France is"
STEPS = 32
VOCAB = 151936


@torch.inference_mode()
def prepare(path):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    print("Prompt:", ids.tolist())
    np.savetxt("prompt.txt", ids.numpy().T, fmt="%d")
    # Keep RMS scales in f32. All matrices and embeddings are row-major f16.
    with open("weights.bin", "wb") as out:
        def write(module):
            weight = module.weight
            data = weight.half() if weight.ndim == 2 else weight
            data.numpy().tofile(out)

        write(model.model.embed_tokens)
        for layer in model.model.layers:
            attn = layer.self_attn
            for module in (
                layer.input_layernorm, attn.q_proj, attn.k_proj, attn.v_proj,
                attn.q_norm, attn.k_norm, attn.o_proj, layer.post_attention_layernorm,
                layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj,
            ):
                write(module)
        write(model.model.norm)
        positions = torch.arange(64).float()[:, None]
        angles = positions * model.model.rotary_emb.inv_freq
        torch.cat((angles.cos(), angles.sin()), dim=1).numpy().tofile(out)

    cache = None
    tokens = []
    with open("reference.bin", "wb") as out:
        for _ in range(STEPS):
            result = model(ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            logits = result.logits[:, -1]
            logits.numpy().tofile(out)
            ids = logits.argmax(dim=-1, keepdim=True)
            tokens.append(ids.item())
    print("Reference:", tokenizer.decode(tokens))


def check():
    expected = np.fromfile("reference.bin", dtype="<f4").reshape(STEPS, VOCAB)
    actual = np.fromfile("logits.bin", dtype="<f4").reshape(STEPS, VOCAB)
    delta = np.abs(actual - expected)
    print("Logits:", delta.size, "max abs:", delta.max(), "mean abs:", delta.mean())
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
    for run in range(1, 4):
        timed = np.fromfile(f"tokens-{run}.bin", dtype="<u4")
        np.testing.assert_array_equal(timed, expected.argmax(axis=1))
    np.testing.assert_allclose(actual, expected, atol=0.001, rtol=0, equal_nan=False)
    print("Matched all 32 greedy tokens in all runs")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]))
    else:
        check()
