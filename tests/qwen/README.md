# Qwen3-0.6B on a single GPU

This batch-one benchmark runs all 28 transformer layers in Blood with PTX
from [blood-incantation #49](https://github.com/thevilledev/blood-incantation/pull/49).
Python prepares the fixture and checks the result against CPU Transformers.
The decoder executable uses Blood and the NVIDIA driver alone.

The fixture uses the five-token prompt “The capital of France is” and
32 greedy steps. Model dimensions, tied embeddings and a 64-position KV
cache are fixed in the runner. Matrices use f16 weights with f32 accumulation.
Scales, activations, rotary tables and cache entries use f32. Each layer writes
keys and values directly into its current cache row. The GPU chooses the
next token with argmax.

## Reproduce

Use Linux x86-64, Blood 0.0.27, Clang 16+, Python 3.12, an NVIDIA GPU
of compute capability 7.5+ and a local checkout of blood-incantation
containing `decode_ptx()` (tested at `f88820c498e426166b139a587bea720e34308699`).
Run from the blood-cuda root. Allow several GB for weights and temporary
files. The CPU reference uses PyTorch and Transformers.

```sh
sh tests/qwen/build.sh ../blood-incantation
cd target
python3 -m venv ref
ref/bin/pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
ref/bin/pip install transformers==4.57.3
mkdir -p qwen
revision=c1899de289a04d12100db370d81485cdf75e47ca
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fLsS --retry 3 "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$revision/$file" -o "qwen/$file"
done
echo 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  qwen/model.safetensors' | sha256sum -c -
ref/bin/python ../tests/qwen/reference.py qwen
sh ../tests/qwen/run.sh
ref/bin/python ../tests/qwen/reference.py
```

The first Python command exports the packed weights, prompt and reference
logits. The last checks every logit within 0.001 absolute error, exact greedy
IDs from the validation logits and every timed token sequence. Reuse the
fixture by repeating the final two commands.

## Tesla T4 results

Driver 580.196.07, one GPU. All 32 tokens matched in every run. Across
4,861,952 logits the maximum absolute error was 0.0000248 and the mean
was 0.00000268. The first pass downloads full logits for validation and
warms up the model. The following runs reuse resident weights and overwrite
the live cache prefix from position zero.

| Warm run | First token (ms) | Decode (tokens/s) | Vocabulary GEMV (ms) |
| -------- | ---------------: | ----------------: | -------------------: |
| 1        |            29.03 |            131.11 |                1.296 |
| 2        |            29.25 |            132.68 |                1.301 |
| 3        |            29.34 |            132.48 |                1.297 |

Time to first token includes sequential prompt processing through the first
token download. It excludes loading, PTX compilation and tokenization.
Decode measures the remaining 31 steps. Each timed step downloads one
four-byte token ID. This counts explicit buffer transfers and excludes
kernel arguments and driver traffic. A separate event benchmark averages
100 launches per trial for the 151,936 × 1,024 vocabulary matrix.

GPU 0 memory sampled every 20 ms with `nvidia-smi` peaked at 1,259 MiB
from a 1 MiB baseline. Sampling covers the whole device and can miss short
peaks. Use an idle GPU 0 for comparable results.
