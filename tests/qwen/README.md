# Qwen3-0.6B on a single GPU

This optional benchmark runs a language model on one NVIDIA GPU.
Python prepares the weights and compares 32 generated tokens with a CPU reference.
Only the benchmark needs the model and Python.

## Run the benchmark

Use Linux x86-64, Blood 0.0.28, Clang 16 or later, Python 3.12, and an NVIDIA GPU with compute capability 7.5 or later.
Clone [blood-incantation](https://github.com/thevilledev/blood-incantation) next to this checkout for [`decode_ptx()`](https://github.com/thevilledev/blood-incantation/blob/main/pkg/ptx/decode.blood).
Allow several GB for the weights and temporary files. Run these commands at the blood-cuda root.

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

To reuse the weights and CPU reference, repeat the last two commands in `target`.
All 32 tokens must match on every run. The absolute error for each logit must be at most 0.001.
