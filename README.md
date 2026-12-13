# Knowledge Distillation

Train a causal language model in Rust with Candle using next-token cross-entropy,
cached teacher logits, or both. Load a supported Hugging Face SafeTensors
checkpoint for full training or LoRA. Llama GGUF students support CPU LoRA
directly on a frozen quantized base. A small from-scratch transformer is
included for experiments with the loss and optimizer.

## Run locally

Use the pinned Rust toolchain with Cargo. The example uses a four-token vocabulary
and synthetic teacher logits, so it needs no model downloads, GPU, or credentials.

```sh
cargo test --locked
mkdir -p checkpoints

cargo run --locked -- train \
  --data examples/tiny.jsonl --output checkpoints/full --vocab 4 --context 8

cargo run --locked -- train \
  --data examples/tiny.jsonl --output checkpoints/lora --vocab 4 --context 8 \
  --base checkpoints/full --lora-rank 4 --lora-alpha 8

cargo run --locked -- predict --checkpoint checkpoints/lora 0,1,2
```

Use fresh output directories for training. Each checkpoint contains
`config.json` and `base.safetensors`. LoRA checkpoints also contain
`adapter.safetensors`. The `predict` command restores both sets of weights when
an adapter is present and prints a JSON vector of next-token logits.

## Supply teacher data

Provide UTF-8 JSONL with one record per sequence. Each record contains integer
`tokens` and a two-dimensional `teacher_logits` array. Teacher and student must
use the same tokenizer and vocabulary ordering. Logit row `i` contains one raw
score per vocabulary entry, produced by the teacher from the prefix ending at
`tokens[i]`. The corresponding hard target is `tokens[i + 1]`, so a sequence
of length N has N−1 logit rows. Trim padding before exporting. The student
context must accommodate each input prefix.

Training uses AdamW and one sequence per optimizer step. The loss mixes next-token
cross-entropy and KL divergence from the teacher distribution to the student
distribution, both softened at the same temperature for the KL term. The KL
term is scaled by temperature squared. Use `--hard-weight 0` for pure
distillation or `--hard-weight 1` for pure cross-entropy.

`train` keeps its dataset in memory. `train-hf` and `train-gguf` stream one
record at a time each epoch. Wrapped Qwen3.5 models first scan for images.
Dense teacher logits still require memory proportional to sequence length
times vocabulary size. All trainers check saved weights for non-finite values
and rename a staging directory into place only after the checkpoint is complete.

### Cache a local teacher

`cache-teacher` runs a supported Hugging Face or Llama GGUF teacher on CPU.
Supply JSONL with `tokens` or, for Hugging Face, `text`. The command scores
the supplied sequences and preserves response masks. Use a new output directory.

```sh
cargo run --locked -- cache-teacher --model models/teacher --data train.jsonl \
  --output cache --top-k 32
cargo run --locked -- train-hf --model models/student --data cache/teacher.jsonl \
  --teacher-tokenizer cache/tokenizer.json --validation-data held-out.jsonl \
  --output checkpoints/student --lora-rank 8
```

The cache includes `tokenizer.json` when the teacher directory supplies one.
Omit `--top-k` for dense logits. With it, each row stores K raw scores in
`teacher_logits` and corresponding distinct IDs in `teacher_token_ids`.
Both pretrained trainers renormalize those K scores at training temperature.
The student softmax still covers its full vocabulary. This approximates dense
distillation and reduces cache size. The teacher still computes full logits.

## Train a pretrained student

Place a compatible Hugging Face model in a local directory with `config.json`
and either `model.safetensors` or a SafeTensors shard index and all its shards.
For text data, also include `tokenizer.json`. The trainer accepts JSONL records
with a `text` field and tokenizes the text with the student tokenizer. This path
uses next-token cross-entropy and works with text produced by a teacher with a
different tokenizer. The cached-logit format above also works with pretrained
students and requires matching teacher and student token IDs.

For both pretrained trainers, `--hard-weight` defaults to 0.5 on records with
logits and 1 on records without them. Setting it below 1 explicitly requires
`teacher_logits` on every record. To check token IDs, pass
`--teacher-tokenizer /path/to/teacher/tokenizer.json`. This compares the
token-to-ID mapping with the student's `tokenizer.json` or GGUF token table.

Use `--validation-data` with either pretrained trainer to report held-out
next-token cross-entropy before training and after each epoch. It averages
over unmasked target tokens and needs no teacher logits, even for pure KL training.

Set `loss_start` to the zero-based index of the first target token. For
example, `{"tokens":[1,2,3,4],"loss_start":2}` scores tokens 3 and 4.
Both losses use this mask. Keep all N−1 teacher rows, including masked rows,
and count image tokens after expansion.

```sh
cargo run --locked -- train-hf --model models/student --data teacher-text.jsonl \
  --output checkpoints/student --lora-rank 8

cargo run --locked -- predict-hf --model checkpoints/student 1,2,3
```

Omit `--lora-rank` to update all model parameters. LoRA trains query and value
projections for separate Q/K/V architectures and the fused Q/K/V projection
for Phi-3. The output directory contains merged Hugging Face weights that can
be reloaded for inference or another training run. Training uses F32 weights
and activations by default on CPU. Select CUDA with
`cargo run --locked --features cuda -- train-hf ... --cuda` on a machine with
a supported CUDA toolkit and device.

Compatibility follows the architecture and tensor layout in the checkpoint.
The dense text backends recognize Llama, Phi-3, first-generation Gemma,
Mistral, Qwen2, and Qwen3. A DeepSeek distill checkpoint that uses Llama or
Qwen can use the corresponding backend. The pretrained trainer also accepts
`{"tokens":[1,2,3]}` records for hard targets alone. Teacher logits and
student IDs must have the same vocabulary and token ordering.

### DeepSeek-V3 and Kimi-K2 sparse MoE

`train-hf` and `predict-hf` recognize `deepseek_v3` and `kimi_k2`.
They implement multi-head latent attention, dense initial layers, routed and
shared SwiGLU experts, grouped sigmoid routing, and default or YaRN rotary
positions. The correction bias selects experts. The original sigmoid scores
supply the mixture weights and their gradients.

Both packed and per-expert SafeTensors layouts work. LoRA targets
`q_b_proj` (or `q_proj` for direct queries) and `kv_b_proj`. Full training
also updates the router and the experts used by the batch. The loader accepts
floating-point weights and dynamic block-scaled E4M3FN FP8 weights with
floating-point `weight_scale_inv` tensors. For FP8, it expands the weights
on the host, computes in F32 and saves a floating-point checkpoint. Budget
memory for the entire model, including inactive experts, and for optimizer
state when using full training. The tests use reduced-size instances of both
layouts. Full-scale DeepSeek and Kimi models require much larger hardware.

### Qwen3.5 9B

Pass the locally downloaded `Qwen/Qwen3.5-9B` directory to `train-hf`.
The backend reads the text decoder from the original checkpoint layout and also
accepts standalone `qwen3_5_text` checkpoints. It uses the configured order of
Gated DeltaNet and gated full-attention layers, including partial RoPE for text.
LoRA targets the DeltaNet input QKV projection and the full-attention query
and value projections. LoRA preserves the vision encoder and any multi-token
prediction weights.

```sh
cargo run --locked --features cuda -- train-hf \
  --model models/Qwen3.5-9B --data teacher-text.jsonl \
  --output checkpoints/qwen35-9b --lora-rank 8 --context 128 --cuda
```

Qwen3.5 uses BF16 base computation by default for CUDA LoRA and F32 adapter
parameters. On CPU, the trainer loads F32 or BF16 checkpoint files with F32
computation. Full fine-tuning uses F32. This implementation trains on one
unpadded sequence at a time and computes DeltaNet recurrence in chunks with
differentiable Candle operations. Multi-token prediction heads are carried
through export. The training objective predicts the next token.

The published 9B weights and CUDA path have yet to be benchmarked. The CPU
test builds a small Transformers checkpoint with three DeltaNet layers and
one full-attention layer and verifies LoRA, sharded loading, and inference parity.
Run it in a Python environment with PyTorch 2.7+ and Transformers 5.3.0.

```sh
cargo build --locked
python tests/qwen35_smoke.py
```

### Qwen3.5 still-image distillation

Prepare one JSONL manifest row per sequence, with image paths relative to the
manifest. The tokenized prompt should contain the checkpoint's usual vision
start, image pad, and vision end markers. Supply one image pad for each image.
The manifest accepts either `text` or pretokenized `tokens`. For response-only
training, use `prompt_bytes` with text or set `loss_start` in the expanded sequence.

```json
{"text":"<|vision_start|><|image_pad|><|vision_end|> Describe the image. A red square.","images":["red.png"]}
```

```sh
python tools/prepare_qwen35_images.py --model models/Qwen3.5-9B \
  --manifest images.jsonl --output image-patches.jsonl
cargo run --locked -- train-hf --model models/Qwen3.5-9B --data image-patches.jsonl \
  --output checkpoints/qwen35-images --lora-rank 8 --context 2048
head -n 1 image-patches.jsonl > one-image.json
cargo run --locked -- predict-image --model checkpoints/qwen35-images --record one-image.json
```

The preparation script uses Pillow, Transformers 5.3.0 and the local image
processor to resize and normalize pixels. Rust runs patch projection,
interpolated position embeddings, vision attention, patch merging and the
text decoder with interleaved three-axis RoPE. Size `--context` for the
expanded token sequence. Full training updates the vision and text weights.
LoRA updates the text adapters. Both objectives exclude image placeholders
from the next-token targets.

For soft distillation, include `teacher_logits` aligned to the **expanded**
sequence, with one row per next-token target. Generate these logits using
the same image and token alignment. Use a prefix ending at the prompt for
next-token inference. This input path supports still images.

## Direct GGUF LoRA

`train-gguf` accepts a single Llama GGUF and JSONL token IDs from the base
model's tokenizer, optionally with dense teacher logits. It runs packed CPU
matrix products and trains query and value adapters. The backward pass
dequantizes blocks of output rows for the input gradient. Only the selected
token embedding rows are expanded for lookup.

```sh
cargo run --locked -- train-gguf --model llama-q4_0.gguf --data teacher-ids.jsonl \
  --output checkpoints/gguf-adapter --context 128 --lora-rank 8
cargo run --locked -- predict-gguf --model llama-q4_0.gguf \
  --adapter checkpoints/gguf-adapter 1,2,3
```

The adapter directory contains SafeTensors weights and the SHA-256 of the
base GGUF. Reload it with this CLI and the matching base file. CPU checkpoint
tests cover Q4_0, Q8_0, Q4_K_M, Q5_K_M and Q6_K, including mixed tensor types
and tied output embeddings.

## Use GGUF through llama.cpp

Start a compatible `llama-server` with the GGUF teacher, then pass a JSONL file
with one `{"prompt":"..."}` record per line. The generator writes the prompt
followed by the completion in each `text` record. By default `train-hf` scores
both. Add `--response-only` to `generate-text` to include the UTF-8 prompt
length in `prompt_bytes`. Training then starts at the first target token
that extends past the prompt. Use either `prompt_bytes` or `loss_start`.

```sh
llama-server --model teacher.gguf --port 3000
```

```sh
cargo run --locked -- generate-text --prompts prompts.jsonl --output teacher-text.jsonl
cargo run --locked -- export-gguf --model checkpoints/student \
  --converter /path/to/llama.cpp/convert_hf_to_gguf.py --output student.gguf
```

Generation uses `curl` and the llama.cpp completion endpoint. Export invokes
the upstream converter with `python3` and requires its Python dependencies and
a converter-compatible tokenizer. The output uses F16 weights. Use
`llama-quantize` to create a quantized base for `train-gguf`.

## Reproduce the checkpoint checks

Build the debug binary with `cargo build --locked`. The tests below create
small checkpoints locally and compare CPU outputs with independent reference
implementations. Install PyTorch 2.7+, Transformers 5.3.0, Pillow, and the
llama.cpp `gguf` Python package (or add llama.cpp's `gguf-py` to `PYTHONPATH`).

```sh
cargo test --locked
python tests/qwen35_smoke.py
python tests/vision_smoke.py
python tests/moe_smoke.py
python tests/gguf_smoke.py
```

To include the three K-quant cases, run
`python tests/gguf_smoke.py --llama-quantize /path/to/llama-quantize`.
These cases were verified using llama.cpp b6000.
