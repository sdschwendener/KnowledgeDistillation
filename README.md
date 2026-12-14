# LLM Knowledge Distillation in Rust

Train a smaller language model (the **student**) to predict the next token like
a larger model (the **teacher**). This [Candle](https://github.com/huggingface/candle)
CLI can update all student weights or train small adapters with LoRA while
keeping the base weights frozen.

## How it works

1. **Score examples.** The teacher assigns a score (logit) to each possible next
   token. Cache those scores once so the teacher and student can run separately.
2. **Train the student.** With cached scores, the default loss gives equal weight
   to predicting the actual next token (cross-entropy) and matching the teacher's
   distribution (KL divergence). Set `--hard-weight 0` for teacher scores alone
   or `--hard-weight 1` for the actual tokens alone.
3. **Check progress.** Pass `--validation-data held-out.jsonl` to either pretrained
   trainer to measure next-token cross-entropy before training and after each epoch.

## Quickstart on CPU

Install Rust with [rustup](https://rustup.rs/). The repository pins Rust 1.91.1.
From the repository root, train a tiny transformer on the [included examples](examples/tiny.jsonl).
No GPU or model download is required.

```sh
mkdir -p checkpoints
cargo run --locked -- train --data examples/tiny.jsonl \
  --vocab 4 --context 8 --output checkpoints/tiny
cargo run --locked -- predict --checkpoint checkpoints/tiny 0,1,2
```

Training prints the loss for each epoch. Prediction prints four logits in token ID
order. The highest score identifies the most likely next token. Use a fresh output
directory for each run.

## Distill a pretrained model

Place two Hugging Face checkpoints in `models/teacher` and `models/student`.
Each directory needs `config.json`, SafeTensors weights and `tokenizer.json`.
Create `train.jsonl` with one sequence per line, for example
`{"text":"The capital of France is Paris."}`.

```sh
mkdir -p checkpoints
cargo run --locked -- cache-teacher --model models/teacher \
  --data train.jsonl --output checkpoints/cache --context 64 --top-k 32
cargo run --locked -- train-hf --model models/student \
  --data checkpoints/cache/teacher.jsonl \
  --teacher-tokenizer checkpoints/cache/tokenizer.json \
  --output checkpoints/student --context 64 --lora-rank 8
```

The cache keeps the 32 highest scores per position to save space. Omit `--top-k`
to keep the full distribution. Set `--context` to fit your longest input prefix.

**Cached logits require matching token IDs.** The example checks this with
`--teacher-tokenizer`. If the tokenizers differ, give `train-hf` teacher-generated
text instead. The student uses its own tokenizer and learns from the resulting tokens.

## Model support

Both formats can serve as local teachers with `cache-teacher` on CPU.

| Student | Training | Output |
| --- | --- | --- |
| Hugging Face SafeTensors | `train-hf` with LoRA, or omit `--lora-rank` for full fine-tuning | Merged checkpoint for `predict-hf` |
| Llama GGUF | `train-gguf` with LoRA on CPU using token IDs | Adapter for `predict-gguf` with the original GGUF |

Supported Hugging Face architectures include Llama, Mistral, Phi-3, Gemma 1,
Qwen2, Qwen3, Qwen3.5, DeepSeek-V3 and Kimi-K2. Compatibility depends on the
checkpoint layout. Qwen3.5 also supports [prepared still images](tools/prepare_qwen35_images.py).
The [checkpoint tests](tests/) use small CPU models. Full-size Qwen3.5 9B and
CUDA training remain unverified.

Run `cargo test --locked` for unit tests or `cargo run --locked -- --help` for all commands.
