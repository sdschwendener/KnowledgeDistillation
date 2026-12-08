# Knowledge Distillation

A Rust reference implementation of next-token knowledge distillation. It trains a
single-block, single-head causal transformer student on CPU with Candle. A teacher
model runs separately and provides cached logits. Use full training to update all
student weights, or initialize from a compatible student checkpoint and train
low-rank adapters on the query and value projections.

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

The CLI reads the dataset into memory and expects dense teacher logits. It is
intended for small CPU experiments. Teacher inference, tokenizer integration,
external checkpoint conversion, and distributed training are outside this
implementation's scope.
