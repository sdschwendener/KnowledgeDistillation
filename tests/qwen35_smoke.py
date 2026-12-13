"""CPU checkpoint parity and training against Transformers 5.3.0.

Run `cargo build --locked` first. Requires torch >= 2.7 and transformers==5.3.0.
Checkpoints are generated locally and removed when the test exits.
"""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
)


def check(binary, directory):
    torch.manual_seed(23)
    torch.set_num_threads(1)
    text = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        linear_key_head_dim=4,
        linear_value_head_dim=6,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    )
    assert text.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    model = Qwen3_5ForCausalLM(text).eval()
    print(f"Qwen3.5 text fixture has {model.num_parameters():,} parameters", flush=True)
    with torch.no_grad():
        # Exercise the unit-offset norms with nonzero learned weights.
        for name, parameter in model.named_parameters():
            if name.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight", "model.norm.weight")):
                parameter.uniform_(-0.1, 0.1)
    standalone = directory / "standalone"
    model.save_pretrained(standalone)
    direct = directory / "direct-namespace"
    direct.mkdir()
    (direct / "config.json").write_bytes((standalone / "config.json").read_bytes())
    save_file(
        {key.replace("model.language_model.", "model.", 1): tensor
         for key, tensor in load_file(standalone / "model.safetensors").items()},
        direct / "model.safetensors",
    )
    config = Qwen3_5Config(
        text_config=text.to_dict(),
        vision_config={
            "depth": 1, "hidden_size": 16, "num_heads": 4,
            "intermediate_size": 32, "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
    )
    wrapped = Qwen3_5ForConditionalGeneration(config).eval()
    wrapped.model.language_model.load_state_dict(model.model.state_dict())
    wrapped.lm_head.load_state_dict(model.lm_head.state_dict())
    source = directory / "wrapped"
    wrapped.save_pretrained(source, max_shard_size="25KB")
    assert (source / "model.safetensors.index.json").is_file()
    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(32)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(source / "tokenizer.json"))
    ids = [1] + [3 + (p * 7) % 29 for p in range(45)]

    def logits(reference, tokens):
        with torch.no_grad():
            return reference(torch.tensor([tokens]), use_cache=False).logits[0].float()

    def rust_logits(model_dir, tokens, *flags):
        output = subprocess.check_output(
            [binary, "predict-hf", "--model", str(model_dir), *flags, ",".join(map(str, tokens))],
            text=True,
        )
        return torch.tensor(json.loads(output))

    expected = logits(model, ids)
    for folder in (standalone, direct, source):
        for length in (1, 3, 17, 32, 33, 46):
            actual = rust_logits(folder, ids[:length])
            error = (actual - expected[length - 1]).abs().max().item()
            print(f"{folder.name}, length {length}, max F32 logit error {error:.3g}", flush=True)
            torch.testing.assert_close(actual, expected[length - 1], atol=3e-5, rtol=1e-4)

    dataset = directory / "teacher.jsonl"
    training = [ids[:40], ids[3:43]]
    dataset.write_text("".join(
        json.dumps({"tokens": sample, "teacher_logits": logits(model, sample[:-1]).tolist()}) + "\n"
        for sample in training
    ))
    output = directory / "merged"
    run = subprocess.run(
        [binary, "train-hf", "--model", str(source), "--data", str(dataset),
         "--output", str(output), "--context", "48", "--epochs", "4",
         "--lora-rank", "4", "--learning-rate", "0.01"],
        check=True, text=True, stdout=subprocess.PIPE,
    )
    print(run.stdout, end="", flush=True)
    losses = [float(value) for value in re.findall(r"loss ([\d.eE+-]+)", run.stdout)]
    assert len(losses) == 4 and all(map(math.isfinite, losses)) and losses[-1] < losses[0]
    tuned = load_file(output / "model.safetensors")
    original = {}
    for shard in source.glob("*.safetensors"):
        original.update(load_file(shard))
    assert tuned.keys() == original.keys()
    changed = {key for key, value in tuned.items() if not torch.equal(value, original[key])}
    prefix = "model.language_model.layers"
    expected_changes = {
        *(f"{prefix}.{i}.linear_attn.in_proj_qkv.weight" for i in range(3)),
        f"{prefix}.3.self_attn.q_proj.weight",
        f"{prefix}.3.self_attn.v_proj.weight",
    }
    assert changed == expected_changes, changed
    reloaded, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        output, local_files_only=True, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not loading[key], loading
    ref = logits(reloaded.eval(), ids)[-1]
    torch.testing.assert_close(rust_logits(output, ids), ref, atol=3e-5, rtol=1e-4)
    assert (ref - expected[-1]).abs().max() > 1e-4

    before = F.cross_entropy(expected[:-1], torch.tensor(ids[1:])).item()
    after = F.cross_entropy(logits(reloaded, ids[:-1]), torch.tensor(ids[1:])).item()
    print(f"Confirmed {len(changed)} targeted tensors changed; sequence CE {before:.4f} → {after:.4f}")


    full_output = directory / "full"
    subprocess.run(
        [binary, "train-hf", "--model", str(source), "--data", str(dataset),
         "--output", str(full_output), "--context", "48", "--learning-rate", "0.001"],
        check=True,
    )
    full = load_file(full_output / "model.safetensors")
    for name in ("conv1d.weight", "A_log", "dt_bias", "in_proj_a.weight", "in_proj_b.weight"):
        key = f"{prefix}.0.linear_attn.{name}"
        assert torch.isfinite(full[key]).all() and not torch.equal(full[key], original[key])
    assert all(
        torch.equal(full[key], value) for key, value in original.items()
        if key.startswith("model.visual.")
    )
    print("Verified full training updates DeltaNet weights and preserves vision tensors", flush=True)

    tied_source = directory / "wrapped-bf16-tied"
    tied_config = Qwen3_5Config(
        text_config=text.to_dict(), vision_config=config.vision_config.to_dict(),
        tie_word_embeddings=True,
    )
    tied = Qwen3_5ForConditionalGeneration(tied_config).to(torch.bfloat16).eval()
    tied.save_pretrained(tied_source)
    assert "lm_head.weight" not in load_file(tied_source / "model.safetensors")
    tokenizer.save(str(tied_source / "tokenizer.json"))
    torch.testing.assert_close(
        rust_logits(tied_source, ids),
        logits(tied.float(), ids)[-1], atol=3e-5, rtol=1e-4,
    )
    text_data = directory / "text.jsonl"
    sample = " ".join(f"t{i}" for i in ids)
    prompt = " ".join(f"t{i}" for i in ids[:5])
    text_data.write_text(json.dumps({"text": sample, "prompt_bytes": len(prompt.encode())}) + "\n")
    bf16_output = directory / "merged-bf16"
    command = [
        binary, "train-hf", "--model", str(tied_source), "--data", str(text_data),
        "--output", str(bf16_output), "--context", "48", "--lora-rank", "4",
    ]
    for flag, value, error in [
        ("--hard-weight", "0", "teacher_logits"),
        ("--learning-rate", "1e40", "learning rate"),
        ("--temperature", "1e-30", "temperature"),
        ("--lora-alpha", "1e-60", "LoRA"),
    ]:
        failed = subprocess.run(command + [flag, value], capture_output=True, text=True)
        assert failed.returncode and error in failed.stderr and not bf16_output.exists()
    result = subprocess.check_output(
        command + ["--epochs", "2", "--learning-rate", "0.025"], text=True,
    )
    student = logits(tied, ids)[4:-1]
    expected_ce = F.cross_entropy(student, torch.tensor(ids[5:])).item()
    assert math.isclose(float(result.splitlines()[0].split()[-1]), expected_ce, abs_tol=3e-6)
    original = load_file(tied_source / "model.safetensors")
    tuned = load_file(bf16_output / "model.safetensors")
    assert tuned.keys() == original.keys()
    assert all(tuned[key].dtype == value.dtype for key, value in original.items())
    assert {key for key, value in tuned.items() if not torch.equal(value, original[key])} == expected_changes
    print("Verified LoRA on BF16-stored weights and a tied LM head with a nested config", flush=True)

    cache = directory / "cache"
    subprocess.run(
        [binary, "cache-teacher", "--model", source, "--data", text_data,
         "--output", cache, "--context", "48", "--top-k", "5"], check=True,
    )
    data = cache / "teacher.jsonl"
    row = json.loads(data.read_text())
    assert row["tokens"] == ids and row["loss_start"] == 5
    values, indices = expected[:-1].topk(5)
    torch.testing.assert_close(torch.tensor(row["teacher_logits"]), values)
    assert row["teacher_token_ids"] == indices.tolist()
    result = subprocess.check_output(
        [binary, "train-hf", "--model", tied_source, "--data", data,
         "--teacher-tokenizer", cache / "tokenizer.json", "--validation-data", text_data,
         "--output", directory / "sparse", "--context", "48", "--lora-rank", "4",
         "--hard-weight", "0"], text=True,
    )
    baseline, loss, final = [float(line.split()[-1]) for line in result.splitlines()]
    student_log = (student / 2).log_softmax(-1).gather(1, indices[4:])
    kl = F.kl_div(student_log, (values[4:] / 2).softmax(-1), reduction="batchmean")
    assert math.isclose(baseline, expected_ce, abs_tol=3e-6) and math.isfinite(final)
    assert math.isclose(loss, 4 * kl.item(), abs_tol=3e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/debug/knowledge-distillation"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="qwen35-smoke-") as tmp:
        check(str(args.binary.resolve(strict=True)), Path(tmp))
