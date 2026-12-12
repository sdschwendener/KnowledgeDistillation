"""Generate tiny Q4_0/Q8_0 Llama GGUFs and test direct LoRA on CPU.

Requires torch, transformers, safetensors and llama.cpp's gguf Python package.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

BIN = Path("target/debug/knowledge-distillation").resolve()


def make_checkpoint(path, kind, tied, width=64, hidden=96):
    layers, heads, kv_heads, vocab = 2, 4, 2, 41
    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=width,
        intermediate_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=32,
        tie_word_embeddings=tied,
        rms_norm_eps=1e-6,
    )
    model = LlamaForCausalLM(cfg).eval()
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_vocab_size(vocab)
    writer.add_context_length(32)
    writer.add_embedding_length(width)
    writer.add_block_count(layers)
    writer.add_feed_forward_length(hidden)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv_heads)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_freq_base(10000.0)
    mapping = {
        "model.embed_tokens": "token_embd",
        "model.norm": "output_norm",
        "lm_head": "output",
    }
    for i in range(layers):
        for hf, gg in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ]:
            mapping[f"model.layers.{i}.{hf}"] = f"blk.{i}.{gg}"
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            tensor_name = mapping[name.removesuffix(".weight")] + ".weight"
            a = parameter.numpy().copy()
            if a.ndim == 1:
                writer.add_tensor(tensor_name, a)
                continue
            # llama.cpp stores Q/K with adjacent rotary pairs within each head.
            h = (
                heads
                if "attn_q." in tensor_name
                else kv_heads
                if "attn_k." in tensor_name
                else None
            )
            if h is not None:
                a = a.reshape(h, 2, -1, width).swapaxes(1, 2).reshape(a.shape).copy()
            packed = gguf.quantize(a, kind)
            writer.add_tensor(tensor_name, packed, raw_dtype=kind)
            rounded = gguf.dequantize(packed, kind)
            if h is not None:
                rounded = (
                    rounded.reshape(h, -1, 2, width).swapaxes(1, 2).reshape(a.shape)
                )
            parameter.copy_(torch.from_numpy(np.ascontiguousarray(rounded)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return model, mapping


def predict(base, ids, adapter=None):
    flags = ["--adapter", adapter] if adapter else []
    return torch.tensor(
        json.loads(
            subprocess.check_output(
                [BIN, "predict-gguf", "--model", base, *flags, ",".join(map(str, ids))]
            )
        )
    )


def run(root, quantizer):
    ids = [1, 5, 3, 10, 25, 14, 23, 2]
    cases = ["Q4_0", "Q8_0"]
    if quantizer:
        cases += ["Q4_K_M", "Q5_K_M", "Q6_K"]
    for label in cases:
        base = root / (label + ".gguf")
        if label in ("Q4_0", "Q8_0"):
            model, _ = make_checkpoint(
                base, gguf.GGMLQuantizationType[label], tied=label == "Q8_0"
            )
        else:
            raw = root / (label + "-float.gguf")
            model, mapping = make_checkpoint(
                raw, gguf.GGMLQuantizationType.F32, False, width=256, hidden=512
            )
            subprocess.run(
                [quantizer, raw, base, label, "2"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            reader = gguf.GGUFReader(base)
            tensors = {t.name: t for t in reader.tensors}
            assert gguf.GGMLQuantizationType[label.removesuffix("_M")] in {
                t.tensor_type for t in tensors.values()
            }
            with torch.no_grad():
                for key, parameter in model.named_parameters():
                    name = mapping[key.removesuffix(".weight")] + ".weight"
                    tensor = tensors[name]
                    rounded = gguf.dequantize(tensor.data, tensor.tensor_type)
                    heads = 4 if "attn_q." in name else 2 if "attn_k." in name else None
                    if heads:
                        rounded = (
                            rounded.reshape(heads, -1, 2, 256)
                            .swapaxes(1, 2)
                            .reshape(parameter.shape)
                        )
                    parameter.copy_(torch.from_numpy(rounded.copy()))
        digest = hashlib.sha256(base.read_bytes()).hexdigest()
        with torch.no_grad():
            expected = model(torch.tensor([ids])).logits[0]
        before = predict(base, ids)
        err = max(
            (predict(base, ids[:n]) - expected[n - 1]).abs().max().item()
            for n in [1, 4, len(ids)]
        )
        # The Candle quantized dot product additionally quantizes activations to Q8.
        print(label, "max error relative to dequantized PyTorch", err, flush=True)
        assert err < (0.025 if "_K" in label else 0.012)
        data = root / "data.jsonl"
        data.write_text(
            json.dumps({"tokens": ids, "teacher_logits": expected[:-1].tolist()}) + "\n"
        )
        out = root / label
        result = subprocess.check_output(
            [
                BIN,
                "train-gguf",
                "--model",
                base,
                "--data",
                data,
                "--output",
                out,
                "--context",
                "16",
                "--epochs",
                "5",
                "--learning-rate",
                "0.008",
                "--lora-rank",
                "4",
            ],
            text=True,
        )
        losses = list(map(float, re.findall(r"loss (\S+)", result)))
        assert losses[-1] < losses[0]
        assert hashlib.sha256(base.read_bytes()).hexdigest() == digest
        assert (
            json.loads((out / "adapter_config.json").read_text())["base_sha256"]
            == digest
        )
        weights = load_file(out / "adapter.safetensors")
        assert len(weights) == 8 and all(
            t.isfinite().all() and t.abs().max() > 0 for t in weights.values()
        )
        after = predict(base, ids, out)
        assert (before - after).abs().max() > 0.005
        torch.testing.assert_close(after, predict(base, ids, out), atol=0, rtol=0)
        if label == "Q8_0":
            wrong = subprocess.run(
                [
                    BIN,
                    "predict-gguf",
                    "--model",
                    base,
                    "--adapter",
                    root / "Q4_0",
                    "1,2",
                ],
                check=False,
                capture_output=True,
            )
            assert wrong.returncode and b"SHA-256 mismatch" in wrong.stderr
        print(label, "LoRA losses", losses, flush=True)


if __name__ == "__main__":
    torch.manual_seed(12)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--llama-quantize",
            type=Path,
            help="also test llama.cpp K-quant checkpoints",
        )
        run(Path(tmp), parser.parse_args().llama_quantize)
