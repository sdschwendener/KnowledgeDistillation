"""Check both sparse MLA checkpoint layouts against Transformers 5.3 on CPU."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

BIN = Path("target/debug/knowledge-distillation").resolve()


def run(root, kimi, fp8=False):
    source = root / ("kimi" if kimi else "fp8" if fp8 else "deepseek")
    config = DeepseekV3Config(
        vocab_size=41,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=48,
        num_hidden_layers=3,
        first_k_dense_replace=1,
        moe_intermediate_size=16,
        n_routed_experts=8,
        n_shared_experts=1,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        q_lora_rank=None if kimi else 12,
        kv_lora_rank=8,
        qk_rope_head_dim=8,
        qk_nope_head_dim=6,
        v_head_dim=4,
        max_position_embeddings=64,
        rope_interleave=not kimi,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 2.0,
            "original_max_position_embeddings": 32,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    )
    model = DeepseekV3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, tensor in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                tensor.uniform_(-0.07, 0.07)
    model.save_pretrained(source)
    if not kimi:
        save_file(
            dict(model.state_dict()),
            source / "model.safetensors",
            metadata={"format": "pt"},
        )
    weights = load_file(source / "model.safetensors")
    if fp8:
        cfg = json.loads((source / "config.json").read_text())
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [8, 8],
        }
        (source / "config.json").write_text(json.dumps(cfg))
        # Keep scales in a different shard and include partial edge blocks and packed experts.
        values, scales = {}, {}
        for k, weight in weights.items():
            if weight.ndim < 2 or ".layers." not in k:
                values[k] = weight
                continue
            rows, cols = weight.shape[-2:]
            scales_k = (
                torch.rand((*weight.shape[:-2], (rows + 7) // 8, (cols + 7) // 8))
                * 0.009
                + 0.0007
            )
            broadcast = scales_k.repeat_interleave(8, -2).repeat_interleave(8, -1)[
                ..., :rows, :cols
            ]
            values[k] = (weight / broadcast).to(torch.float8_e4m3fn)
            scales[k + "_scale_inv"] = scales_k
            weights[k] = values[k].float() * broadcast
        model.load_state_dict(weights)
        save_file(values, source / "values.safetensors")
        save_file(scales, source / "scales.safetensors")
        (source / "model.safetensors").unlink()
        index = {
            **dict.fromkeys(values, "values.safetensors"),
            **dict.fromkeys(scales, "scales.safetensors"),
        }
        (source / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
    if kimi:
        # Kimi uses DeepSeek MLA + grouped MoE, with per-expert checkpoint names.
        for key in list(weights):
            if key.endswith("experts.gate_up_proj"):
                for i, expert in enumerate(weights.pop(key)):
                    gate, up = expert.chunk(2)
                    for name, tensor in [("gate_proj", gate), ("up_proj", up)]:
                        weights[key.replace("gate_up_proj", f"{i}.{name}.weight")] = (
                            tensor.contiguous()
                        )
            elif key.endswith("experts.down_proj"):
                for i, down in enumerate(weights.pop(key)):
                    weights[key.replace("down_proj", f"{i}.down_proj.weight")] = (
                        down.contiguous()
                    )
        save_file(weights, source / "model.safetensors")
        cfg = json.loads((source / "config.json").read_text())
        cfg["model_type"] = "kimi_k2"
        (source / "config.json").write_text(json.dumps(cfg))
    ids = [1, 4, 7, 12, 17, 5, 10, 9, 2]
    with torch.no_grad():
        reference = model(torch.tensor([ids]), use_cache=False).logits[0]
    for n in (1, 4, len(ids)):
        actual = subprocess.check_output(
            [BIN, "predict-hf", "--model", source, ",".join(map(str, ids[:n]))]
        )
        actual = torch.tensor(json.loads(actual))
        error = (actual - reference[n - 1]).abs().max().item()
        print(source.name, "prefix", n, "max logit error", error, flush=True)
        torch.testing.assert_close(actual, reference[n - 1], atol=3e-5, rtol=1e-4)
    data = root / "teacher.jsonl"
    data.write_text(
        json.dumps({"tokens": ids, "teacher_logits": reference[:-1].tolist()}) + "\n"
    )
    for name, flags in [("lora", ["--lora-rank", "3"]), ("full", [])]:
        out = root / (source.name + name)
        result = subprocess.check_output(
            [
                BIN,
                "train-hf",
                "--model",
                source,
                "--data",
                data,
                "--output",
                out,
                "--context",
                "16",
                "--epochs",
                "4",
                "--learning-rate",
                "0.003",
                *flags,
            ],
            text=True,
        )
        losses = list(map(float, re.findall(r"loss (\S+)", result)))
        assert losses[-1] < losses[0], losses
        tuned = load_file(out / "model.safetensors")
        changed = [k for k in weights if not torch.equal(weights[k], tuned[k])]
        if name == "lora":
            assert len(changed) == 6 and all(
                k.endswith(("q_proj.weight", "q_b_proj.weight", "kv_b_proj.weight"))
                for k in changed
            )
        else:
            assert any(".experts." in k for k in changed) and any(
                k.endswith("mlp.gate.weight") for k in changed
            )
            assert not any(k.endswith("e_score_correction_bias") for k in changed)
        print(source.name, name, losses, flush=True)
        if not kimi:
            with torch.no_grad():
                hf = DeepseekV3ForCausalLM.from_pretrained(out)(
                    torch.tensor([ids])
                ).logits[0, -1]
            rust = subprocess.check_output(
                [BIN, "predict-hf", "--model", out, ",".join(map(str, ids))]
            )
            torch.testing.assert_close(
                torch.tensor(json.loads(rust)), hf, atol=3e-5, rtol=1e-4
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(31)
    with tempfile.TemporaryDirectory() as tmp:
        for kimi in (False, True):
            run(Path(tmp), kimi)
        run(Path(tmp), False, fp8=True)
