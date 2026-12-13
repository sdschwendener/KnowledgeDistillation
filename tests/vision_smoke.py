"""CPU Qwen3.5 image parity, target masking, full training and LoRA."""

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
)

BIN = Path("target/debug/knowledge-distillation").resolve()
PREP = Path("tools/prepare_qwen35_images.py").resolve()


def run(root):
    text = Qwen3_5TextConfig(
        vocab_size=48,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=64,
        linear_key_head_dim=4,
        linear_value_head_dim=6,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 2, 2],
            "mrope_interleaved": True,
        },
    )
    cfg = Qwen3_5Config(
        text_config=text.to_dict(),
        image_token_id=45,
        vision_start_token_id=43,
        vision_end_token_id=44,
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "out_hidden_size": 48,
            "num_position_embeddings": 16,
        },
    )
    source = root / "source"
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    model.save_pretrained(source)
    processor = Qwen2VLImageProcessor(
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=256,
        max_pixels=512,
    )
    processor.save_pretrained(source)
    ids = [1, 43, 45, 44, 17, 6, 9, 12]
    tokenizer = Tokenizer(
        models.WordLevel({f"t{i}": i for i in range(48)}, unk_token="t0")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(source / "tokenizer.json"))
    for label, color in [("red", (230, 13, 7)), ("blue", (7, 13, 230))]:
        im = Image.new("RGB", (24, 16), color)
        im.putpixel((7, 10), (255, 255, 255))
        im.save(root / (label + ".png"))
    manifest = root / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"tokens": ids, "images": ["red.png"], "loss_start": 2})
        + "\n"
        + json.dumps({
            "text": " ".join(f"t{i}" for i in ids),
            "images": ["blue.png"],
            "prompt_bytes": len(b"t1 t43 t45 t44"),
        })
        + "\n"
    )
    data = root / "prepared.jsonl"
    subprocess.run(
        [
            sys.executable,
            PREP,
            "--model",
            source,
            "--manifest",
            manifest,
            "--output",
            data,
        ],
        check=True,
    )
    records = [json.loads(l) for l in data.read_text().splitlines()]
    assert [row["loss_start"] for row in records] == [2, 9]

    def expected(hf, row):
        tokens = torch.tensor([row["tokens"]])
        images = row["images"]
        with torch.no_grad():
            return hf(
                tokens,
                pixel_values=torch.cat(
                    [torch.tensor(i["pixel_values"]) for i in images]
                ),
                image_grid_thw=torch.tensor([i["grid_thw"] for i in images]),
                mm_token_type_ids=(tokens == 45).long(),
                use_cache=False,
            ).logits[0]

    def rust(model_dir, row):
        record = root / "record.json"
        record.write_text(json.dumps(row))
        return torch.tensor(
            json.loads(
                subprocess.check_output(
                    [BIN, "predict-image", "--model", model_dir, "--record", record]
                )
            )
        )

    refs = []
    for row in records:
        assert row["images"][0]["grid_thw"] == [1, 4, 6]
        ref = expected(model, row)
        actual = rust(source, row)
        print(
            "vision logit max error", (actual - ref[-1]).abs().max().item(), flush=True
        )
        torch.testing.assert_close(actual, ref[-1], atol=3e-5, rtol=1e-4)
        row["teacher_logits"] = ref[:-1].tolist()
        refs.append(ref)
    assert (refs[0][-1] - refs[1][-1]).abs().max() > 1e-4
    combined = {
        "tokens": records[0]["tokens"] + records[1]["tokens"],
        "images": records[0]["images"] + records[1]["images"],
    }
    torch.testing.assert_close(
        rust(source, combined), expected(model, combined)[-1], atol=3e-5, rtol=1e-4
    )
    invalid = {"tokens": ids, "images": records[0]["images"]}
    record = root / "invalid.json"
    record.write_text(json.dumps(invalid))
    rejected = subprocess.run(
        [BIN, "predict-image", "--model", source, "--record", record],
        check=False,
        capture_output=True,
    )
    assert rejected.returncode and b"placeholder count" in rejected.stderr
    mask = torch.tensor(records[0]["tokens"][1:]) != 45
    mask[:records[0]["loss_start"] - 1] = False
    ce = torch.nn.functional.cross_entropy(
        refs[0][:-1][mask], torch.tensor(records[0]["tokens"][1:])[mask]
    ).item()
    # One record lets us compare the reported first-step CE/KL against the masked oracle.
    data.write_text(json.dumps(records[0]) + "\n")
    for name, flags in [("lora", ["--lora-rank", "4"]), ("full", [])]:
        out = root / name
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
                "24",
                "--epochs",
                "3",
                "--learning-rate",
                "0.002",
                *flags,
            ],
            text=True,
        )
        losses = list(map(float, re.findall(r"loss (\S+)", result)))
        assert (
            math.isclose(losses[0], ce * 0.5, abs_tol=3e-6) and losses[-1] < losses[0]
        ), (ce, losses)
        hf = Qwen3_5ForConditionalGeneration.from_pretrained(out).eval()
        torch.testing.assert_close(
            rust(out, records[0]), expected(hf, records[0])[-1], atol=4e-5, rtol=1e-4
        )
        orig, tuned = (load_file(p / "model.safetensors") for p in [source, out])
        changed = {k for k in orig if not torch.equal(orig[k], tuned[k])}
        assert ("model.visual.patch_embed.proj.weight" in changed) == (name == "full")
        assert any("model.visual.blocks" in k for k in changed) == (name == "full")
        assert (out / "preprocessor_config.json").is_file()
        print("vision", name, losses, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(156)
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
