"""Prepare still-image JSONL with a checkpoint's Hugging Face image processor.

Each input row contains tokens or text (one image placeholder per image) and images
(paths relative to the manifest). Optional teacher_logits must already align
with the expanded sequence. Output contains normalized patch pixels, not weights.
"""

import argparse
import json
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer
from transformers import AutoImageProcessor


def prepare(model, manifest, output):
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen3_5":
        raise ValueError("expected a wrapped Qwen3.5 checkpoint")
    sentinel = config["image_token_id"]
    merge = config["vision_config"].get("spatial_merge_size", 2)
    processor = AutoImageProcessor.from_pretrained(
        model, use_fast=False, local_files_only=True
    )
    tokenizer = None
    with manifest.open() as source, output.open("x") as target:
        try:
            for n, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                paths = row["images"]
                if ("text" in row) == ("tokens" in row):
                    raise ValueError(f"line {n}: supply exactly one of text or tokens")
                first = None
                if "prompt_bytes" in row and ("text" not in row or "loss_start" in row):
                    raise ValueError(f"line {n}: prompt_bytes requires text without loss_start")
                if "text" in row:
                    if tokenizer is None:
                        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
                        tokenizer.no_truncation()
                        tokenizer.no_padding()
                    encoded = tokenizer.encode(row["text"])
                    ids = encoded.ids
                    if "prompt_bytes" in row:
                        text = row["text"].encode()
                        boundary = row["prompt_bytes"]
                        if not 0 <= boundary < len(text):
                            raise ValueError(f"line {n}: invalid prompt length")
                        # Python tokenizer offsets count characters, not UTF-8 bytes.
                        offset = len(text[:boundary].decode())
                        first = next(
                            (i for i, (_, end) in enumerate(encoded.offsets) if end > offset), None
                        )
                        if first is None:
                            raise ValueError(f"line {n}: no completion tokens")
                else:
                    ids = row["tokens"]
                if not paths or ids.count(sentinel) != len(paths):
                    raise ValueError(
                        f"line {n}: expected one image placeholder per image path"
                    )
                tokens, patches = [], []
                for index, token in enumerate(ids):
                    if index == first:
                        row["loss_start"] = max(1, len(tokens))
                    if token != sentinel:
                        tokens.append(token)
                        continue
                    with Image.open(manifest.parent / paths[len(patches)]) as image:
                        features = processor(
                            images=image.convert("RGB"), return_tensors="np"
                        )
                    t, h, w = map(int, features["image_grid_thw"][0])
                    if t != 1 or h % merge or w % merge:
                        raise ValueError(f"line {n}: invalid image grid")
                    tokens.extend([sentinel] * ((h // merge) * (w // merge)))
                    patches.append(
                        {
                            "grid_thw": [t, h, w],
                            "pixel_values": features["pixel_values"].tolist(),
                        }
                    )
                record = {"tokens": tokens, "images": patches}
                for key in ("loss_start", "teacher_token_ids"):
                    if key in row:
                        record[key] = row[key]
                if "teacher_logits" in row:
                    if len(row["teacher_logits"]) != len(tokens) - 1:
                        raise ValueError(
                            f"line {n}: teacher logits must align with expanded token sequence"
                        )
                    record["teacher_logits"] = row["teacher_logits"]
                target.write(json.dumps(record, allow_nan=False) + "\n")
        except BaseException:
            output.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "manifest", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.model, args.manifest, args.output)
