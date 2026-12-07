# SPDX-License-Identifier: Apache-2.0
"""Generate fresh deterministic PEFT fixtures; historical tensor hashes are separate."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import regex as re

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
from safetensors.torch import save_file


def target(key):
    return re.split(r"\.lora_(?:embedding_)?[AB]", key)[0].removeprefix("base_model.model.")


def expand(entries):
    shapes = {}
    for item in entries:
        for layer in item["layers"] or [None]:
            for expert in item["experts"] or [None]:
                key = item["key_template"].replace("{layer}", str(layer)).replace("{expert}", str(expert))
                assert key not in shapes
                shapes[key] = item["shape"]
    return shapes


def generate(blueprint, output, model, seed):
    groups = {name: expand(items) for name, items in blueprint["groups"].items()}
    groups["full"] = {key: shape for entries in groups.values() for key, shape in entries.items()}
    for source, name, suffixes in (
        (
            "kda",
            "kda-packed",
            {"q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"},
        ),
        ("mla", "mla-fused-a", {"q_a_proj", "kv_a_proj_with_mqa"}),
    ):
        if source in groups:
            groups[name] = {
                key: shape for key, shape in groups[source].items() if target(key).rsplit(".", 1)[-1] in suffixes
            }
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "fresh-diagnostic",
        "seed": seed,
        "rank": 2,
        "alpha": 6,
        "groups": {},
    }
    for variant in ("a", "b", "zero"):
        for group, shapes in groups.items():
            tensors = {}
            for key, shape in sorted(shapes.items()):
                source_variant = "a" if variant == "zero" else variant
                digest = hashlib.sha256(f"{seed}:{source_variant}:{key}".encode()).digest()
                generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
                is_b = re.search(r"\.lora_(?:embedding_)?B", key) is not None
                tensors[key] = (
                    torch.zeros(shape, dtype=torch.float32)
                    if variant == "zero" and is_b
                    else torch.randn(shape, generator=generator, dtype=torch.float32) * (0.03 if is_b else 0.04)
                )
            folder = output / f"{group}-{variant}"
            folder.mkdir(exist_ok=True)
            config = {
                "base_model_name_or_path": model,
                "bias": "none",
                "fan_in_fan_out": False,
                "inference_mode": True,
                "lora_alpha": 6,
                "lora_dropout": 0.0,
                "peft_type": "LORA",
                "r": 2,
                "target_modules": sorted({target(key) for key in tensors}),
                "task_type": "CAUSAL_LM",
            }
            (folder / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            payload = folder / "adapter_model.safetensors"
            save_file(tensors, str(payload))
            manifest["groups"][folder.name] = {
                "tensors": len(tensors),
                "targets": len(config["target_modules"]),
                "payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
            }
    (output / "generated-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--blueprint",
        type=Path,
        default=Path(__file__).with_name("adapter-shapes.json"),
    )
    parser.add_argument("--seed", type=int, default=23427)
    args = parser.parse_args()
    manifest = generate(
        json.loads(args.blueprint.read_text(encoding="utf-8")),
        args.output,
        args.model,
        args.seed,
    )
    print(
        json.dumps(
            {
                "groups": len(manifest["groups"]),
                "kind": manifest["kind"],
                "seed": args.seed,
            }
        )
    )


if __name__ == "__main__":
    main()
