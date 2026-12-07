# SPDX-License-Identifier: Apache-2.0
"""Print the recorded serving recipe with caller-supplied paths and devices."""

import argparse
import json
import shlex
from pathlib import Path


def command(recipe, model, adapters, devices, mode):
    env = dict(recipe["env"], ASCEND_RT_VISIBLE_DEVICES=devices)
    argv = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        recipe["served_model_name"],
        "--tensor-parallel-size",
        str(recipe["tp"]),
        "--data-parallel-size",
        str(recipe["dp"]),
        "--port",
        "38328",
    ]
    argv.extend(value.replace("ADAPTER_ROOT/", str(adapters) + "/") for value in recipe["extra_args"])
    if mode == "full":
        argv.remove("--enforce-eager")
        argv.extend(["--compilation-config", json.dumps(recipe["full_compilation_config"])])
    return env, argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--mode", choices=["eager", "full"], required=True)
    args = parser.parse_args()
    recipe = json.loads(Path(__file__).with_name("serving-recipe.json").read_text(encoding="utf-8"))
    env, argv = command(recipe, args.model, args.adapters.resolve(), args.devices, args.mode)
    for key, value in env.items():
        print("export " + key + "=" + shlex.quote(value))
    print(shlex.join(argv))


if __name__ == "__main__":
    main()
