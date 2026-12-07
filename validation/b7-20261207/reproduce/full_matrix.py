# SPDX-License-Identifier: Apache-2.0
"""Complete target groups using the retained per-DP acceptance protocol."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pinned_matrix as protocol

ROOT = Path.cwd()
ADAPTER_ROOT = ROOT / "adapters"
GROUPS = [
    "experts",
    "full",
    "kda",
    "kda-packed",
    "mla",
    "mla-fused-a",
    "dense-mlp",
    "shared-mlp",
    "embedding",
    "lm-head",
    "indexer-key",
    "indexer-head",
    "indexer-query",
]


def select_group(group):
    for name in ["C", "A", "B", "zero"]:
        models = {m["id"] for m in protocol.request("/v1/models")["data"]}
        if name in models:
            protocol.request("/v1/unload_lora_adapter", {"lora_name": name})
    protocol.ADAPTER_A = ADAPTER_ROOT / (group + "-a")
    protocol.ADAPTER_B = ADAPTER_ROOT / (group + "-b")
    for name, variant in [("A", "a"), ("B", "b"), ("zero", "zero")]:
        protocol.request(
            "/v1/load_lora_adapter",
            {
                "lora_name": name,
                "lora_path": str(ADAPTER_ROOT / (group + "-" + variant)),
            },
        )


def comparison(a, b):
    x = a["response"]["choices"][0]["logprobs"]
    y = b["response"]["choices"][0]["logprobs"]
    common = set(x["top_logprobs"][0]) & set(y["top_logprobs"][0])
    return {
        "same_tokens": x["tokens"] == y["tokens"],
        "max_selected_logprob_diff": max(abs(i - j) for i, j in zip(x["token_logprobs"], y["token_logprobs"])),
        "first_step_common_top20_error": max(
            (abs(x["top_logprobs"][0][k] - y["top_logprobs"][0][k]) for k in common),
            default=None,
        ),
        "first_step_common_tokens": len(common),
    }


def short_group(mode, group):
    select_group(group)
    label = mode + "-" + group
    protocol.run(label, 2)
    result = json.loads((ROOT / ("pinned_matrix_" + label + ".json")).read_text(encoding="utf-8"))
    by_tag = {r["tag"]: r for r in result["requests"]}
    effects = []
    for dp in [0, 1]:
        base = by_tag[f"dp{dp}-short-0-{protocol.BASE}"]
        for variant, index in [("A", 2), ("B", 4)]:
            effect = comparison(base, by_tag[f"dp{dp}-short-{index}-{variant}"])
            effects.append({"dp": dp, "adapter": variant, **effect})
    if not group.startswith("indexer-") and not all(
        not e["same_tokens"]
        or (e["first_step_common_top20_error"] is not None and e["first_step_common_top20_error"] > 1e-5)
        for e in effects
    ):
        result["status"] = "failed-no-lora-effect"
    result["nonzero_signals"] = effects
    (ROOT / ("pinned_matrix_" + label + ".json")).write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "group": group,
        "status": result["status"],
        "requests": len(result["requests"]),
        "checks": len(result["checks"]),
        "passed_checks": sum(c["passed"] for c in result["checks"]),
        "effects": effects,
    }


def long_group(mode, group, prompt):
    # Pool-sized inputs expose indexer key/head/query effects that short
    # requests can miss; retain each response before evaluating controls.
    select_group(group)
    label = mode + "-16k-" + group
    result = {
        "label": label,
        "group": group,
        "prompt_tokens": len(prompt),
        "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        "requests": [],
        "checks": [],
        "status": "running",
    }
    destination = ROOT / ("long_matrix_" + label + ".json")
    sequence = [protocol.BASE, "zero", "A", "B", "A"] if group.startswith("indexer-") else ["A", "A"]
    try:
        for index, model in enumerate(sequence):
            tag = f"{label}-{index}-{model}"
            (ROOT / "client-phase.txt").write_text(tag, encoding="utf-8")
            payload = {
                "model": model,
                "prompt": prompt,
                "max_tokens": 4,
                "temperature": 0,
                "seed": 23427,
                "logprobs": 20,
                "ignore_eos": True,
            }
            req = urllib.request.Request(
                protocol.BASE_URL + "/v1/completions",
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "X-data-parallel-rank": "0",
                },
            )
            started = time.time()
            with urllib.request.urlopen(req, timeout=900) as response:
                data = json.loads(response.read())
            assert data["usage"]["prompt_tokens"] == len(prompt)
            assert data["usage"]["completion_tokens"] == 4
            result["requests"].append(
                {
                    "tag": tag,
                    "model": model,
                    "dp": 0,
                    "response": data,
                    "elapsed_seconds": time.time() - started,
                }
            )
            destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print("LONG_OK", tag, flush=True)
        pairs = [("A-repeat", 2, 4), ("base-zero", 0, 1)] if group.startswith("indexer-") else [("A-repeat", 0, 1)]
        for name, first, second in pairs:
            c = comparison(result["requests"][first], result["requests"][second])
            result["checks"].append(
                {
                    "name": name,
                    **c,
                    "passed": c["same_tokens"] and c["max_selected_logprob_diff"] <= protocol.TOL,
                }
            )
        if group.startswith("indexer-"):
            result["nonzero_signals"] = [
                {
                    "adapter": v,
                    **comparison(result["requests"][0], result["requests"][i]),
                }
                for v, i in [("A", 2), ("B", 3)]
            ]
        nonzero_ok = not group.startswith("indexer-") or all(
            not e["same_tokens"]
            or (e["first_step_common_top20_error"] is not None and e["first_step_common_top20_error"] > 1e-5)
            for e in result["nonzero_signals"]
        )
        result["status"] = (
            "passed" if all(c["passed"] for c in result["checks"]) and nonzero_ok else "failed-numerical-controls"
        )
    except Exception as exc:
        result["status"] = "failed-execution"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "group": group,
        "status": result["status"],
        "requests": len(result["requests"]),
        "checks": result["checks"],
    }


def main():
    # A fresh process owns these client options; each target group retains
    # its own numerical controls and result file before advancing.
    global ROOT, ADAPTER_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--long-prompt", type=Path, default=Path(__file__).with_name("long-prompt.json"))
    args = parser.parse_args()
    ROOT = args.root.resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    ADAPTER_ROOT = args.adapter_root.resolve()
    protocol.ROOT = ROOT
    protocol.BASE = args.base_model
    protocol.BASE_URL = args.base_url.rstrip("/")
    (ROOT / ("options-" + args.label + ".json")).write_text(
        json.dumps(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "label": args.label,
        "status": "running",
        "short_groups": [],
        "long_groups": [],
        "started": time.time(),
    }
    path = ROOT / ("matrix_summary_" + args.label + ".json")
    if args.resume and path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["status"] = "running"
    try:
        for group in GROUPS:
            if args.resume and any(g["group"] == group and g["status"] == "passed" for g in summary["short_groups"]):
                continue
            item = short_group(args.label, group)
            summary["short_groups"].append(item)
            path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print("GROUP_DONE", json.dumps(item), flush=True)
            if item["status"] != "passed":
                summary["status"] = "failed-short-controls"
                return 2
        if args.long:
            prompt = json.loads(args.long_prompt.read_text(encoding="utf-8"))["token_ids"]
            for group in [
                "kda",
                "full",
                "indexer-key",
                "indexer-head",
                "indexer-query",
            ]:
                item = long_group(args.label, group, prompt)
                summary["long_groups"].append(item)
                path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print("LONG_GROUP_DONE", json.dumps(item), flush=True)
                if item["status"] != "passed":
                    summary["status"] = "failed-long-controls"
                    return 2
        summary["status"] = "passed"
        return 0
    except Exception as exc:
        summary["status"] = "failed-execution"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary["finished"] = time.time()
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (ROOT / "client-phase.txt").write_text("client-finished", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
