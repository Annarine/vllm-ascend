# SPDX-License-Identifier: Apache-2.0
"""Keep per-DP controls, cross-DP checks and graph acceptance distinguishable."""

import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.cwd()
BASE_URL = "http://127.0.0.1:38328"
BASE = "glm53-lora-complete-8layers"
ADAPTER_A = ROOT / "adapters/full-a"
ADAPTER_B = ROOT / "adapters/full-b"
TOL = 1e-3
SHORT = "Hello world"
LONG = "Summarize this sequence: " + "one two three four five six seven eight nine ten. " * 12


def request(path, data=None, dp=None):
    headers = {"Content-Type": "application/json"}
    if dp is not None:
        headers["X-data-parallel-rank"] = str(dp)
    req = urllib.request.Request(
        BASE_URL + path,
        data=None if data is None else json.dumps(data).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        raw = response.read().decode()
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return {"message": raw}


def run(label, dp_count):
    # Keep automatic routing, fixed-DP controls and adapter lifecycle checks
    # in one recorded sequence so restoration errors remain distinguishable.
    result = {
        "label": label,
        "dp_count": dp_count,
        "status": "running",
        "tolerance": TOL,
        "requests": [],
        "checks": [],
        "errors": [],
        "started": time.time(),
    }
    destination = ROOT / f"pinned_matrix_{label}.json"

    def save():
        destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    def complete(model, tag, dp=None, prompt=SHORT, tokens=8):
        (ROOT / "client-phase.txt").write_text(tag, encoding="utf-8")
        started = time.time()
        data = request(
            "/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": tokens,
                "temperature": 0,
                "seed": 23427,
                "logprobs": 20,
                "ignore_eos": True,
            },
            dp,
        )
        assert data["usage"]["completion_tokens"] == tokens
        assert all(math.isfinite(x) for x in data["choices"][0]["logprobs"]["token_logprobs"])
        item = {
            "tag": tag,
            "model": model,
            "dp": dp,
            "prompt": prompt,
            "response": data,
            "elapsed_seconds": time.time() - started,
        }
        result["requests"].append(item)
        save()
        print("REQUEST_OK", tag, flush=True)
        return item

    def check(name, a, b, group):
        x = a["response"]["choices"][0]["logprobs"]
        y = b["response"]["choices"][0]["logprobs"]
        same = x["tokens"] == y["tokens"]
        selected = max(abs(i - j) for i, j in zip(x["token_logprobs"], y["token_logprobs"]))
        first_common = set(x["top_logprobs"][0]) & set(y["top_logprobs"][0])
        first_error = max(
            (abs(x["top_logprobs"][0][k] - y["top_logprobs"][0][k]) for k in first_common),
            default=None,
        )
        record = {
            "name": name,
            "group": group,
            "passed": same and selected <= TOL,
            "same_tokens": same,
            "max_selected_logprob_diff": selected,
            "first_step_common_top20_error": first_error,
        }
        result["checks"].append(record)
        save()
        print("CHECK", json.dumps(record), flush=True)

    try:
        models = request("/v1/models")
        if any(m["id"] == "C" for m in models["data"]):
            request("/v1/unload_lora_adapter", {"lora_name": "C"})
        floating = [
            complete(model, f"auto-{i}-{model}") for i, model in enumerate([BASE, "zero", "A", BASE, "B", "A", "zero"])
        ]
        check("auto-zero", floating[0], floating[1], "unfixed-dp")
        check("auto-A-restore", floating[2], floating[5], "unfixed-dp")
        pinned = {}
        for dp in range(dp_count):
            items = [
                complete(model, f"dp{dp}-short-{i}-{model}", dp)
                for i, model in enumerate([BASE, "zero", "A", BASE, "B", "A", "zero"])
            ]
            for name, a, b in [
                ("zero", 0, 1),
                ("base-restore", 0, 3),
                ("A-restore", 2, 5),
                ("zero-restore", 1, 6),
            ]:
                check(f"dp{dp}-{name}", items[a], items[b], "within-dp")
            pinned[dp] = items
            for model in [BASE, "A", "B"]:
                complete(model, f"dp{dp}-long-{model}", dp, LONG)
        for dp in range(1, dp_count):
            for model, index in [(BASE, 0), ("zero", 1), ("A", 2), ("B", 4)]:
                check(
                    f"dp0-vs-dp{dp}-{model}",
                    pinned[0][index],
                    pinned[dp][index],
                    "cross-dp",
                )
        for index, pair in enumerate([[(0, "A"), (1, "B")], [(0, BASE), (1, "A")]]):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [
                    pool.submit(complete, model, f"mixed-{index}-dp{dp}-{model}", dp, SHORT, 12) for dp, model in pair
                ]
                for job in jobs:
                    job.result()
        reference_b = complete("B", "lifecycle-reference-B", 0)
        reference_a = complete("A", "lifecycle-reference-A", 0)
        request("/v1/load_lora_adapter", {"lora_name": "C", "lora_path": str(ADAPTER_B)})
        c = complete("C", "lifecycle-C", 0)
        check("C-matches-B", reference_b, c, "lifecycle")
        restored = complete("A", "lifecycle-A-after-C", 0)
        check("A-after-slot-reuse", reference_a, restored, "lifecycle")
        request("/v1/unload_lora_adapter", {"lora_name": "C"})
        request("/v1/load_lora_adapter", {"lora_name": "C", "lora_path": str(ADAPTER_B)})
        c = complete("C", "lifecycle-reloaded-C", 0)
        check("C-new-global-ID", reference_b, c, "lifecycle")
        request("/v1/unload_lora_adapter", {"lora_name": "C"})
        request("/v1/unload_lora_adapter", {"lora_name": "A"})
        b = complete(BASE, "lifecycle-base-after-unload", 0)
        check("base-after-unload", pinned[0][0], b, "lifecycle")
        request("/v1/load_lora_adapter", {"lora_name": "A", "lora_path": str(ADAPTER_A)})
        a = complete("A", "lifecycle-reloaded-A", 0)
        check("A-reloaded", reference_a, a, "lifecycle")
        result["status"] = "passed" if all(c["passed"] for c in result["checks"]) else "failed-numerical-controls"
    except Exception as exc:
        result["status"] = "failed-execution"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["finished"] = time.time()
        save()
        (ROOT / "client-phase.txt").write_text("client-finished", encoding="utf-8")
        print(
            "PINNED_MATRIX_FINISHED",
            label,
            result["status"],
            len(result["requests"]),
            flush=True,
        )
