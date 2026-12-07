# SPDX-License-Identifier: Apache-2.0
import argparse
import json
from pathlib import Path

from full_matrix import GROUPS, comparison

ROOT = Path.cwd()
TOL = 1e-3


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--eager-label", default="eager")
    parser.add_argument("--full-label", default="full")
    args = parser.parse_args()
    ROOT = args.root.resolve()
    result = {
        "status": "running",
        "tolerance": TOL,
        "groups": [],
        "long_groups": [],
        "pairs": [],
    }
    for group in GROUPS:
        a = json.loads((ROOT / f"pinned_matrix_{args.eager_label}-{group}.json").read_text(encoding="utf-8"))
        b = json.loads((ROOT / f"pinned_matrix_{args.full_label}-{group}.json").read_text(encoding="utf-8"))
        assert a["status"] == b["status"] == "passed", (group, a["status"], b["status"])
        left = {r["tag"]: r for r in a["requests"]}
        right = {r["tag"]: r for r in b["requests"]}
        assert left.keys() == right.keys(), group
        pairs = []
        for tag in sorted(left):
            c = comparison(left[tag], right[tag])
            pairs.append(
                {
                    "group": group,
                    "tag": tag,
                    **c,
                    "passed": c["same_tokens"] and c["max_selected_logprob_diff"] <= TOL,
                }
            )
        result["groups"].append(
            {
                "group": group,
                "pairs": len(pairs),
                "passed": sum(p["passed"] for p in pairs),
            }
        )
        result["pairs"].extend(pairs)
    for group in ["kda", "full", "indexer-key", "indexer-head", "indexer-query"]:
        a = json.loads((ROOT / f"long_matrix_{args.eager_label}-16k-{group}.json").read_text(encoding="utf-8"))
        b = json.loads((ROOT / f"long_matrix_{args.full_label}-16k-{group}.json").read_text(encoding="utf-8"))
        assert a["status"] == b["status"] == "passed", group
        assert a["prompt_sha256"] == b["prompt_sha256"] and len(a["requests"]) == len(b["requests"])
        pairs = []
        for i, (x, y) in enumerate(zip(a["requests"], b["requests"])):
            assert x["model"] == y["model"]
            c = comparison(x, y)
            pairs.append(
                {
                    "group": "16k-" + group,
                    "index": i,
                    "model": x["model"],
                    **c,
                    "passed": c["same_tokens"] and c["max_selected_logprob_diff"] <= TOL,
                }
            )
        result["long_groups"].append(
            {
                "group": group,
                "pairs": len(pairs),
                "passed": sum(p["passed"] for p in pairs),
            }
        )
        result["pairs"].extend(pairs)
    result["pair_count"] = len(result["pairs"])
    result["passed_pair_count"] = sum(p["passed"] for p in result["pairs"])
    result["max_selected_logprob_diff"] = max(p["max_selected_logprob_diff"] for p in result["pairs"])
    result["max_first_step_common_top20_error"] = max(
        p["first_step_common_top20_error"] for p in result["pairs"] if p["first_step_common_top20_error"] is not None
    )
    result["status"] = "passed" if result["pair_count"] == result["passed_pair_count"] else "failed"
    (ROOT / "eager-full-comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=2))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
