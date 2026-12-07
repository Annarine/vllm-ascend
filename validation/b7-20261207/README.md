# B7 A3/BF16 functional validation snapshot

This branch records the complete source patch used for the 2026-12-07 GLM
functional validation. It is a validation artifact, not the standalone B7 PR
diff. Apply `combined.patch` to clean vLLM-Ascend
`6c6c551857ddd80f4ddd97126d03c4681cb275a3`; its SHA-256 is
`09c1a39129b8896230049d86b0dfbb903b25e2c7594c1a0cb09ed9c6fa60be14`.
The original validated combined checkout was
`91cf273e2c21f5949586e158908f8fda5659b2d9`.

## Complete combination

| Component | Role |
| --- | --- |
| Historical B7 prototype / current #24995 | Native device-count AlltoAllV and capacity layouts; the historical prototype also included B1-B3 runner prerequisites, which are excluded from the current isolated PR |
| #23475 | B1-B3 metadata, expert residency and communication correctness |
| #23380 | B6 Linear/fused-layout support |
| #23432 | B4 callable MLA/SFA projection references |
| #23381 | Phase-two absorbed KV-B prototype; its overlap with #23432 is included only once |
| #23080 | GLM model, vocabulary, expert and indexer targets |
| #23476 | Optional B8 base-only optimization, present in this source snapshot; not a correctness prerequisite |

Exact PR heads are in `validation-summary.json`. The combined source also
contains two nightly compatibility repairs: the indexer uses current upstream
LoRA wrapper/Punica state after removal of `has_active_lora`; KDA and MLA
core-derived fused projection subclasses are registered with the existing LoRA
wrappers instead of being skipped by OOT type matching. The standalone B7 PR
does not claim to deliver these separate GLM feature/layout changes.

GLM additionally needs the external KDA Prepare PIPE_V ordering fix from
[FLA-NPU #1410](https://github.com/flashserve/flash-linear-attention-npu/issues/1410)
and [#1415](https://github.com/flashserve/flash-linear-attention-npu/pull/1415).
The tested FLA package was `26.11.0.dev20261126+7b0b1b7`; its original Prepare
kernel lacked the barrier. The task container used rebuilt Prepare objects,
not an assumed fix inferred from the CANN version. `kda-pipe-v-sync.patch` and
the before/after file hashes document this dependency. This KDA overlay is not
needed by the independent Qwen3-MoE B7 fixture.

Rebuild the B7 Torch binding and custom OPP from matching sources using the
repository build instructions. A Python-only update cannot supply the new
native operator. The patch archive contains no model weights, adapter tensors
or prebuilt native binaries.

## Observed results

- A3; CANN 9.3.0.P253; torch 2.13.0+cpu / torch_npu 2.13.0.post1;
  vLLM core `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
- Real BF16 weights, eight retained layers, TP2 x DP2 / EP4. Six KDA layers,
  two MLA/DSA layers and five 288-expert MoE layers remain. No MTP.
- `max_loras=2`, `max_lora_rank=8`; diagnostic fixtures have rank 2 and alpha 6.
  Batch invariance, HCCL strict and LCCL determinism are enabled. Prefix caching
  is disabled. This is the tested configuration, not a claim about defaults.
- 824 CPU tests passed. Native module tests: 55 passed and four A5-only FP8
  cases skipped. Two B8-related native multi-NPU regressions also passed.
- Thirteen target groups, including isolated KDA packed and MLA fused-A
  targets. Each of four workers contains 59 wrapped targets; all eight newly
  covered fused modules execute with active adapters.
- Eager and FULL each passed 513 requests / 255 numerical controls, covering
  A/B/base/zero, cross-DP requests, slot reuse, unload/reload and 16000-token
  prompts. The 513 paired responses have identical returned token sequences
  and zero maximum selected-token logprob difference.
- Each EP rank captured two FULL graphs (base and LoRA buckets) and recorded
  4116 replays. The upstream `num_active_loras=3` capture marker does not mean
  three active adapters; the deployment limit remains two.
- KDA Prepare: 64 repeats; forward: 128 iterations x four streams = 512 calls.
  Each replay produced one output variant and preserved its inputs.

This is functional/numerical-consistency evidence for the combined source,
not standalone B7-PR model acceptance and not HF/dataset accuracy. The
standalone B7 transport and Qwen fixture have their own tests in the PR.
A5, quantized FULL, the original 45-layer model on this combined revision,
HF/full-vocabulary alignment and production performance remain unaccepted.
B8 timing was excluded at the user's request. Optional profiling export
failed in CANN and is not counted as operator-profile acceptance.

The raw evidence bundle is retained with SHA-256
`b71d6c546f5bcb10ce1e0749500446fc1121e27b990fc96d22f7b4619545061b`.
All test services were stopped after validation.

## Reconciled PR delivery (2026-12-07)

`reconciliation-20261207.json` records the published PR heads separately from
this original hardware snapshot. Missing local fixes have been returned to

[#23080](https://github.com/vllm-project/vllm-ascend/pull/23080) (indexer), #23380 (fused wrapper selection), #23475 (expert IDs), #23476

(the same correctness prerequisite) and #23381 (MLA initializer compatibility).

[#23432](https://github.com/vllm-project/vllm-ascend/pull/23432) required no additional local functional change. Its reference scope was

preserved. #24995 remains AlltoAllV-only at its separately recorded head.

The updated individual CPU suites passed 96, 354, 67, 125 and 415 cases; the GLM
feature suite passed 166 in the prerequisite combination, and the combined
suite passed 828. All had zero failures, errors and skips. The JSON manifest
maps each count to its source head, exact pytest arguments and sanitized JUnit
file under `cpu-20261207/`. These counts overlap and must not be added together.

Apply `reconciled-combined.patch` to the pinned main in the reconciliation
manifest to reconstruct the CPU-tested combination. The original
`combined.patch` and its SHA remain the historical NPU-tested source. No new
NPU or performance run is claimed for the updated PR heads.

The [reproduction entry](reproduce/README.md) supplies the full serving recipe,
adapter-shape generator, per-DP matrix and eager/FULL comparator. All 36 final
numerical response records are under `requests/`; their 513 pair comparisons
can be recomputed offline. Earlier assertion-attempt artifacts are excluded.
