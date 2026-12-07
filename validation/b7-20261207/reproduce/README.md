# Reproduce the reduced GLM LoRA functional checks

This bundle supplies the recorded serving flags, diagnostic adapter shapes,
the 13-group request matrix and the eager/FULL comparator. It does not start
services automatically. The tested model had eight retained BF16 layers,
TP2/DP2/EP4, no MTP, CANN 9.3.0.P253, torch_npu 2.13.0.post1 and vLLM core
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.

## Sources and native prerequisites

The parent directory's `combined.patch` and `validation-summary.json` freeze
the original hardware-tested source. `reconciliation-20261207.json` separately
records the updated PR heads and their CPU evidence. Apply the parent
`reconciled-combined.patch` to its pinned main to reconstruct that CPU-tested
combination. These are different
revisions; CPU reconciliation does not replace hardware acceptance.

Build/install the matching Torch extension and the complete custom OPP assets;
linking only the top-level shared library can omit `aclnnHcPre` operator assets.
Use the matching CANN environment and preserve its `ASCEND_CUSTOM_OPP_PATH`.
GLM also needs the KDA Prepare PIPE_V fix documented in the parent directory.
The AlltoAllV-only PR does not include the B1-B3 residency or GLM/layout patches.

## Prepare diagnostic adapters

`adapter-shapes.json` expands to the exact tensor names and shapes in the
historical adapter mapping. The generator makes fresh deterministic rank-two,
alpha-six A/B/zero fixtures, plus full, KDA-packed and MLA-fused-A subsets.
The zero fixture has zero B factors. Full and subset fixtures share factors.

```bash
python generate_diagnostic_adapters.py --model "$MODEL" --output "$ADAPTER_ROOT"
```

The generator needs CPU PyTorch, safetensors and regex. Fresh fixtures are not
byte-identical to the historical fixtures and have their own SHA manifest.
They have not been rerun through a model service in this reconciliation.
To reproduce the historical tensor hashes, use the retained original adapters
instead. Neither fixture set establishes trained-adapter task accuracy.

## Run the two modes

Use the same eight-layer checkpoint, adapters, native operators and device plan
for both modes. The adapter path must be visible to the serving process.
The renderer only prints a command; execute it in the prepared serving
environment, then run the client in a second terminal.

```bash
python render_serve_command.py --model "$MODEL" --adapters "$ADAPTER_ROOT" \
  --devices "$DEVICES" --mode eager
python full_matrix.py eager --root "$RESULT_ROOT" --adapter-root "$ADAPTER_ROOT" \
  --base-url http://127.0.0.1:38328 --base-model glm53-lora-complete-8layers --long
```

Stop that service, render/start FULL with the same parameters, and run:

```bash
python render_serve_command.py --model "$MODEL" --adapters "$ADAPTER_ROOT" \
  --devices "$DEVICES" --mode full
python full_matrix.py full --root "$RESULT_ROOT" --adapter-root "$ADAPTER_ROOT" \
  --base-url http://127.0.0.1:38328 --base-model glm53-lora-complete-8layers --long
python compare_modes.py --root "$RESULT_ROOT" --eager-label eager --full-label full
```

The recipe retains the original target list, two resident LoRA slots, rank
limit eight, runtime load/unload, batch invariance and communication determinism.
FULL uses `FULL_DECODE_ONLY` with capture size one; prefill remains eager.
The matrix performs 513 requests per mode, including 19 inputs of 16000 tokens.
It checks zero/base, A/B restoration, cross-DP controls, mixed requests, slot
reuse and unload/reload. The comparator pairs all 513 responses and uses a
selected-token logprob tolerance of `1e-3` with identical returned tokens.

The published historical `eager-full-comparison.json` records all 513 pairs
passing with zero selected-token difference. The sibling `requests/` directory
contains all 36 numerical response records with request IDs and runtime metadata
removed; `source-manifest.json` records original and published file hashes.
Recompute their comparison without starting a service:

```bash
python compare_modes.py --root ../requests \
  --eager-label complete-eager-v3 --full-label complete-full-v2
```

The published comparator was
also rerun offline against those retained responses and rejected a deliberately
altered logprob. This is numerical consistency, not HF or dataset accuracy.
