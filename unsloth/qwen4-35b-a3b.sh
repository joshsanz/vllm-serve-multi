#!/bin/bash
# Qwen4-35B-A3B — 35B total / 3B active MoE (256 experts, 8 routed + 1 shared),
# hybrid Gated DeltaNet + sparse attention, native 1,048,576-token context,
# plus a 20B n-gram "engram" table and a 2B multi-step MTP head.
# Per unsloth.ai/docs/models/qwen4 (updated 2026-12-08).
#
# UD-Q4_K_XL (36.2 GB: 24.7 GB + 11.5 GB shards; engram is IQ4_NL, MTP head Q5_K):
# page benchmarks it at 95.0% accuracy vs 95.3% BF16 (mean KLD 0.0375), and
# UD-Q6_K_XL / UD-Q8_K_XL don't score higher while costing 52-62 GB. Chosen to
# compare against the vLLM FP8 + MTP stack (vllm/qwen4-35b-a3b, ~60 GB).
# UD-Q8_K_XL (62.3 GB) is the quality-matched follow-up if wanted.
#
# MTP: every Qwen4 GGUF bundles the head, so unlike qwen38-flash-next.sh there
# is no sidecar to resolve and no --model-draft. Depth 2 is Unsloth's default
# and measured best on the page (accept ~0.68; depth 3/4 slower). vLLM used 3.
# n_max goes via env var because studio swallows --spec-draft-n-max on its own
# flag path (same workaround as the other scripts here).
#
# Engram: studio moves it to SSD/host automatically; --engram Q8_0 would swap in
# a higher-precision table (~6% lower KLD, +10 GB) — left off for the first run.
# Text-only (--no-mmproj); drop it to serve images/video (mmproj-BF16.gguf).
#
# -c 262144: well under the native 1M; the hybrid DeltaNet layers keep KV small.
# Sampling is the page's thinking-mode set. Non-thinking would be temp 0.7,
# top-p 0.8, presence-penalty 1.5 with reasoning off.
#
# Benchmarked at ~91 tok/s mean decode (accept ~59-67%) vs ~38 on the vLLM FP8
# stack; see ../vllm/MTP_BENCHMARKS.md.

set -euo pipefail

LLAMA_ARG_SPEC_DRAFT_N_MAX=2 unsloth run \
    --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
    --parallel 4 \
    --no-mmproj \
    -c 262144 \
    --cache-type-k f16 --cache-type-v f16 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
    --spec-type draft-mtp \
    -H 0.0.0.0 -p 8000
