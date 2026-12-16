# OpenVINO ecosystem scan — corporate PR-shaped, thin by design

Scope: `openvinotoolkit/openvino` (13,872★; 3,600 fork records in DB — GitHub caps paging) + `openvinotoolkit/openvino.genai` upstream check. Strict-triage probe of 49 most-promising forks: 6 ahead, all small, mostly **Intel employees staging upstream PRs** (tkrupa-intel literally). Zero keyword matches on offload/MoE/SSD/NVMe across all 3,600 forks. Scan time ~45 minutes, closed early by cost-benefit.

## Why the ecosystem shape itself is the answer

OpenVINO forks are corporate-contributor shaped: fork → branch → PR → sync, default branches identical. The probe hit-rate and the employee-staging pattern say the remaining ~1,000 candidates would yield more of the same. Innovation happens upstream or nowhere — and upstream is a fit-in-memory production toolkit (CPU/iGPU/NPU), not a memory-tiering engine. openvino.genai (647★) confirms: continuous batching, speculative decoding (DFlash/EAGLE3/MTP transforms), KV compression — standard serving, no expert offload, no disk streaming. Fifth consecutive negative-space confirmation.

## The one relevant artifact: hybrid-core topology handling

`src/inference/src/dev/threading/cpu_streams_executor_internal.cpp` — OpenVINO is the authoritative Intel implementation of hybrid topology awareness: distinguishes `MAIN_CORE_PROC` (P) / `EFFICIENT_CORE_PROC` (E) / `LP_EFFICIENT_CORE_PROC` (LP-E — our 285HX has all three), with per-core-type stream binding and P-only/E-only modes. We do not need their machinery — the actionable rule for tensorhive's CPU lane is already simpler and evidence-backed (smolmaxxing + ort-genai): **pin the expert lane to P-cores at highest priority, measure whether E-cores add memory bandwidth without barrier stalls, treat LP-E as never**. If heterogeneous scheduling ever becomes subtle for us, this file is the reference implementation to study.

## Marginally useful upstream facts

- openvino.genai ships DFlash/EAGLE3/MTP *model-transform* support — evidence DFlash-style drafting is now mainstream infrastructure (fifth sighting), but no mechanism novelty
- GGUF utils exist upstream — format support only
- Their CPU plugin is the reference for Intel ISA dispatch (AVX-VNNI/AMX) — relevant only if we ever need AMX; the 285HX's AMX support is a question for the measurement phase, and OpenVINO is where AMX tile idioms would be mined

## Banked value

Low and proportionate: hybrid-topology pointer, negative-space confirmation #5. Nothing changes in the program.
