# Vendored llama.cpp MMQ infrastructure

Files in this directory are vendored from llama.cpp (ggml-cuda), MIT licensed,
Copyright (c) The ggml authors. Source: https://github.com/ggml-org/llama.cpp
pinned checkout at D:/infer_research/repos/llama.cpp (b13032-class checkout,
CUDA 13.5 era). Local modifications: include paths flattened in
mmq-instance-q2_k.cu (template-instances/ layout collapsed to flat).

Purpose: int8 tensor-core (mma.sync) q2_K GEMM for wide expert batches in
prefill. dp4a kernels remain the decode/batch-1 path permanently; MMQ is only
for widths >= the measured crossover (batch 4-8, llama.cpp PR#26079 on sm_120).

Compile status: mmq-instance-q2_k.cu compiles standalone for sm_120 with
nvcc 13.5 + MSVC 2022, flags: -O3 -std=c++17 -arch=sm_120, single include path.
Validated in session 7 (see docs/mmq-port-design.md).
