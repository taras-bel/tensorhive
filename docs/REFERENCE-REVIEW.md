# Сравнение эталонных движков с TensorHive

Разбор исходного кода 11 референсов и честное сравнение с нашей реализацией.
Для каждого репозитория: как устроено у них (с файлами и механизмами), что
лучше, чем у нас, и почему мы отстаём или не отстаём.

Машина: RTX 5090 Laptop 24 GB, Core Ultra 9 285HX, 64 GB RAM, NVMe.
Наша реализация: TensorHive (этот репозиторий).
Референсы: shallow-клоны upstream-репозиториев
(llama.cpp, ik_llama.cpp, TensorRT-LLM, TokenSpeed, SGLang, mistral.rs,
ExLlamaV2, text-embeddings-inference, AirLLM, KTransformers, LLMLingua).

Оглавление:
1. [llama.cpp](#1-llamacpp)
2. [ik_llama.cpp](#2-ik_llamacpp)
3. [TensorRT-LLM](#3-tensorrt-llm)
4. [TokenSpeed](#4-tokenspeed)
5. [SGLang](#5-sglang)
6. [mistral.rs](#6-mistralrs)
7. [ExLlamaV2](#7-exllamav2)
8. [text-embeddings-inference](#8-text-embeddings-inference)
9. [AirLLM](#9-airllm)
10. [KTransformers](#10-ktransformers)
11. [LLMLingua](#11-llmlingua)
12. [Сводка](#12-сводка-почему-мы-отстаём-по-скорости)

---

## 1. llama.cpp

`ggml-org/llama.cpp`, C/C++.

### Как устроено

Ядро - библиотека тензоров **ggml** плюс слой моделей `src/`. 20+ бэкендов
(`ggml/src/ggml-cuda`, `ggml-vulkan`, `ggml-metal`, `ggml-cpu`, `ggml-sycl`,
`ggml-hip`, `ggml-opencl`, ...): один и тот же граф выполняется на любом.

**Загрузка и mmap** (`src/llama-mmap.cpp`): `mmap` с `MAP_POPULATE`, когда нет
ленивых диапазонов (L720-723), `posix_madvise(WILLNEED)` для нужных диапазонов
(L743), `POSIX_MADV_RANDOM` для остального (L750), поддержка `mlock`.

**Построение графа** (`src/llama-graph.cpp`): `build_moe_ffn` (L2376) собирает
MoE-слой как тензорный граф: router matmul → softmax/sigmoid gating → top-k →
ids экспертов → `ggml_mul_mat_id` (или `mul_mat_id_ext` со slots для экспертов
из MoE-кэша, L2001) → взвешенная сумма. Логика - операции ggml, которые
исполняет бэкенд.

**MoE-кэш** (`src/llama-moe-cache.cpp`): CRF (combined recency/frequency) с
half-life **128 токенов** (L52), эксперты раскладываются по **8 классам**
`floor(log2(CRF))`, каждый класс - свой LRU-список (L50-52); после
`n_decay = 8192` токенов без использования CRF обнуляется (L53). `plan()`
заранее считает минимальный CRF каждого класса, чтобы устройство выбирало
жертв с теми же округлениями `exp2/log2`, что и хост (L162-185) - план
вытеснения согласован между CPU и GPU.

**KV-кэш** (`src/llama-kv-cache*.cpp`): ячейки (`cells`), несколько потоков
последовательностей (`seq_to_stream`), общие ячейки между
последовательностями, варианты под sliding-window (`iswa`), DSA, MSA, DeepSeek
V4; квантованные K/V.

**CUDA-ядра** (`ggml/src/ggml-cuda/`):
- `mmvq.cu` - GEMV (декод): шаблоны по `type, ncols_dst, has_fusion`, геометрия
  `calc_nwarps`/`calc_rows_per_block` под архитектуру, до 8 токенов на блок;
  `get_int_b2` - 16-битные загрузки весов (блоки выровнены по 2 байта).
- `mmq.cu`/`mmq.cuh` - квантованный **GEMM** для префилла: int8 tensor-core
  MMA (`mma.sync m16n8k32 s8`), тайлы из `mmq-config-*.cuh` на каждую
  архитектуру, `stream-k` для балансировки.
- `fattn-vec.cuh`, `fattn-tile.cu`, `fattn-mma-f16.cuh` - flash-attention:
  векторный, tile и tensor-core варианты; `fattn.cu` выбирает по форме.
- `topk-moe.cu` - fused routing: warp-local softmax/sigmoid/sqrt_softplus,
  group-mask (group-limited routing как у DeepSeek), top-k.
- CUDA graphs в `ggml-cuda.cu` (L3209+), включая thread-block clusters.

**CPU** (`ggml/src/ggml-cpu/`): `repack.cpp` - перемеженные форматы
(`block_q4_0x4` и т.п.) под AVX2/NEON/AVX512-ядра, собственный пул потоков.

**Прочее**: спекулятивный декод (`common/speculative.cpp`), сервер с
непрерывным батчингом (`tools/server/server-context.cpp`, слоты - автомат
`SLOT_STATE_*`), грамматики, 100+ архитектур моделей.

### Что у них лучше, чем у нас

1. **Flash-attention для prefill** (`fattn-mma-f16.cuh`): у нас attention -
   блок на пару (токен, head) с полным проходом O(pos).
2. **Квантованный GEMM на int8 tensor cores** (`mmq.cuh`): 4-битные веса ×
   8-битные активации через `mma.sync s8`; мы де-квантизуем веса в f16 и
   считаем HMMA - у них 4 бита трафика и int8-пропускная способность.
3. **Fused MoE routing на GPU** (`topk-moe.cu`): у нас routing - CPU-код
   (`engine.rs`, `moe_ffn_batch`).
4. **MoE-кэш с классами CRF и согласованным планом** (`llama-moe-cache.cpp`):
   у нас `tier.rs` - плоский HashMap, half-life 512, без плана.
5. **KV-кэш с потоками, общими ячейками, sliding-window**
   (`llama-kv-cache-iswa.cpp` и др.): у нас непрерывные буферы на слой, один
   поток, без переиспользования префиксов.
6. **CUDA graphs с кластерами** (`ggml-cuda.cu`): у нас ~196 запусков на токен.
7. **CPU-переупаковка весов** (`repack.cpp`): у нас CPU читает GGML-раскладку
   как есть.
8. **Сервер с непрерывным батчингом** (`tools/server`): у нас пул независимых
   движков.

### Почему мы отстаём

Единственный референс, с которым мы сравнимы напрямую (тот же GGUF, та же
машина). Decode 48-50 tok/s против 85-97, prefill 471-583 против ~3240.
Причина послойная: tensor-core GEMM с 4-битными весами, flash-attention,
fused routing, CUDA graphs, непрерывный батчинг - у нас ничего из этого нет в
полном виде.

### Где мы лучше

- **SSD-тир экспертов**: `tier.rs` держит холодные эксперты на диске с
  madvise/PrefetchVirtualMemory, предиктором и асинхронным воркером. В
  upstream есть `--n-cpu-moe`/override-tensor и MoE-кэш, но полноценного
  SSD-тира нет.
- Rust, один бинарник, без зависимости от ggml-экосистемы.

---

## 2. ik_llama.cpp

`ikawrakow/ik_llama.cpp`, C/C++.

### Как устроено

Форк llama.cpp с фокусом на CPU-производительность и новые типы квантизации
(IQK): AVX-512-переупаковка, trellis и ternary-типы, MLA и FlashMLA на CPU и
CUDA, MTP/DFlash/self-speculation, tensor parallel, graph-parallel multi-GPU.
Отдельные заголовки под MoE-кэш: `src/llama-moe-cache-policy.h`,
`src/llama-moe-cache-share.h`, `src/llama-expert-io.h`, `src/llama-reload.cpp`
(on-demand перезагрузка тензоров).

Их README прямо про нас: `-rtr` (repack to row-interleaved) для тензоров в RAM
означает, что у k-квантов (Q2_K..Q6_K) нет CUDA-реализации
row-interleaved-формата, и умножение всегда уходит на CPU - даже когда GPU был
бы лучше. Переупаковка под CPU может ухудшить префилл.

### Что у них лучше, чем у нас

1. **MoE-кэш с вынесенной политикой и разделяемым доступом** - у нас политика
   зашита в `tier.rs`.
2. **On-demand перезагрузка тензоров** (`llama-reload.cpp`,
   `llama-expert-io.h`): эксперты можно выгрузить и подгрузить без перезапуска;
   у нас эксперты только в кэше, без явного reload-API.
3. **CPU-ориентированные типы и переупаковка IQK** - у нас один набор
   GGML-типов и простая AVX2-распаковка в `quant.rs`.

### Где мы лучше

- Rust-движок с собственным CUDA- и CPU-путём, без наследия ggml.
- dp4a-путь для Q4_K/Q6_K/Q8_0 на GPU и батченный prefill.

---

## 3. TensorRT-LLM

`NVIDIA/TensorRT-LLM`, C++/CUDA/Python.

### Как устроено

Промышленный стек: ядра CUTLASS/CUDA, plugins, executor, batch manager,
paged KV, multi-GPU.

**Fused MoE routing.** `cpp/tensorrt_llm/kernels/moe/routing/customMoeRoutingKernels.cu`:
один warp на токен, top-k через warp-reduce (`reduce_topk::reduceTopK`),
шаблоны по `MaxNumExperts`/`MaxNumTopExperts`, softmax до или после top-k,
размер блока по числу экспертов ради occupancy (`pickBlockSize`),
`__launch_bounds__`, `cudaLaunchKernelEx`.

**Grouped GEMM для экспертов.** `kernels/moe/cutlass/moe_gemm_kernels_*.cu` -
инстанс на каждую комбинацию активации и веса (bf16/fp16/fp8/fp4/uint4/uint8);
все эксперты батча - одним запуском.

**Weight-only GEMM (W4A16).** `kernels/cutlass_kernels/fpA_intB_gemm/`:
int4-веса де-квантизуются в shared memory и множатся tensor cores как f16 MMA
(CUTLASS MixedGemm), TMA на SM90 (`fpA_intB_gemm_template_sm90.h`), отдельный
путь SM100, split-K, per-arch dispatch.

**Attention.** `kernels/flashMLA` (MLA prefill/decode, fp8 KV, sm90),
`kernels/contextFusedMultiHeadAttention` (FMHA prefill),
`kernels/decoderMaskedMultiheadAttention` (decode по paged KV).

**Paged KV и in-flight batching.** `runtime/kvCacheManagerV2Utils.h`,
`batch_manager/scheduledBlocksManager.h`, `executor/dynamicBatchConfig.cpp`;
KV можно передавать между инстансами (`executor/cache_transmission`).

**CUDA graphs.** `kernels/cuda_graph_grouped_gemm.cu` + захват графа в executor.

**Marlin, userbuffers, allreduce, Eagle/speculative decoding** - в том же дереве.

### Что у них лучше, чем у нас

1. **Всё на GPU и слито.** У нас MoE-routing на CPU (`engine.rs`,
   `moe_ffn`/`moe_ffn_batch`), эксперты - CPU-стеком rayon. У них routing -
   warp-ядро, FFN экспертов - grouped GEMM.
2. **4-битные веса на tensor cores** (W4A16 CUTLASS/TMA) против наших dp4a/f16.
3. **Paged KV + continuous batching** против наших непрерывных KV-буферов и
   пула независимых `Engine` (`main.rs`).
4. **CUDA graphs** против ~196 запусков и одного sync на токен.
5. **Flash-attention/MLA** против нашего простого attention-кубика.

### Почему мы отстаём

Декод упирается в число запусков и отсутствие слияния: каждый matvec -
запуск, каждый эксперт - CPU-задача. Разница архитектурная.

### Где мы лучше

- Умеем **не влезать в VRAM/RAM**: эксперты на SSD с CRF-кэшем, предиктором,
  асинхронным prefetch. TensorRT-LLM рассчитан на датацентровый GPU с полным
  KV в HBM; на 24 GB с 80-гигабайтной моделью не поедет.
- Один GGUF-файл, Rust без Python в рантайме.

---

## 4. TokenSpeed

`lightseekorg/tokenspeed`, C++/CUDA/Python/Rust.

### Как устроено

Движок для agentic-нагрузок: control plane и execution plane разделены.

**Scheduler/FSM** (`tokenspeed-scheduler/csrc`): жизненный цикл запросов и
владелец KV-кэша - конечный автомат; Rust-крейты (`crates/ts-control`,
`ts-wire`, `ts-grammar`, `ts-metrics`) - точка входа по msgpack, без Python на
пути запроса.

**Многоуровневый KV-кэш с GPUDirect Storage** (`csrc/cache/coordinator/`):
- `gds_planner.cpp`, `gds_tiered.cpp`, `gds_rank_worker.cpp` - чтение KV
  напрямую с NVMe в VRAM через GDS;
- `host_cache.cpp`, `host_segments.cpp`, `disk_cache.cpp` - Device → Host → Disk
  с демоцией;
- `cache_evictor.cpp`, `eviction_policy.h`, `planned_eviction.h` - план
  вытеснения как транзакция: сначала освобождается host-ёмкость, потом device,
  с watermark'ами, demotion, retention-rejection и статистикой
  (`GdsEvictionStats`);
- `prefix_prober.cpp`, `admission_history.cpp`, `cache_admission.cpp` -
  prefix caching и допуск по истории;
- в `eviction_policy.h` даже стоимостная модель prefill `linear + quadratic`
  от длины для решения, что дешевле сохранить.

**Kernels** (`tokenspeed-kernel`, `tokenspeed-mla`): реестр ядер с публичным
API, MLA, обёртки над flashinfer/marlin/deepgemm/cuBLASLt fp4, Eagle
(`eagle4_candidate.cu`, `eagle_harness_*`), dsv3 router GEMM, fp4 GEMM.

### Что у них лучше, чем у нас

1. **KV-кэш как многоуровневая система с GDS**: у нас эксперты ходят через
   mmap + madvise (`gguf.rs`), у них NVMe→VRAM напрямую через GDS. Для
   SSD-тира принципиально быстрее.
2. **План вытеснения с watermark'ами и демоцией** Device→Host→Disk - у нас
   `tier.rs` с одним RAM-бюджетом и CRF.
3. **Prefix caching** - у нас нет переиспользования KV между запросами.
4. **Стоимостная модель prefill** для решений о сохранении.
5. **CUDA-сторона**: MLA, fp4 через cuBLASLt, Eagle.

### Где мы лучше

- Работаем целиком на 24 GB + 64 GB и умеем отдавать экспертов из RAM/SSD с
  предиктором маршрутов - TokenSpeed рассчитан на датацентровые GPU.
- GGUF на входе без конверсии.

---

## 5. SGLang

`sgl-project/sglang`, Python + CUDA + Rust.

### Как устроено

`python/sglang/srt` - рантайм сервера. Ключевые подсистемы:

**RadixAttention.** Prefix caching через radix tree над последовательностями
токенов: `srt/mem_cache/rust_tree_core` (ядро дерева на Rust с Python-адаптером
`adapter.py`/`extension.py`). KV-страницы переиспользуются между запросами с
общим префиксом - это главная архитектурная идея SGLang.

**Paged KV-аллокатор** (`srt/mem_cache/allocator/base.py`): `page_size`
(L73-80), расчёт ёмкости по страницам (L330), гибридный кэш
(`mem_cache/hybrid_cache`), host-пул (`pool_host`), engram и sparsity.

**Планировщик**: непрерывный батчинг с overlap (GPU-шаг предыдущего батча
перекрывается с планированием следующего), `batch_overlap/`.

**CUDA graph runner** в `model_executor` (захват и replay декода с padding).

**MoE**: fused MoE-ядра (sgl-kernel), expert parallelism, `eplb`
(expert-parallel load balancer), `elastic_ep` (упругое число экспертов).

**Прочее**: спекулятивный декод (EAGLE), грамматики, PD-дизагрегация
(prefill/decode на разные инстансы, `disaggregation/`), checkpoint engine.

### Что у них лучше, чем у нас

1. **Radix prefix cache**: повторный префикс не пересчитывается - у нас
   каждый запрос считает промпт с нуля.
2. **Paged KV с гибридным host-пулом** против наших непрерывных буферов.
3. **Overlap планировщика и GPU** против синхронного покадрового цикла.
4. **Fused MoE + expert load balancing** против CPU-routing и rayon-экспертов.
5. **CUDA graphs** против ~196 запусков.
6. **PD-дизагрегация**: prefill и decode масштабируются раздельно.

### Где мы лучше

- Мы работаем на одной 24 GB карте с SSD-тайром экспертов; SGLang -
  датацентровый, на много GPU с полным KV в HBM.
- У нас Rust-ядро движка; у них Rust только в radix tree.

---

## 6. mistral.rs

`EricLBuehler/mistral.rs`, Rust.

### Как устроено

Rust-воркспейс: `mistralrs-core` плюс `mistralrs-quant`, `mistralrs-flash-attn`,
`mistralrs-server`, `mistralrs-mcp`, `mistralrs-macros`, ...

**Paged attention** (`mistralrs-core/src/paged_attention/`): `block_pool.rs`
(аллокатор блоков с метриками удержанных префиксов), `block_hash.rs` -
content-addressable хеширование блоков цепочкой (parent hash + токены +
дополнительные ключи), как в vLLM v1, для автоматического переиспользования
префикса; `kv_cache_manager.rs`, `plan.rs`, `scheduler.rs`, `scales.rs`.

**CUDA graphs**: `pipeline/cuda_graph` + `cuda_graph_budget.rs`.

**MoE**: `mistralrs-core/src/moe/` (experts, grouped fp8, cutlass,
weighted reduce) и CUDA-ядра `cuda/moe_gemm.cu`, `moe_gemm_wmma.cu`,
`moe_gemv.cu`, `radix_topk.cuh`, `sort.cu`, `speculative_rejection.cu`.

**Attention**: `attention/` с MLA, GDN, flashinfer, metal, flash-attn.

**Квантование** (`mistralrs-quant`): gptq, hqq, fp8, gguf, cublaslt, cutile,
bitsandbytes, moe-ядра.

### Что у них лучше, чем у нас

1. **Paged KV + prefix caching** (block_hash) - у нас нет ни того, ни другого.
2. **CUDA graphs** - у нас нет.
3. **MoE на GPU** (grouped GEMM, WMMA GEMV, radix top-k) - у нас CPU.
4. **Flash-attention** (`mistralrs-flash-attn`) - у нас простой kernel.
5. **Широта квантизаций и архитектур** - у нас GGUF и несколько типов.
6. **Полноценный сервер с MCP** - у нас минимальный axum-сервер.

### Где мы лучше

- **Тайринг экспертов на RAM/SSD с CRF, предиктором и prefetch** - у
  mistral.rs есть offload/device_map, но не такой динамический кэш экспертов.
- Мы специализированы на GGUF без конверсии весов.

---

## 7. ExLlamaV2

`turboderp-org/exllamav2`, Python + CUDA-расширение.

### Как устроено

Питон-движок генерации с собственным CUDA-расширением `exllamav2_ext`
(в клоне это git-сабмодуль, поэтому исходники ядер не выкачаны; дизайн виден
по Python-слою).

**EXL2-квантизация**: смешанная точность по слоям/структурам - распределение
битов подгоняется под целевой размер модели, а не единый тип на всё.
`linear.py`, `qmatrix.py` - матрицы с разной разрядностью.

**Paged KV-кэш** (`cache.py`): `page_size`, `block_table`, `get_kv_state`/
`store_kv_state` с page/block-table API (L159-174), `copy_states` между
страницами (L180-215), `roll_left` для сдвига окна. Это чистая реализация
идеи страничного кэша на Python.

**Динамический батчинг и спекулятивный декод** в `generator/`, MoE MLP в
`moe_mlp.py`, параллельный декодер (`parallel_decoder.py`), много LoRA.

### Что у них лучше, чем у нас

1. **Смешанная разрядность EXL2** под целевой размер - у нас один тип
   квантизации на тензор из GGUF.
2. **Paged KV-кэш с явным page/block-table API** - у нас непрерывные буферы.
3. **Сильно оптимизированные consumer-GPU GEMV** (Q4/Q6/Q8) - их ядра
   исторически одни из лучших на 3090/4090.
4. **Много LoRA и параллельный декодер**.

### Где мы лучше

- Rust и один бинарник против Python-рантайма.
- SSD/RAM-тайринг экспертов, GGUF-совместимость.

---

## 8. text-embeddings-inference

`huggingface/text-embeddings-inference`, Rust.

### Как устроено

Воркспейс из трёх слоёв: `router` (HTTP/gRPC на axum), `core` (очередь,
батчинг, токенизация), `backends` (candle, ort, python, grpc-client к
TensorRT-LLM).

**Очередь и непрерывный батчинг** (`core/src/queue.rs`):
- очередь - фоновый блокирующий поток с `mpsc`, интерфейс `Queue::append` /
  `Queue::next_batch`;
- при сборке батча учитываются `max_batch_tokens` и `max_batch_requests`,
  отключившиеся клиенты выбрасываются (`entry.metadata.response_tx.is_closed()`),
  метрики очереди и гистограммы размера батча;
- `cu_seq_lengths` - префиксные суммы длин для ragged-батча.

**Infer и конвейер** (`core/src/infer.rs`):
- `batching_task` тянет батчи из очереди и кладёт в канал `mpsc::channel(1)` -
  ёмкость 1 позволяет **префетчить ровно один батч**;
- `backend_task` выполняет батч и раздаёт ответы по `oneshot`;
- `limit_concurrent_requests` через `Semaphore`;
- токенизация - отдельная задача, чтобы не блокировать inference.

**Бэкенды**: `backends/candle` с flash-attention v1/v2/v3 (`flash_attn.rs`),
`ort`, `python`, `grpc-client`. Prometheus-метрики, `/health`
(`router/src/http/server.rs`), скачивание моделей (`core/src/download.rs`).

### Что у них лучше, чем у нас

1. **Батчинг между запросами**: у нас `serve` (`main.rs:855`) выдаёт запросу
   целый движок из пула `--parallel`. У них - общая очередь и батч по бюджету
   токенов.
2. **Отмена запроса клиентом**: у нас при разрыве соединения генерация идёт до
   конца.
3. **Метрики** (`/metrics`): у нас нет.
4. **Разделение слоёв** router/core/backends и gRPC к внешнему движку.
5. **Flash-attention** в candle-бэкенде.

### Где мы лучше

- TEI - про эмбеддинги: нет декода, KV-кэша, сэмплинга, спекулятивного
  декодинга. Наш `Engine` делает полный цикл генерации.
- У нас квантованные GGUF-веса и CUDA-ядра под них.

---

## 9. AirLLM

`lyogavin/airllm`, Python.

### Как устроено

`air_llm/airllm/airllm_base.py` - движок поверх transformers.

**Послойная нарезка чекпоинта на диск.** `utils.find_or_create_local_splitted_path`
режет safetensors на отдельные файлы по слоям: слой читается последовательно.

**Хуки на слоях с prefetch.** `_pre_hook` (airllm_base.py:897) берёт готовый
future или грузит слой, переносит на GPU, затем отправляет в
`ThreadPoolExecutor(max_workers=1)` загрузку **следующего** слоя. `_post_hook`
возвращает слой в `meta` и освобождает память.

**Pinned memory с ограничителем.** `load_layer_to_cpu` (airllm_base.py:438):
`pin_memory()` только если слой меньше `max_pinned_layer_bytes`. Комментарий:
pinned-память нельзя выгрузить в swap, а слой frontier-MoE ~17 GB; два слоя в
полёте заблокировали бы ~34 GB RAM ради ускорения, которое меньше времени
чтения с диска.

**Экспертный стриминг** (`_expert_streaming`): эксперты исключаются из
послойной загрузки, у них свой жизненный цикл.

**Прочее**: блочная квантизация при загрузке (~3x по README), MLX-бэкенд,
LoRA поверх потоковых весов (`lora_linear.py`), `cpu_resident` параметры.

### Что у них лучше, чем у нас

1. **Pinned host memory для H2D** (проверено: у нас в `tier.rs`/`gguf.rs`/
   `model.rs` только madvise/PrefetchVirtualMemory, pinned нет).
2. **Явный жизненный цикл GPU-памяти** (`meta` + post-hook) против нашего
   `Arc`/`Drop`.
3. **Широта HF-архитектур** через подклассы.
4. **LoRA поверх потоковых весов**.

### Где мы лучше

- Квантованный домен от диска до ядра: AirLLM разворачивает слой в f32/f16 и
  считает в PyTorch; у нас `QuantMatrix` + свои CUDA-ядра.
- Гранулярность эксперта: CRF, предиктор маршрутов, асинхронный prefetch,
  `begin_batch/end_batch`.
- Нет дубликации чекпоинта на диске (mmap оригинального GGUF).
- Rust без GIL.

### Почему мы отстаём по скорости (или нет)

От AirLLM не отстаём: они ограничены Python/PyTorch и перекладыванием слоя на
каждом шаге. Из AirLLM стоит забрать pinned memory под H2D и per-layer файлы
для последовательного I/O экспертов на SSD.

---

## 10. KTransformers

`kvcache-ai/ktransformers`, C++/Python.

### Как устроено

Гетерогенный движок: attention и плотные части на GPU, эксперты MoE - на CPU.
Архитектурно ближе всего к нам.

**kt-kernel** (`kt-kernel/`):
- `cpu_backend/`: `worker_pool.cpp`, `task_queue.cpp`, `shared_mem_buffer.cpp`,
  `cpuinfer.h` - пул CPU-воркеров с очередью задач и разделяемой памятью:
  экспертная работа уходит задачами, а не rayon-задачами;
- `operators/`: `amx/`, `avx2/`, `arm/`, `llamafile/`, `moe_kernel/`,
  `kvcache/`, `rms-norm.hpp`, `rope.hpp`, `mla-tp.hpp`, `moe-tp.hpp`.
  AMX-ядра - `TDPBSSD` (int8) и `TDPBF16PS` (bf16) на tile-регистрах
  (`doc/en/AMX.md`), для Sapphire Rapids+.

**Планировщики**: `balance-serve` (`doc/en/balance-serve.md`), инъекция слоёв
(`deepseek-v2-injection.md`), NUMA-осведомлённость.

### Что у них лучше, чем у нас

1. **Специализированные CPU-ядра для экспертов** (AMX/AVX-512): у нас
   `QuantMatrix::matvec` - обычные циклы с rayon и AVX2-дотом (`quant.rs`).
2. **Пул воркеров с очередью задач и shared-memory буфером**: у нас
   `get_or_load` + rayon внутри одного вызова, долгоживущей очереди нет.
3. **NUMA-осведомлённость**.
4. **TP между CPU-экспертами и GPU-attention** (`moe-tp.hpp`, `mla-tp.hpp`).

### Где мы лучше

- Единый Rust-движок с GGUF и собственными CUDA-ядрами; у них гибрид
  Python/C++ с PyTorch на хосте.
- SSD-тир с CRF-кэшем и предиктором маршрутов.

---

## 11. LLMLingua

`microsoft/LLMLingua`, Python.

### Как устроено

Компрессор промптов, главный файл `llmlingua/prompt_compressor.py` (2488 строк).

**LLMLingua / LongLLMLingua** (`PromptCompressor.compress_prompt`):
- трёхуровневая фильтрация: контекстный уровень, уровень предложений, токенный;
- **бюджет-контроллер** `rate`/`target_token`/`context_budget` (`"+100"`,
  `"*1.5"` через `apply_context_budget`);
- итеративное сжатие блоками (`iterative_size=200`) по перплексии небольшой
  LM: неопределённые токены режутся первыми;
- обязательные токены (`force_tokens`, цифры, первые/последние предложения),
  `dynamic_context_compression_ratio`, `condition_in_question`.

**LLMLingua-2** (`compress_prompt_llmlingua2`): token classification
BERT-подобной моделью, обученной дистилляцией с GPT-4; текст режется на чанки
по `chunk_end_tokens` (`"."`, `"\n"`), вероятности выравниваются по словам
(`token_to_word="mean"`), порог - перцентиль от `rate`
(`np.percentile(context_probs, int(100 * (1 - rate)))`), есть force-токены и
защита цифр.

### Что у них лучше, чем у нас

1. **Сокращение входа до prefill**: у нас все токены идут через
   `prefill_batched`; их сжатие в 2-5 раз напрямую уменьшает нашу главную
   стоимость prefill.
2. **Бюджет как явный контракт** (`rate` или `target_token`).
3. **Защита критичных токенов** от выбрасывания.

### Где мы лучше

- Мы inference-движок: у них компрессор без генерации. Идеи LLMLingua можно
  встроить в наш `generate` как предобработку (сейчас не встроены).

---

## 12. Сводка: почему мы отстаём по скорости

Замеры на этой машине (Qwen2.5-Coder-7B Q4_K_M):

| | llama.cpp (Vulkan) | TensorHive (CUDA) |
|---|---:|---:|
| decode, tok/s | 85-97 | ~65-100 (CLI, p50 10-20 мс, CUDA graph) |
| prefill, tok/s | ≈ 3240 (512 токенов) | 2300-2740 (481-961 токен, Q8 MMA) |
| сервер, 4 запроса | — | агрегат 3-4x от `--parallel 1` (непрерывный батчинг) |

Разрывы по причинам, от большей к меньшей:

0. **Уже закрыто: CUDA graph на шаг декода.** Захват одного шага в граф и
   реплей убрали зазоры между ~196 запусками: 7B p50 19.3 -> 15.4 мс.
   Осталось распространить это на смешанный decode-шаг сервера (там
   динамический батч и позиции, граф пока только у CLI-пути).
1. **Prefill: Q8 int8 MMA вместо нативного 4-битного.** `gemm_q8_batch`
   (`mma.sync.m16n8k32.s8`, тайл 128x256, двойная буферизация `cp.async`)
   даёт ~104 TOPS против 91-95 TFLOPS у cuBLAS f16 на одном GEMM
   18944x3584/batch 512; 961 токен prefill 414-421 мс (2300+ tok/s) против
   485 мс у f16. Но веса хранятся в Q8 (1 байт/вес), а llama.cpp (mmq) читает
   4-битные блоки и де-квантизирует их прямо в MMA-ядре — это вдвое меньше
   трафика весов и главный оставшийся резерв prefill.
2. **Декод: нет слияния ядер и тензорных GEMV.** CUDA graph убрал launch-зазоры,
   но ~196 ядер на токен остаются; dp4a-GEMV читает 4-битные веса на ~120-200
   GB/s, тогда как cuBLAS f16 GEMM на том же 7B идёт заметно эффективнее по
   байтам (поэтому непрерывный батчинг сервера переключён на f16 GEMM для
   малых батчей — ценой 14.4 ГБ f16-кэша в VRAM).
3. **MoE: routing и FFN экспертов на CPU**, тогда как TensorRT-LLM/TokenSpeed/
   mistral.rs держат это warp-ядром + grouped GEMM.
4. **Prefill нового запроса не чанкуется вместе с decode** (сначала промпт
   целиком, потом запрос входит в decode-батч), и decode-шаг сервера без
   CUDA graph. Это ограничения реализации непрерывного батчинга, не архитектуры.
5. **SSD-тир без GDS и pinned-памяти** - копия через host, в отличие от
   TokenSpeed (GDS) и AirLLM (pinned).

Что уже сделано в наших последних коммитах и подтверждено тестами: батченный
prefill с переиспользованием весов (30x), cuBLAS f16 GEMM для dense-prefill,
GPU-де-квантизация в f16, раздельные кэши f16/квант, батчизация экспертов MoE
в пределах промпта (~3.8x на Qwen1.5-MoE), dp4a-ядра Q4_K/Q6_K/Q8_0,
выровненные загрузки весов, **fused residual add + RMSNorm**, **32-битные
загрузки Q8-активаций** (decode p50 24.5 -> 19.8 мс), **CUDA graph декода**
(p50 19.3 -> 15.4 мс), **tensor-core attention** (strided-batched cuBLAS f16
GEMMs для QK^T и PV + одно causal-softmax ядро; ctx=2048/batch=512 1.04 мс
против 5.18 мс у flash) с выбором пути по объёму работы (`TENSORHIVE_ATTN`),
**батченное добавление Q/K/V bias** (было 3×batch запусков `add_dev` на слой),
**flash-attention prefill-ядро** (`attn_flash`), **исправленный баг softmax в
`attn_batch`** (двойная редукция суммы занижала выход при pos >= 32),
**int8 tensor-core GEMM для prefill** (`gemm_q8_batch` на `mma.sync
m16n8k32.s8` + fused ядра Q4_K/Q6_K/Q8_0 -> Q8; RMS-ошибка 0.46% против f16;
961 токен 414-421 мс против 485 мс у f16; greedy-выход совпал на проверенных
промптах) и **paged KV + непрерывный батчинг**: KV-пул из блоков по 16
токенов с таблицами блоков на последовательность (CPU и CUDA), ядра
`kv_store_paged_batch`/`kv_gather_paged`/`attn_paged_batch` (+ int8),
`Engine::forward_mixed` для произвольного набора строк (свой pos и таблица у
каждой), и планировщик `ContEngine` поверх одного движка. Сервер
(`--parallel N` = число слотов пула) декодирует все активные запросы одним
смешанным батчем за шаг; 4 одновременных 48-токенных запроса на 7B дают
агрегат 3-4x от `--parallel 1` (60.7 против 19.9 tok/s в одной паре прогонов,
41.7 против 10.4 в другой), greedy-текст совпадает с последовательным
движком (юнит-тесты `cont::tests` на GPU и CPU, лимит контекста, отмена).
Тест `batch_prefill_matches_sequential_logits` на 7B по-прежнему даёт
максимальное расхождение логитов 0 (последовательный paged-decode против
батченного paged-prefill).

Приоритет переноса идей (по ожидаемому выигрышу):
1. Fused MoE routing на GPU (llama.cpp `topk-moe.cu`,
   TensorRT-LLM `customMoeRoutingKernels.cu`).
2. Нативные 4-битные MMA: де-квантизация Q4_K/Q6_K блоков прямо в
   регистрах MMA-ядра (llama.cpp `mmq-vec-dot.cuh`, `mmq-load-tiles.cuh`).
3. Чанковый prefill вперемежку с decode + CUDA graph для декод-батча сервера.
4. Pinned memory и GDS для SSD-тира (AirLLM `load_layer_to_cpu`, TokenSpeed
   `gds_*`).
5. Сжатие промпта как опциональная предобработка (LLMLingua).
