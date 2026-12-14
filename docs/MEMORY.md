# TensorHive: память для больших моделей — анализ и план улучшений

Это исследование текущего runtime и локально скачанных референсов, а не список
уже реализованных фич. Конкретные файлы изучались в рабочем дереве
`D:\kali_blackarch_tools\implemented\rust\tensorhive` и в клонах наших референсов
в `%TEMP%\opencode\research`. Цель — максимально расширить модели и контекст,
которые реально можно запускать на **24 GB VRAM + 64 GB RAM + NVMe**, без
скрытой подмены точности и без OOM посредине forward.

Документ отдельный от `docs/OPTIMIZATION.md`: память — не одна из оптимизаций,
а отдельное место, где уже есть архитектурные ограничения и бюджетные дыры.

## 1. Входные ограничения и что было измерено из реальных GGUF

На машине RTX 5090 Laptop 24 GB VRAM:

- Qwen2.5-Coder-7B Q4_K_M запускается, bench показывал `4238 MB` device-used
  в режиме resident Q4 weights. Decode p50 сейчас обычно
  `~17–20 ms`, prefill на 961 токенах `~414–421 ms`.
- Continuous batching использует логические 16-token блоки и pool слотов,
  но **физическая память всего пула уже выделена при создании engine**, а не
  закрепляется по мере роста последовательностей.
- MoE-эксперты остаются в RAM/SSD tier (`src/tier.rs`): packed GGML-веса,
  CRF-decay hot cache, online route predictor и background prefetch.
Метаданные моделей прочитаны через текущий `tensorhive info --json`:

| Модель | Файлы GGUF | Слои / n_kv / head-related params | Главное последствие |
|---|---:|---|---|
| Qwen2.5-Coder-7B Q4_K_M | 7B raw Q4 используется в bench | 28 слоев, 4 KV heads, hd=128 | Оптимизация decode и workspace, не недостаток весов в VRAM |
| Devstral-Small-2-24B Q4_K_M | **13 334 446 752 B**, оценочно 23.57B параметров | 40 слоев, 8 KV heads, 0 declared experts | Никаких обязательных f16/Q8 weight replicas — память на native Q4 |
| Qwen1.5-MoE-A2.7B Q4_K_M | **8 871 033 464 B**, оценочно 14.32B par | 24 слоя, 16 KV heads, 16 attention heads, 60 experts, top 4 | Маленькие эксперты могут в VRAM, но сейчас гоняются на CPU даже когда там свободно много VRAM |
| Dolphin Mixtral 8x22B Q4_K_M (два shard) | **85 592 282 560 B** (~79.7 GiB) | 56 слоев, 48 attention heads, 8 KV heads, 8 experts, top 2 | Модель превышает и VRAM, и RAM. SSD-bound остаётся честной рабочей точкой, нельзя обещать resident decode |

Остальное ниже расчет по формулам, а не значения, измеренные памятью железа.
Планировать RSS/VRAM надо реальным замером перед запуском того же plan'а.

## 2. Бухгалтерия памяти, без которой никакой tier не поможет

### 2.1. Веса### 2.1. Веса

Для GGUF с блочным quant:

```
weight_bytes = Σ по tensor (element_count(tensor) / block_size(dtype)) * type_size(dtype)
```

Q4_K хранит 256 значений в 144 bytes = 0.5625 B/value, включая block scales.
Quant_packed GGUF и device-quantized tensor writes используют одинаковое
описание весов без промежуточной F32 копии. `params_estimate` это оценка
количества параметров, а для проверки действительно resident memory нужны именно
`weight_bytes` и bytes of workspace/residual models.

Отсюда простая классификация посложнее ref code:

- native Q4/6/8 веса должны оставаться quant-packed, независимо от decoder
  kernel choice;
- int8 Q8 replica = int8-коды + per-block f32 scales ≈ the same order
  as 2B/value, and f16 replica = 2 B/value. Обычное prefill speedup
  не бесплатно требует allocation of another format on top of quant original;
- **для копии тензора нужен explicit owner**: пока engine maps один tensor в
  quant, f16 и Q8 caches, он не знает о глобальном бюджете duplication, поэтому
  итоговый peak недооценивается.

По этой причине для Devstral 24B (raw Q4 ≈13.334 GB) нельзя `by default`
делать широкую f16/Q8 реплику ради батчинга. Сначала native Q4-доступность
с явным ledger, затем выбор вычислительного формата.
### 2.2. K/V cache

Текущий f32 layout: `physical_pos × n_kv × hd`, K и V:

```
kv_f32_bytes = n_layers × 2 (K,V) × n_kv × hd × bytes(f32=4) × total_token_slots
```

Int8-layout состоит из кодов плюс per-head per-position scale, т.е.:

```
kv_int8_bytes = n_layers × (2×n_kv×hd + 2×n_kv×f32_scale) × total_token_slots
```

Реальные расчеты (pool reserved for **one** `ctx=4096` sequence):

| Модель, формула | f32 KV per sequence | int8 KV per sequence |
|---|---:|---:|
| 7B: 28×2×4×128×4B×4096 | **448 MiB** | **115.5 MiB** |
| Mixtral: 56×2×8×128×4B×4096 | **1792 MiB** | **462.0 MiB** |
| Qwen-MoE-A2.7B: 24×2×16×128×4B×4096 | **1536 MiB** | **396.0 MiB** |
| Devstral 24B: оценка по hd≈160 из 5120/32 | ~1600 MiB | >400 MiB |

Важное последствие: переключение на int8 здесь примерно 3.9x меньше cache,Важное последствие:

- здесь int8 уменьшает cache приблизительно в 3.9 раза, но это lossy format;
- решение KV precision — **явный режим и quality gate**, а не автоматическая
  попытка подменить исходную f32 memory при достижении budget;
- поддержанный ordering rollback и запись новых текущих KV-valid pages
  shall match, иначе получится видимость быстрого, но неправильного decode.
### 2.3. Workspace attention — второй большой «невидимый» blob

В `FwdBatch::new` постоянные на время engine activations кроме Q/K/V:

```
x, norm, q, attn, o, gate, up, act, ff = [batch,*]
× (8i_elems = ns*a embd projections + gate/up/act)
× 4 B
+ scores = batch × n_head × context_tokens × 4 B
+ probs  = batch × n_head × (context_tokens+8) × 2 B
```

Для 7B, batch=512, n_head=28, context=4096:

- `scores`: **224 MiB**;
- `probs`: **112.2 MiB**;
- вся остальная batch-активация порядка еще 160–180 MiB;
- attention f16 operands q/k/v staging Q4/Q8 etc добавляет еще более
  маленькие куски + logit ring (~9.7 MiB при cap_l=16 и vocab=151936).

То есть рабочие буферы prefill батча уже могут быть порядка **половины GiB**
сверх весов и KV. Для `fwd_batch.cap = max(batch, slots)` этот cap редко
уменьшается: batch размер prefill (например 512) может оставаться persistent
на последующий decode `slots=1..4`. Continuous batching не делает память
временной, он её «замораживает» на pico микробатча.

### 2.4. Эксперты MoE: не доминирующий «вес в таблице бухгалтерии»### 2.4. Эксперты MoE

По Q4_K расчетная маска тензоров:

- **Qwen-MoE-A2.7B**: один routed-expert gate/up/down ≈ **18.56 MiB**,
  всего 60 экспертов ≈ **1.09 GiB**. Top4 на 24 слоях → до **1.74 GiB**
  routed-expert bytes на decode-step при miss. Percent dense module router/etc
  не включен в фигуру.
- **Mixtral 8x22B**: один expert triplet ≈ **162 MiB**. Top2 на 56 слоях
  → **17.72 GiB** на decode-step при miss; все expert weights **70.88 GiB**.
  Тогда `expert_cache_mb = 512` резервирует память только на **три** таких
  expert triplet, а не на «достаточно крупный MoE cache».

Что здесь принципиально: defaultdict hot/cold lookup should distinguish
dense/shared components (используются каждый токен) от sparse routed weights
(выбираются по top-k). LRU/CRF один и для поздних и для dense+router+shared
expert неправильно: шаред-компоненты надо держать resident, sparse weights
оценивать по byte-utility and route confidence.

## 3. Как устроена память у аналогов. Что реально взять

Не всё общее соседство хочется переносить, но почти все важное есть у исследованных
локальных реализаций. Вот их разные механизмы, не «список фич вывода».

### 3.1. Strata: план placement перед чтением весов

В `strata/include/strata/engine/placement.hpp` placement — это единственная
экспертно-графовая структура памяти:

- `PlacementItem` — тензор/часть/класс с **device_bytes**, **host_bytes**,
  **storage_bytes**, **decode_read_bytes**;
- `preferred_tier` и `deepest_tier`, `spillable`, `device_cache_only`;
- `PlacementInventory` — добыто из шардов, не из hardware;
- `PlacementHardware` — free VRAM per GPU, host available, модели pid device,
  disk/NVMe/rotational backing, high-speed peer link matrix;
- `PlacementPlan` — device-resident/expert-cache, host-resident,
  storage-resident, decode H2D/device reads, large context fitting and notes.

Что полезно перенести концептуально:

- **разделить хозяйство description и выбори**: inventory from model metadata,
  hardware from driver; выбор tier'а чистая функция и не extra computation
  в hot forward;
- если не влезает модель плотностью — **дать понятный admission result**,
  верный план квота чтения или I/O-dependent, не сломаться на 88-м GEMM;
- план кешировать по модель-ID + GPU-ID + context + device/layer/type flags.
  Изменение шардов invalidates plan digest (их `placement_cache` тоже смотрит
  на shard names/sizes/modification times).

Архитектурный `docs/architecture.md` также выделяет *resident model spine*:
embedding/output head, norms/routers, внимание, KV-состояние, shared experts
и рабочие пространства никогда не отображаются по запросу во время admitted request.
В `docs/current-architecture.md` и коду видно, что current implemented feature
не всю target/source architecture надо приписывать source — не переписываем
маркетинг как работающий факт.

### 3.2. NVIDIA TensorRT-LLM: все память живут по lifecycle менеджерам### 3.2. NVIDIA TensorRT-LLM: управление памятью через lifecycle

В `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h`
ресурсы разделены не одним полем `used`, а по buffer/lifecycle/cache tier:

- `createKvCache` принимает `ReuseScope`, retention policy,
  expectedPromptLength и locality id, т.е. prefix reuse и цена владения
  увязаны прямо с memory admission;
- `releaseGpuMemory` снимает GPU backing, сохраняя logical KV state,
  а `materializeGpuMemory` заново его материализует;
  `validateMemoryRelease` отвечает за проверку этапа без stale pointers;
- `PageIndexConverter` и aggregate buffer descriptors сообщают адрес, span
  и stride в pool. Это хорошая модель для наших lazy physical KV pages:
  fixed address shape сделать можно без аллокации всего cap_tokens на старте.

`cpp/tensorrt_llm/batch_manager/kvCacheTransferManager.cpp` показывает вторую
важную часть: transfer stream события. Onboard/offload используют раздельные
streams, `mPendingReads`/`mPendingWrites` для идентификаторов блоков, и
`mStream.wait(event)` перед повторным использованием. Иначе одна offload
перезапишет destination, пока предыдущая copy еще не закончилась.

Что забираем: **lifecycle блока → map адреса → transfer events**.
Простой `free_blocks.push(block)` не является самостоятельным safety
document for host↔GPU offload. Каждый async move должен иметь generation
and complete-read dependency, а reset lifetime должен блокировать progress reuse.
### 3.3. mistral.rs (mistral-rs): планирование до load + per-step admission### 3.3. mistral.rs: план перед load + admission перед каждым forward

`docs/src/content/docs/developer/inference-runtime.md` приводит полезное
разделение:

- `memory_plan.rs` — budget из device snapshot и целевого режима;
- `resource_plan.rs`/`memory_budget.rs` — дележка VRAM между models/reservations;
- `activation_memory.rs` — persistent weights/KV/graphs vs forward workspace;
- `paged_attention/cache_allocation.rs` — allocation и фактический замер;
- `engine/memory.rs` — **проверка scheduled batch перед forward**.

Полезные точные приёмы:

1. Headroom не 0: default 5% хотя бы 1 GiB. Unified-memory devices не выбирают
   CPU как offload, просто потому что это меняет знак памяти «CPU+GPU free bytes».
2. Nodes graph capture arena stays reserved after kernels complete, поэтому на
   memory-plan нужно учитывать выделенные graph pools, а не только active launches.
3. If forward exceeds budget: first release cached graphs, then **half batch**
   and defer remaining tokens; only a single request no-fit is legitimate error.
   Именно так ядро не создаёт silent memory corruption.
4. KV auto-shrink for automatic goal; fixed explicit KvBytes/KvTokens must
   fail early rather than silently rewriting operator limit.
5. Decode graph cache is bucketed 1..16 exact sizes, then multiplies of 8;
   64–96 graphs with LRU. Для нашей будущей mixed-batch graph map это
   готовый шаблон sizing и memory reservation.
### 3.4. SGLang/vLLM-family: Hierarchical KV/Radix, не только PagedAttention

В нашей сверке SGLang `python/sglang/srt/mem_cache/` сейчас:

- `pool_host` host-side KV pool и storage backends control;
- `unified_radix_cache.py` с explicit host memory mode (**cache** или
  **buffer_only** — последний host memory только for GPU↔storage transit, not L2);
- flow **`match_prefix → reserve → match_prefix`**, D↔H по-page mirrors,
  separate own/remote water levels and attach write-through policy for host
  memory pressure;
- pages **shared across active requests**, host pressure evicts other prefix
  деревья, not active mutations.

Нужно для себя:

- shared block refcount/evict only when no active sequence uses them;
- match/capture current point только полностью valid prefix, не LLM-подобный
  «мы знаем будущее», а `Recompute` при удалении under pressure;
- separate GPU-contract (active per-step rows) from reusable host RAM prefix tiers;
- если root useful данных бывает mixed KV backends: correctness no fallback
  impute tokens any alternate logits system.

### 3.5. TokenSpeed: ownership FSM и контролируемые наблюдения памяти### 3.5. TokenSpeed: request lifecycle и фактический мониторинг

TokenSpeed примечателен здесь не kernel backend'ом, а ownership model:
request/KV resource lifecycle оформлен через finite-state machine,
не свободным набор alloc/free callback.

Полезная собственная деталь: `tokenspeed-kernel-npu` привязывает общий
workspace к recipe budget и reused across layers. Тесты
`test_pinned_host_observation.py`, `test_memory_pool_observation.py`
и части `test_l2_layerwise_load.py`/`test_cache_transfer_layout.py`
проверяют фактические transfer layouts, pinning и layerwise transport и
обсерваторию вместо голого assertion on final generated text.

Берём модель: **мы должны сверять фактический peak/transfer bytes**, alias
destination/owners, и порядок transfer-to-compute stream. Реализованное
увеличение residency — это не успех, если оно увеличило peak неявным образом,
или если тексты продолжили генерироваться с поврежденными pageowners.
### 3.6. llama.cpp / ik_llama.cpp: MMAP, unified KV и offloading granularity### 3.6. llama.cpp / ik_llama.cpp: mmap, unified KV, granular offloading

Обычный llama.cpp:

- file-mapped read-only weights, upload needed to device incrementally;
- `llama-kv-cache.cpp` tracks seq/stream cell views и seq_rm, deletion and reuse
  осуществляются отдельно от `head`s allocation and worker scheduling;
- `ggml_backend_buffer_from_host_ptr`/mlock-режимы включаются по load mode,
  без навязанного регистрирования entire file on GPU.

У ik_llama.cpp дополнительно есть source-level оптимизации sparse:

- `llama_model_loader::should_defer_expert_mmaps()` делает **lazy discovery**
  metadata ranges without requiring resident read of every expert shard;
- `build_expert_tensor_index` выдаёт ranges/shard raw index один раз;
- `drop_mmap_expert_pages()` удаляет холодные страницы file-backed mapping,
  через `dontneed_fragment(range.first, range.last)`;
- Transparent Hugepage probing (`use_thp`) применяется already per mapping,
  то есть не превращать whole weight dataset в locked GPU memory by accident.

Полезный для нам вариант — сохранять zero-copy view `offset+length` на
`Arc<Gguf>` до момента настоящего use спаренной mmap page. Нельзя создавать
ещё один Vec полной копии без расчета того, что это ×2 resident память
(архив + page cache). `PrefetchVirtualMemory` там не заменяет posix madvise
при этом «копии», он просит ядро взять source pages заранее.
### 3.7. AirLLM: model-driven layer streaming с ограничением pinned### 3.7. AirLLM: per-layer streaming с явным pinned cap

`airllm/air_llm/airllm/airllm_base.py`:

- on disk layer is loaded right before its forward hook is run;
- next layer read happens on worker `_executor.submit(...)`;
- previous working layer memory is released after forward;
- pinned host memory ограничена `max_pinned_layer_bytes = 2 GiB`:
  два больших streamed layers totals >30 GiB pinned RAM не должны создаваться.

Это всё исключительно полезно как **fallback для весов больше VRAM**, не как
великовозможное ускорение: throughput limited by SSD/PCIe, но он предсказуем.
Модельный шаблон отличается от нашего: у них transformers обрабатывает forward,
а не custom kernels, и поэтому они быстрее получают новую architecture.
Нам нужно реализовать same работу layer→pinned→device без смены численности.
### 3.8. ExLlamaV2: GPU split alongside cache, не просто layer budget### 3.8. ExLlamaV2: cache взаимоувязан с размещением модели

`exllamav2/model.py:set_device_map` сначала учитывает weights, scratch and
fixed buffers per device, а потом раскладывает слои по allocation. В
`load_autosplit` пересчитываются shards с учетом ожидаемого количества
cache tokens and its own cache map. KV partition is **вход параметра
размещения**, не вычисленная после загрузки поправка.

Нам такой вывод надо перенести на один GPU: `pool+context** также вычитается
из budget перед выбором resident tensors. То есть plan(native Q4, KV, scratch,
graphs, experts) не может существовать как четыре плохо осведомленных друг о друге
аллокатора.
### 3.9. KTransformers и TEI: организация hot web vs promoting CPU expert work### 3.9. KTransformers и TEI: CPU expert work и admission на уровне batch

У KTransformers attention/dense most lives on GPU, а routed expert FFN можно
выполнять на CPU на mmap-весах: CPU expert work не мотивирован автоматического
переноса всего на GPU — решает стоимость transport и возможность reuse.

TEI полезен другой стороной: его max tokens/batch style окружения показывает,
что допустимый batch не выводится из одного только free VRAM. Per-step work
задается на нужные ограничения заранее, иначе консьюмер получил OOM despite
корректный model-residency. Это direct confirmation нашего per-step admission gate.

## 4. Аудит нашего runtime: где память завышается или теряет предсказуемость

### 4.1. Paged KV логически страничный, физически reserved заранее всем### 4.1. Paged KV логически страничный, но физически reserved на старте

`Engine::new_batched` вычисляет `max_blocks = ceil(ctx / 16)` and
`n_blocks = max_blocks * slots`. `FwdState::new` allocates выделяемом layer
сразу две K/V device buffers total `cap_tokens=n_blocks*16`:

- блок/table lifecycle возвращает свободные **ID** в `free_blocks`;
- device bytes of `cap_tokens` stays allocated;
- desired benefit fixed pointer table and cheap page store;
- negative: мы даже при idle slots reserve entire `ctx*slots` set of K/V pages.

Пример 7B: при `--parallel 4 --ctx 4096 --f32-kv` это `4*448 = 1792 MiB`
yet is allocated immediately. CPU fallback has separate host KvLayer capacity
same shape allocated lazily on first CPU forward.

**Истина element**: pool управляет ownership, не фактической памятью.
Чтобы получить capacity/latency tradeoff больших моделей, нужен lazy physical
commit или resizing-safe arena plan (Этап C).
### 4.2. Workspace и копии weight вне единого учёта budget### 4.2. Workspace и реплики весов не полностью попадают в ledger

Core buffers `alloc_buf(...)` проходят через `Cuda::reserve`/`used`. Но
`ensure_batch_scratch`, `ensure_attn_scratch`, `ensure_scratch` вызывают
`self.alloc` без `self.reserve`. Следовательно, текущий used **не включает**
Q8/f16 attention operand staging и angular buffers of biggest active batch.
Поэтому ledger необходимо централизовать, включая:

- recurrent weights Q4/f16/Q8 replicas;
- cached graphs and captured workspaces;
- single-destination vs transient source+destination peak;
- all `Scratch` buffers fixed batch attn_dev input/output staging.

Отдельная проблема transient records: when `weight_q8` surrounds GPU
dequantize, source bytes and destination replica coexist briefly. Maxima such
staging не видно в steady-state ledger, поэтому нужны и `required` и `highwater`
метрики. `used` после final upload is not the same as maximum live.
### 4.3. FwdBatch cap выглядит как поведение "grow-only"### 4.3. FwdBatch cap ведет себя как grow-only

Последний тензор попадает условие `b.cap >= batch`, предшествующая capacity
вида 512 prefill rows сохраняется на последующий batch 1–4 decode.
Это по заказу устраняет чрезмерность peak allocation, но зато память из-за
главной causal-size-компоненты scores/probs не освобождается. For B=512 and
ctx=4096 на 7B scores+probs ≈336 MiB. При выборе `attn_flash` существующий
`ensure_attn_scratch` уже не нужен большой cublas f16 scratch,
но его allocations остаются.

Нужно разделять `prefill workspace` и `decode workspace` с явным lifecycle,
стартовать новую cap при dimensions(model,batch,current ctx), и не сохранять
неиспользуемые attention branches скрыто от budget.
### 4.4. Weight replicas не вытесняются и иногда добиваются дважды### 4.4. Weight replicas не вытесняются

`tensors` (quant), `tensors_f16` и `tensors_q8` — раздельные maps,
каждый живет до `Cuda::drop`. `prefer_f16` выбран для continuous batch
потому что cuBLAS f16 быстрее наших малобатчевых DP4A форматов, но это
easily creates alternate formats of the same tensor:

- Q4 stage (`tensors`) для decode single GPU path;
- f16 stage для batch-prefill/small-batch decode;
- Q8 stage for tensor-core prefill;
- no ownership/evict operation except invalidating graph when underlying
  weight generation changes.

И поэтому не удаётся на старте физически вычесть Q4÷f16/Q8 одинаковое
тензорное представление только один раз. Для Devstral 24B native Q4 13.334 GB
это функционально ограничивающий вариант, а не только неаккуратный cache.
### 4.5. Expert tier подсчитывает элементы, а не истинную память### 4.5. Expert tier учитывает штуку объектов, а не их память

`PrefetchWorker` copies gate/up/down into Vec bytes per `RawExpert` layer/expert.
В `ready` bound by `map.len() >= 128`, **not by total bytes**. Если expert bytes
составляют ~162 MiB как у Mixtral, теоретический ready queue up to
~19.8 GiB, eще выше:

- OS mmap page cache source region;
- `RawExpert.ready` read worker copies;
- `cache` bounded by `expert_cache_mb` (default 512 MB);
- raw staging pinnedGPU/hot experts if introduced later.

`QuantMatrix::matvec`/`matvec_multi` additionally allocates output
per-row/per-transposed groups: small vs weight file, but these надо ставить
в отдельный activation allocation line.

Нужны byte-cost eviction, **один owner source-weight data**, и одна arena
для ready→hot→GPU promotion. Это проблема не CRF-score, а формула стоимости
памяти: policy не может быть выстроена только по `map.len()` if expert is 18 MiB
на Qwen или 162 MiB на Mixtral.
### 4.6. Нет полного preflight memory admission### 4.6. Нет полного preflight memory admission

Сейчас Cuda::reserve может не дать очередной tensor allocation при crossing
budget. Когда GEMV requires another raw or dequantized tensor and capacity
находит непосредственно посреди forward, нужен предсказуемый failure and
caller retry, а не forever regime «residency обязан получиться сам».

Не существует единого plan `native weights + KV + activations + graphs +
resident experts + staging + OS headroom + max request batch`, поэтому нет
предсказанного контракта до первого токена. Admission нужен как read-only
solver, а не runtime exception при 88-м GEMM.
### 4.7. Воспроизведение захвата CUDA graphs меняет истинный residency### 4.7. Graph capture и actual VRAM residency различны

CUDA graphs входят в основной decode path CLI dense. Реальные allocated graphs
остаются after replay и могут держать memory pool, даже когда «ни одна команда
more executing». При cache pressure надо:

- отслеживать отдельную категорию GPU graph arena + weight generation ID;
- освобождать less-used graphs раньше, чем KV необходимый для active sequences;
- explicitly rebuild only when source pointer/batch metadata saves graph
  companionship, а не содержать forever-captured templates.

## 5. Приоритетные улучшения памяти TensorHive

Этап A–C должны быть до более амбициозных GPU-MoE kernels: без них GPU expert migration
просто усилит разночтение и OOM.

### Этап A. Единый `MemoryPlan` / `preflight()`### Этап A. Единый `MemoryPlan` / `preflight()`

1. Из header GGUF formed `MemoryInventory`:
   - embedding/output head, attention projections, dense FFN, routers/shared
     expert, routed experts, norms/KV shaping;
   - exact raw bytes per layer/tensor type, **largest one tensor buffer**
     для peak staging, head_dim=value_len from shape metadata;
   - source shard names and digest, для invalidation placement cache.
2. Планировщик принимает `free_vram`, `usable_host_ram`, `ctx`, `slots`,
   `prefill_chunk`, chosen backend/dtype/KV mode and attention branch.
3. Output includes full resource ledger:
   ```
   device_resident_weights
   device_kv_reserved
   device_batch_workspace(current)
   device_logits_stage
   device_f16_operand_scratch
   device_graph_capture_arena
   host_resident_experts + host_hot_prefetch_bytes
   host_cpu_kv_when_required + activation_temp
   OS/page-cache headroom + unknown RSS, with limits clearly marked
   ```
4. `preflight()` роporter should distinguish:
   `FitsFast`, `FitsTiered`, `ReduceSlots`, `ReduceContext`,
   `ReducePrefillChunk`, `IoDependent`, `Unsupported`.
5. Первый шаг — read-only `tensorhive memory-plan ...`, header-only no tensor
   payload/no GPU weight allocation. Расчет numbers labeled estimate, actual
   failure should be accompanied by measured runtime peak reason later.
6. Explicit operator flags `--vram-share`, explicit slots, `expert-cache-mb`,
   fixed ctx не меняем молча. Остальной budget pattern choose automatically safe
   conservative default with per-request values included in report.

Это эквивалент `PlacementPlan` у Strata, но без переноса всей их model-specific
architecture. Проблема решается предсказуемо еще before creating Engine.
### Этап B. Единый owner memory budget, including scratch/graph/replicas### Этап B. Один owner варежки ресурса, включая scratch/graph/replicas

1. `MemoryLedger` категории: `WeightsQ4`, `WeightsF16`, `WeightsQ8`, `KV`,
   `Activations`, `Logits`, `AttentionScratch`, `GraphArena`, `PinnedHost`,
   `PageCacheRSS` (unknown/estimated where API ограничивается).
2. Обязательно включать те `Scratch` buffers, которые сегодня напрямую
   `Cuda::alloc` без `Cuda::reserve`, и transient source+destination.
   Admission проверяет capacity до allocation. highwater учитывается отдельно.
3. Batch cap lifecycle: `prefill` and `decode` workspaces сменяются явно,
   decode batch `N=slots` not retain the first 512-row prefill shape.
   `scores/probs` sizing uses actual current sequence-range if that
   ack supported numpy footprint; never bigger than budget allows.
4. One representation per tensor активно resident by default; ephemeral
   transitions separate with `weight_generation`, and old owner evicted on
   budget pressure instead of triplicate cache copies.
5. Persistent и transient pools с generation маркированием запрещают dangling
   pointers;
   graph invalidation when moving data is mandatory, not metadata eye candy.
6. RSS separately reported from GPU-used and pinned host, с ограничением того
   что stable metrics inaccessible; don't present estimated file size as
   actual OS page cache reservation.
### Этап C. Настоящая lazy physical KV, не только logical block table### Этап C. Настоящие lazy physical KV pages

**C1. CUDA virtual memory management (если поддерживается driver)**:

- резервировать virtual arena для максимального K/V space;
- создавать physical pages через `cuMemCreate` по вычисленному granularity;
- `cuMemMap` и `cuMemSetAccess(RW)` коммитить по мере пользования пулом,
  `cuMemUnmap` при освобождении после несвязанного stream graph-read completion.
- VA address fixed, page index dentro virtual space unchanged; CUDA kernels
  can access committed page only. Блочное mapping supported _for all paged KV
  paths_ by explicit completion gates.

**C2. Portable fallback**:

- lazy contiguous arena per-layer or зона ولوа boundaries; grow in gallery
  at block selection; never realloc while another Global stream is active;
- invalidating graph captures first before moving/updating pointer/table;
- if listener can't reopen step with moved pointers, test correctness to go
  through safe full rebuild/sequential fallback.
- Host KvLayer: swap giant Vec initialization to demand-zero mapped pages or
  lazy page backing rather than `vec![0.; whole_cap]`, if first CPU usage
  costs too much RAM/page touch. Index arithmetic stays identical.

Unified memory/zero-copy можно протестировать кащ fallback, но expected
throughput will be bounded by PCIe not free_multiplier, so not main plan.
Lazy physical KV=реальное изменение capacity, not just cosmetic freedom.
### Этап D. Схема активаций лучше обозначенную cost model### Этап D. Workspace по actual batch shape и актуальному контексту

- scores/probs sizing by batch*n_head*currentP, not always batch*n_head*ctx
  (или by accepted maximum if planning deliberately caps prefetch).
- Separate `Decode(batch)` and `Prefill(batch,currentCtx)` batch buffers;
  decode with few slots не продолжает нести первую prefill capacity 512
  больших score/probs cells.
- Omit attention branch operand scratch unused by selected branch. Выбор
  `TENSORHIVE_ATTN=batch` при pressure сохраняет math but omits Cublas f16 memory.
- Alternative f16 KV is another precision mode; current int8 scales updated
  on store `kv_store_paged_int8_batch` and must keep that update rule,
  not just copy stale old metadata like frequently lost stats.
- Limit runtime workspace before scheduling; extremely risky est memory
  halve batch/defer remaining as in mistral.rs if necessary.
### Этап E. MoE: zero-copy source + hot expert pool через budgets/residency epochs### Этап E. MoE: zero-copy source + byte-cost expert residency epochs

1. `ExpertMatrixRaw` содержит `(file_id, offset, len, dtype, rows, cols)`
   в shared `Arc<Gguf>/mmap`. Read-only on matvec data does not create second
   whole copy of gate/up/down before numeric use. Cross-shard metadata resolves
   once, with exact range asserted.
2. `ExpertResidency` splits:
   - `device_resident` (bounded VRAM bytes);
   - `host_hot` (bounded host RAM bytes);
   - `prefetch_ready` (**bounded by bytes**, not map length);
   with separate counts of actual read/demand transferred/demand prefetch waste.
3. Prefetch online algorithm multiplies utility-probability by each expert bytes
   class. Budget predicted reuse instead of allowing speculative history to
   evict exact demand-routed ones. Predicted transition candidates still do not
   influence routing coefficients nor math correctness.
4. GPU staging follows read → register/pinned → H2D → MMA, with events keyed
   by `(layer,expert)`; actual GEMM wait only that event. No full device sync
   before expert FFN.
5. On over-resident: bounded cold/admission i/o-dependent (honest service
   response) or obviously choose less resident hotspot, no mid-forward
   «let it allocate until failure». Resident spine/shared saved separately.
6. CRF is upgraded to **utility per byte**, because 18.56 MiB Qwen expert
   and 162 MiB Mixtral expert are not interchangeable things. Keep current
   per-layer online transition stats, but cap prefetch queue by bytes measured.
### Этап F. Модельные веса за пределами VRAM### Этап F. Dense вfinding beyond VRAM

Ближе AirLLM layer streaming, но с нашим quant/paged environment:

- Resident spine: embeddings/output head, norms/router, attention parameters,
  KV and workspaces, any global shared experts. It is never just-in-time
  swapped out.
- FPВ FFN/projections float te read by next-layer prefetch slot while
  computing the previous one (double buffer). Deallocation after finished
  layer's use returns slot data root storage file remains canonical.
- If layer chunk exceeds available buffer, split by row-block; output parts
  combine with mathematically stable source weight quantization.
- When **all dense weights** exceed aggregated device+host capacity, outcome
  is `IoDependent`. No claiming a small working set fits/speeds simply because
  first several layers read from os cache.
- If CPU can consume some rows via mmap hot page and GPU remainder:
  row-block split must be calculated across actual lanes, not endless fallback
  switching mid-forward. The destination exact integer GEMV chain remains.
### Этап G. RAM/pinned/NVMe transport policy### Этап G. RAM/pinned/NVMe transport on Windows

Верифицированное ограничение: **GDS доступен нам Windows-backend's нет**.
Поэтому базовый путь — пинned host slots (`cuMemHostAlloc`,
ограниченный `cuMemHostRegister` на required ranges), не GDS.

- НЕ `cuHostRegister` full 80+ GB mmap, only required hot ranges. Risk physical
  pin of most RAM is worse than slow pageable transport.
- Read ahead with existing `PrefetchVirtualMemory`/madvise where appropriate.
  Worker can use `ReadFileEx` overlapped or a dedicated thread reading
  each expert range selected by GGUF offset into bounded pinned slots;
  start off next layer and adapters wait event instead of full-device barrier.
- Regional GC for cold pages using madvise(DONTNEED) analog IK_LLM removal,
  once the loaded source is no longer needed:
  reduce actual file-backed RAM pressure before next prefill. This is different
  from madvise(WILLNEED), which asks OS to warm source for use.
- Separate experiment: Microsoft DirectStorage requires proving
  D3D12→CUDA interoperability through actual driver calls. Until proven it's
  not a fallback or speed claim; my base path remains pinned/no-buffering.
- Pinned buffers budget bounded by model/Layer-or-Expert max staged bytes,
  with fallback to pageable memory if bindings/lock quota unavailable.
### Этап H. Admission/request-level memory pressure### Этап H. Admission/request-level memory pressure

- `slots` это пул KV-бюджета, не просто максимум HTTP запросов. If automatic,
  determine by remaining free device/pages/CPUs rather than by defaults.
- Before each forward: estimate scheduled `forward_workspace_bytes`:
  free graphs first → shrink prefill chunk/workspace → defer half batch.
  A single no fit finally results explicit error rather than invalid outputs.
- Preemption/recompute: low-priority seq returns blocks and stores full token
  history. Later resume from tokens with exact-token parity tests. shared prefix
  refcount ensures no free while other seq still points that page.
- pending queue bounded and applies backpressure to HTTP/kilo-prompt
  admission, so histories/sink bytes don't grow without owner.
## 6. Рекомендации по конкретным моделям на нашем компьютере

### Qwen2.5-Coder-7B Q4_K_M

**Классик VRAM-resident**. Основной источник работы здесь — не raw weights file,
а реплики форматов и biggest-workspace allocation.

Практические рекомендации:

- native Q4 as resident baseline, no deliberately duplicating f16+coding paths
  of same tensor without ownership;
- Q8 prefill only when `weight replica+KV+workspace` still visible capacity;
- decode cap не должен хранить лимит 512 prefill rows after mixed batch enters
  small batch state;
- f32 KV =448 MiB/4096-seq, int8 =115.5 MiB, only under quality-stable opt-in;
- when reporting GPU numbers distinguish raw file-staging from
  graph arena+workspace+replica peak (ledger highwater).

### Devstral-Small-2 24B Q4_K_M

**Класс VRAM-constrained large dense**: raw Q4 13.334 GB already substantial.

- No mandatory f16/Q8 replica path; continous batch path `prefer_f16` needs
  budget override or not chosen when duplication violates plan.
- Attention branch / batch workspace cap carefully for full context,
  3 giant memory fields по batch/ctx, don't favor bigger kernel solely
  because wallet looks free right now.
- KV precision optional quality-gated; a 4k seq is order GiB rather than MiB,
  так что parallel slots can consume much of already raw-model-budget.
- Above VRAM/stated slots: stream layered weights with spine+KV+one/two layer
  q4 chunks, without ever manufacturing whole-model f16/Q8 replica.

### Qwen1.5-MoE-A2.7B Q4_K_M

**Лучший MoE pilot**: all expert FFNs (~1.09 GiB Q4) can be resident when
model allows the rest of VRAM. Low CPU expert work here is generic architecture
rather than physical necessity. Recommended path:

- keep attention/head/router on GPU forever, place routed expert storage
  also in VRAM with explicit ~1.1 GiB plus metadata;
- read routing coefficients with exact same arguments required by current
  CPU (top-k, norm, shared expert) and check text-identical greedy generation;
- transfer once/pin during startup, release pinned memory after all loaded,
  no per-token giant activation round trip;
- shared/fixed norms stay nonzero resident while sparse candidate workers operate;
- assignments K/V int8 396 MiB instead of f32 1.5 GB per ctx4096 as separate
  quality sensitivity option.

### Dolphin Mixtral 8x22B Q4_K_M

**Storage-bound, не full resident**: file ~79.7 GiB, device 24 GB,
host capacity 64 GB. This is a legitimate SSD tier workload.

- `expert_cache_mb=512` fits only ~3 expert triplets of 448 total ones.
- Top2 across 56 layers => ~17.72 GiB routed bytes per request step before
  dense router/normal/etc. OS cache warm benchmark differs sharply from cold.
- Prefetch worker `ready` cap by **elements=128** must become **byte cap**,
  because a queue of 162 MiB modules is tens of GiB on its own.
- Warm experts should be evaluated in next-window epoch cohorts, not by
  broad history routes pattern only. Coefficients themselves never change.
- SSD/route/prefetch/useful bytes measure per step; do not silently substitute
  lower precision even to avoid "cold reads too slow" admission message.
- Streaming layer currency stage dense components while accessing sparse experts,
  bounded pinned working set with asynchronous event-based uploads.
- End-to-end criterion: actual SSD/mmap/HotRAM/VRAM traffic reports and
  actual MSD execution timings, not merely «модель продолжает генерировать».

"## 7. Что измерять после каждого изменения## 7. Что измерять после каждого изменения

1. **План vs peak**: MemoryPlan estimate vs `cudaMemGetInfo` max/host RSS
   before/after load. Unavailable RSS class isn't reported as proof of zero.
2. **Жизненный цикл**: slots=1,2,4; long prompt then decode; repeated
   requests/cancel; all blocks freed at finish; reused workspace not grows
   without reason.
3. **Все backend paths**: CPU path and GPU path don't cross-contaminate state,
   `Cuda::reserve` errors caught with explicit fulfill plan fallback,
   graph captures never retain relocated source pointer by accident.
4. **Производительность раздельно**: cold/startup vs steady; prefill and
   decode time separately; active+pending HTTP request p50/p95;
   storage read/total coverage for routed experts and bytes/time actually spent.
5. **Точность**: baseline exact greedy when promised by representation/class,
   separate quality check for int8/lossy KVs, no approximate MoE top-k to mask
   either misses or peak. Cumulative request cancellation doesn't shrink history.

## 8. Рекомендуемый порядок реализации

1. `MemoryPlan` read-only report + allocator ledger including Scratch;
   unit-test model layout formulas and byte allocation failure paths.
2. Fix prefill workspace cap retention and representation duplication, record
   actual first-model peak and reconcile estimate lifecycle per device.
3. Real lazy KV physical pages (VMM if available) with pointer-safe fallback;
   invalidate graphs and callbacks whenever mapping/layout changes.
4. Byte-cost expert residency, zero-copy raw slice lookup and safe
   single-owner/lifetime in current existing GGUF routing path.
5. Layer-based big dense residency with explicit preflight, double-buffer
   transfer workers respecting per-layer completion events.
6. Pinned buffer arena and actual asynchronous H2D events into required
   expert/GEMM layers, not current generic cudaMemcpy pageable barriers.
7. Batch admission and queueing/preemption safely after all buffer capacity
   checks have passed. Prefix dedup later and only with sharing refcounts.
8. Finally native Q4 MMA/grouped expert GPU path: first manageable MoE2.7B,
   then bigger dense, then Mixtral as storage-bound workload — not by
   claiming theoretical resident faster than proven measurement.

## 9. Основной вывод

Главная архитектурная рекомендация — начать с единого **MemoryPlan** перед
созданием весов, а не расширять кэши спонтанно. Он строится из точного GGUF
инвентаря, реальных свободных VRAM/RAM, контекста/слотов и shape активного
batch, и выдает одну из предсказуемых альтернатив: resident, tiered,
reduce-slots/context/chunk, I/O-dependent или unsupported.

Основные приоритеты после обзора всех движков:

1. Один MemoryLedger: native Q4, f16/Q8 replicas, KV, workspace, attention
   scratch, graphs и pinned host pools — все в одном учете включая transient
   source+destination peak, а не только steady-state used.
2. Paged KV с **ленивым физическим выделением страниц**, не просто fixed pool
   весь forever ctx*slots (VMM where supported, buffer growth fallback).
3. Sparse weight utility **по байтам и по эпохам**, а не только LRU count:
   ready prefetch queue тоже ограничивается максимумом памяти, иначе Mixtral
   получает десятки ГиБ скрытых transfers.
4. LLM-native Q4 stays raw packed: не удваивать память f16/Q8 replicas, если
   для этого заранее не определена доступная часть рабочего бюджета.
5. GPU dense layer streaming при весе выше VRAM, resident модель-спина
   (embedding/head, norms, attention router and working state), double-buffer
   загрузки следующего layer до её forward с event-signed completion.
6. Per-forward admission with safe fallback to fewer slots/smaller batch,
   not mid-forward unresolved crash. Memory pressure освобождает графы и
   prefill workspace до того, как трогаются активные KV.
7. Windows without GDS: pinned bounded hotspots cuMemHostAlloc/HostRegister
   plus async OS read/AIO and CUDA-events, not Windows nonexistent API shortcut.
   DirectStorage исследовать separate interoperability proof, не делать вид,
   что это уже готовое решение.
8. Native Q4 int8 small-MMA and expert FFN paths follow later, only once
   plan demonstrates no hidden duplication or mid-forward allocation failure.
   For A2.7B all expert FFNs ~1.09 GiB can be VRAM resident; Mixtral 79.7GiB
   is an honest SSD-bound tier workload, not a cache avoidance problem.

Цель: модель большего размера запускается доступно и стабильно, без неожиданного
OOM между слоями, а цифры скорости считаются из measured resource traffic,
не иллюзии «у нас есть еще один кэш, значит весов стало меньше».


## 10. Статус реализации (Phase 23)

Уже сделано в первой итерации (с тестами и `verify.ps1`):

- `src/memplan.rs` + `tensorhive memory-plan` (text/JSON): inventory весов по
  компонентам из GGUF-заголовков без чтения payload, точные байты packed
  weights, per-expert bytes (суммарные по слоям / (layers × experts)), KV
  per-slot/pool, workspace-оценка и verdict. Есть unit-тесты формул KV/workspace
  и вердиктов.
- `Cuda::highwater_mb()` и единый учет: все Scratch (`ensure_batch_scratch`,
  `ensure_attn_scratch`, `ensure_scratch`, bf16 staging) теперь идут через
  `reserve`/`used`, освобождение возвращает accounting; transient пики видны
  в high-water (раньше scratch обходил `--vram-share`).
- `PrefetchWorker` ограничивает ready-очередь экспертов **байтами**
  (`budget.clamp(64 MiB, 2 GiB)`), а не 128 записями; счётчик `ready_bytes`
  учитывается при вставке/выдаче. Для Mixtral это предотвращает ready-буфер
  в десятки GiB.
- Убраны повторные `env::var`/`batch_supported()`-переборы с hot-path:
  `KernelTuning` и `batch_ok` считаются один раз при создании `Engine`.
- FwdBatch arena: все 13 буферов workspace выделены одним `DevBuf`-ареной
  (одно освобождение), а после большого prefill-чанка decode-малый batch
  заменяет workspace на decode-размер (`should_trim_workspace`), возвращая
  сотни MiB scores/probs. `TENSORHIVE_KEEP_BATCH_WORKSPACE` отключает trim.
- Эксперимент warp-per-row GEMV не дал ускорения на 7B (16.5 ms p50 в обеих
  схемах) и откатан.

Добавлено следующим шагом: prefix caching полных 16-токенных KV-блоков
(chain hash + token verification + refcount + LRU-вытеснение, автоматически в
`ContEngine`, отключается `TENSORHIVE_NO_PREFIX_CACHE`); тест
`prefix_cache_reuses_blocks_and_keeps_output` проверяет повторное
использование и совпадение текста; `cargo test --release` — 53 passed.

Следующее по плану памяти: lazy physical KV (VMM/fallback), один owner для
weight replicas (Q4/f16/Q8), zero-copy expert slices и byte-cost residency.
