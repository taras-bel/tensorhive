# tensorhive — машинные факты и методология (Arrow Lake / RTX 5090 / 64GB)

## WORKLOG.md — обязательная рабочая память (ПРАВИЛО ДЛЯ ВСЕХ СЕССИЙ)
- В корне лежит `WORKLOG.md` (в .gitignore, НИКОГДА не коммитить) — живой журнал
  исследования: текущие гипотезы, измерения, противоречия, конфигурации тестов,
  состояние инструментации, следующие шаги.
- **Записывать туда всё значимое по ходу работы**: каждое открытие, результат
  замера, отвергнутую гипотезу, изменение конфигурации — сразу, не в конце.
- **Перечитывать периодически**: в начале сессии, после context-compaction,
  при любой растерянности или перед тем как делать выводы — сначала читать WORKLOG.
- Перед завершением сессии — актуализировать состояние на момент остановки.
- Формат свободный, но держать разделы "следующие шаги" и "нерешённые противоречия"
  всегда актуальными.

## Аппаратная калибровка (измерено, не теория)
- Чистое VNNI-ядро q2_K: 58.5 GMAC/s/ядро, **1162 GMAC/s машина** (24 паралл. процесса)
- Production tiled GEMM: ~450-520 GMAC/s — упор в память/драйвер, НЕ в ALU
- AVX-VNNI есть, AVX-512 нет (avxvnni: true, avx512vnni: false)
- Диск NVMe: direct positioned reads 13.1 GB/s (8 потоков x 32MB), mmap demand-paging 6.9 GB/s
- Single-stream reads значительно медленнее — queue depth критична

## Модель dolphin-mixtral-8x22b-Q2_K (52.1GB НЕ помещается в 64GB RAM с системой)
- embd 6144, expert_ff 16384, 8 experts/top-2, 56 слоёв
- Эксперт = 109MB (gate/up Q2_K 33MB каждый, down Q3_K 43MB)
- Decode bytes/token all-miss: 12.2GB; routing почти UNIFORM (top-150/448 ключей = 49.7% массы)
- Предсказуемость routing слабая: static top-2 = 38.7%, prev-token = 36.9% (random 25%)
  → статистический prefetch НЕ окупается в disk-bound режиме
- Pagefile peak 27GB — машина swap'ит под давлением; RAM-copies tier вызывает thrashing
  при больших бюджетах (pressure_evict с floor 5GB/target 8GB теперь защищает)

## Потолки decode в disk-режиме
- bytes/token = (1 - gpu_hit_rate) × 112 × 109MB; gpu-hit ~35% → ~8GB → при 13GB/s потолок ~1.6 tok/s
- topk=1 (TENSORHIVE_TOPK_DECODE=1) halves bytes; измеренный выигрыш ~40% не 2x —
  есть фиксированный per-layer overhead floor ~10-18ms/слой (декомпозиция не завершена)

## Expert-upload потолок (qwen4exp, измерено 2026-12-19, submitbench/rb)
- positioned reads 700KB pieces: ~3.1GB/s/поток cache-cold, aggregate плато ~9GB/s
  (10 workers насыщают), cache-warm до 21-28GB/s — cache-state lottery доминирует
- per-miss service time ~500-700us read-bound, queue 100-300us — spin floor structural
- cudaMemcpyAsync submit ~19us host-cost/op; copy engine полностью сериален (x8 scaling
  на 10 streams); cudaMemcpyBatchAsync invalid argument на этом стеке — мёртв
- Все атаки на spin мертвы: prewarm/piece-parallel/parallel-reads/direct-DMA — см. WORKLOG

## CUDA/WDDM платформенные ограничения (измерено 2026-12-19)
- **cudaHostRegister НЕ работает на file-backed mmap** — rc=2 (out of memory) при любом
  размере 1-256MB и обоих флагах (default/portable); anonymous VirtualAlloc регистрируется
  нормально. Direct-DMA из mmap мёртв как класс — staged read в pinned slot неизбежен.
- Registered anon memory DMA = pinned скорость (49.9 vs 49.5 GB/s, copy engine gen5);
  unregistered pageable — 9.5 GB/s bounce-buffer. Регистрация дешёвая: 2GB за 5.4ms.
- cudaMalloc/Free пара 300-800us на WDDM — пулы обязательны для churn-нагрузок.
- Пустой kernel launch 12.6us stream-serial immediate; CUDA graphs: ~10us фикс +
  marginal per-node зависящий от grid: 1.26us (grid 32) → 3.2 (512) → 15-20us (2048).

## Методологические ловушки
- llama-bench pp-числа НЕВОСПРОИЗВОДИМЫ честным AVX2 compute — использовать llama-cli
- Windows cargo: mtime source-файлов после python-write может не обновляться —
  touch перед rebuild, проверять timestamp exe
- exe заблокирован во время прогонов — сборка падает на link молча-ish
- bench warmup-pass загаживает [prof] счётчики: делить на 2 для per-pass

## Текущее состояние (commit после acaab24)
- prefill 8.2 tok/s (270 tok), decode ~0.5-1 tok/s disk-bound, batch prefill по умолчанию
- greedy batch == sequential валидировано

## Measure-first результаты (2026-07, harnesses в examples/, replay в tools/replay.py)
- Диск: overlapped unbuffered на aged модели = **13.4 GB/s** плато от 2 потоков (QD knee ~4-8);
  sync-per-thread паттерн только 8 GB/s при t8 — overlapped обязателен в direct-read queue
- CPU lane: ~7 GB/s/ядро serial q2k dots; команда 8 ядер 55 GB/s чисто, **36 GB/s под memory-контеншн**
  (contention tax ~35%, конвергентно binarius 41→32); 24 физических ядра (HT нет)
- CPU vs disk на 109MB эксперте: ~3ms команда vs ~8.1ms чтение — CPU lane выигрывает у RAM-resident misses
- Replay (эталонные политики MoE-Infinity на наших трейсах, tools/replay.py):
  **LCNU #1 online** (36.8% @112 слотов, 62.8% @224); LRU=0% при 0.5x cyclic working set —
  cyclic-scan death воспроизведён на Mixtral; StaticOracle ceiling 35.7% @112 — frequency placement ограничен;
  Belady 82% @224 — prediction upside существует (kNN-warming кандидат)
- exp(H) per-layer mean 7.32/8 — роутинг близок к uniform per-layer; equal-split sizing допустим
- P(same expert next token|same layer) = 0.369 vs 0.125 baseline — temporal locality сильная
- Cost-model: traffic = (1-hit)×112×109MB; при hit 63% → 4.5GB/tok → диск 340ms@13.4GB/s
- Трейс recorder: TENSORHIVE_ROUTE_LOG2=path (v2, P/D mode per слой); v1 legacy = TENSORHIVE_ROUTE_LOG

## IO-подсистема экспертов (измерено 2024-12-16, zero-copy overlapped)
- **First-touch page faults: ~30ms на 109MB эксперт** (copy в fresh pages 2.75 GB/s vs recycled 12.5)
  → AlignedBytes pool с size-class recycling в tier.rs; освобождённые матрицы НЕ отдаются ОС
- **Copy-дизайн утраивает memory traffic**: DMA write + copy read + copy write = 45GB/s при диске 15GB/s
  (команда ядер даёт 36-55) → zero-copy: DMA пишет прямо в финальное хранилище, обязательно
- **Windows overlapped IO: hEvent обязателен** — при hEvent=NULL и нескольких in-flight IO на одном
  handle GetOverlappedResult просыпается на сигнал ЛЮБОЙ операции → premature harvest, гонки,
  corruption на chunk-границах, недетерминированный, проявляется только при memory reuse
- **Sequential locality важнее queue depth**: random 27MB blocks 1.89 GB/s vs sequential stream 15.6
  на одном потоке/handle — handles/threads почти не добавляют
- Per-request kernel overhead: кривая chunk-size c1024=5.1, c2048=6.5, c4096=8.4, c8192=9.7,
  c16384=10.7, c32768=10.8 GB/s (production shape, examples/ovlbench.rs)
- Дефолты: TENSORHIVE_IO_CHUNK_KB=16384, TENSORHIVE_IO_DEPTH=3; TENSORHIVE_IO_MODE=sync для A/B
- Валидация обязательна: examples/ovlvalid.rs — byte-identity vs mmap (ловушка: недетерминизм,
  гонять повторно и под memory reuse)

## Результаты политик кэша (A/B production, 2024-12-16)
- LCNU victim selection: НЕЙТРАЛЕН при текущих размерах кэша (0.66/0.70 vs 0.71/0.76 tok/s baseline)
  — victim-политика не bottleneck, bandwidth является. Оставлено (теоретически выигрывает при
  больших кэшах по replay), но дальше не гнаться
- hit-rate ~43% при 8GB VRAM кэше инсенситивен к victim policy — подтверждено измерением

## Сессия 2 результаты (2024-12-16/17, commit после 0639694)
- **Bandwidth scaling law — ГЛАВНЫЙ факт машины**: streaming bandwidth при 24 потоках
  зависит от размера cycling working set: 53 GB/s @4.4GB → 35 @17.5GB → **28 @30.6GB**
  (examples/bigfootprobe.rs). Production compute phases идут ровно на этом потолке —
  никакого "production-context interference" нет, стена в самой памятной системе (4KB pages:
  TLB/page-walk + DRAM-фрагментация). Одна contiguous arena возвращает ~20% (29.7 vs 24.2)
- DRAM peak probe (2GB): 90 GB/s @24t — недостижимо при реальном footprint; sustained ~50
- **UVA kernel-read по PCIe: 8.2 GB/s** (gemv по host-pinned памяти) — тупик, как у moe-l2;
  copy-engine HtoD при этом 54.8 GB/s gen5 x16 — но kernel-reads не достигают этой скорости
- Large pages (2MB) — теоретическое лечение footprint scaling, заблокировано
  SeLockMemoryPrivilege (error 1314); требует admin-действия пользователя
- ramtier (anon copies 30.6GB): overcommit с WDDM backing — на этой машине хуже page-cache zc,
  default OFF; eviction-fix важен: pressure_evict самоуничтожал тир (1.33ms/слой resolve)
- n-gram speculative decode: мёртв в bandwidth-bound режиме — distinct-expert inflation
  (~3.3x traffic при uniform routing, batch=4) не окупается acceptance ~1.9x;
  плюс prompt-lookup не находит драфтов на короткой креативной генерации
- decode стабильно 4.3-5.4 tok/s (variance от machine state, не контролируется полностью)

- **Popularity-aware static placement (крупный выигрыш сессии)**: per-layer routing НЕ плоский —
  top-3 эксперта слоя покрывают 53-58% decode-визитов. Cross-prompt перенос merged-таблицы 47-52%
  (rotation = uniform 37.5%). Production-verified: hit-rate 52.8% vs 37.7% rotation, misses/token
  упали с 35.4 до 26.9. Таблица persistent (`<model>.gguf.pop` рядом с моделью), self-improving:
  каждая генерация докручивает статистику под реальное usage; aging halve-on-overflow.
  Arena-tier: contiguous allocation implemented (+20-25% bandwidth в probe при 30GB footprint),
  large-pages поддержка (MEM_LARGE_PAGES с silent fallback, docs/large-pages.md) — но на этой
  машине zc-mmap всё равно быстрее: анонимная память поддаётся memory compression и commit-pressure,
  файловые страницы — нет. Tier остаётся opt-in (TENSORHIVE_RAMTIER=1) и является носителем
  large-pages, если пользователь выдаст SeLockMemoryPrivilege — главный непроверенный рычаг (+60%
  потенциально по scaling-кривой 28→45+ GB/s)


## Large pages — ПОДТВЕРЖДЕНО (2024-12-17, post-privilege)
- **TLB-теория доказана: streaming bandwidth 28→58 GB/s** на 30GB footprint при 2MB страницах
  (compute phases gateup 66MB@1.14ms, down 43MB@0.76ms). cpu1-layer cost 2.29ms vs 2.63-5.49
- cpu1 hit-rate популярности + large pages: decode 4.6-5.6 tok/s tier vs 4.0-4.6 zc (interleaved pairs)
- Large-page tier теперь ДЕФОЛТ при наличии привилегии (probe в large_pages_available);
  non-pageable memory убивает compression/pagefile lottery by construction
- Ловушки внедрения: (1) право нужно АКТИВИРОВАТЬ в токене процесса AdjustTokenPrivileges —
  назначения в secpol недостаточно; (2) MEM_LARGE_PAGES требует размер кратный GetLargePageMinimum
  (иначе err 87); (3) права вступают в токен только при логине — reboot обязателен;
  (4) python ctypes.windll НЕ сохраняет LastError — все python-замеры err-кодов мусор;
  (5) whoami в bash = GNU coreutils, не Windows — проверки токена через него невалидны
- tools/grant-large-pages.ps1 — автоматическое назначение права через LSA (проверено, работает)
- НОВЫЙ ГЛАВНЫЙ BOTTLENECK: per-token ~195ms при expert-path лишь ~73ms — ~120ms вне expert
  compute (~2ms/слой): attention/router/sync/launch overhead — следующая цель


## Сессия 3 результаты (2024-12-17, commits 0e1fca0..680ef37)
- **dp4a v2 gemv kernels (Q2_K/Q3_K/Q5_K)**: warp-per-row, dp4a против q8-активаций —
  470/683/951 GB/s против 65-480 float fallback; gpu-chain execution 25→13.5ms/токен.
  Ловушка q3k: hmask 32 байта, не 64 (halves кодируются в БИТАХ); row stride 110 не
  4-aligned — нужны 16-битные assembly loads как в q6k. Новые kernel'ы надо добавлять
  в explicit kernel-load list в cuda.rs, иначе молча не грузятся
- **Decode decomposition (TENSORHIVE_TIME_FWD=1, per-token [tok] print)**: loop ~142ms =
  chain ~10 + dl 18-23 + moe 107-140 — moe host время доминирует; pipeline-латентность
  WDDM ~0.9ms/слой была главной ловушкой drain'ов (cudaSetDeviceFlags(ScheduleSpin) +
  stream flush + pinned download staging помогли частично, 5.0→5.5)
- **CPU kernel throughput-bound**: dot_q2k_q8k single-core 5.59 GB/s DRAM-streaming ==
  5.71 hot-cache — память НЕ виновата, kernel dependency-bound; rows4 interleave +21%
  single-core но НЕЙТРАЛЕН в parallel production (интегрирован, безвреден);
  dense-load single-core 29.7 GB/s — per-core память может больше, чем kernel ест
- **Parallel scaling не лечится**: 24 потока при 30GB footprint ~45-55 GB/s — потолок
  памятной системы при compute-паттерне; 8/12/16 потоков ХУЖЕ (32-38); linear streaming
  без compute достигает 91 GB/s даже при 30GB — взаимодействие compute+memory неизученно
- **UVA/Pcie dead ends измерены окончательно**: kernel-reads host памяти 8.2 GB/s;
  copy-engine из registered large pages 54-55 GB/s СОЛО (cudaHostRegister 30GB работает!),
  но ~15 GB/s конкурентно с CPU compute — split-compute (TENSORHIVE_SPLIT=1, реализован
  полностью: ring, events, registration) net-negative — copy engine голодает под
  memory pressure CPU lane. НЕ возвращаться без смены железа/драйверов
- **МЕТРИКА**: stderr "[+] N tokens in Ts" включает prefill — decode никогда не деградировал,
  это была иллюзия смешанной метрики; теперь печатается prefill/decode-sum раздельно;
  decode пошёл 0.71 → ~8 tok/s за всю историю проекта
- **PREFILL RAM-TIER FIX (крупный)**: batch expert resolution консультирует ram_experts
  ПЕРВЫМ — раньше prefill переписывал arena-резидентных экспертов в свежие анонимные
  копии под тем memory pressure, что сама arena создаёт — prefill 9-токен промпта
  21.8→7.7s, decode 8.4 tok/s в той же конфигурации
- zc-vs-tier A/B в warm steady state: tier decode 128ms/токен vs zc 156ms, prefill
  теперь comparable — tier строго лучше после фикса


## Сессия 3 результаты (2024-12-16, commit 2cbdb34)
- **Prefill GPU-offload VRAM-resident экспертов — крупнейший prefill-выигрыш**: batch-путь игнорировал
  gpu_experts — каждый resident-эксперт перечитывался с диска (страницы выброшены при размещении)
  и считался на CPU при простаивающем GPU (~40-47% всей prefill-работы). Теперь dp4a-цепочки
  резидентов enqueue'ятся на device прямо из batch norm-буфера ДО начала CPU-загрузки промахов,
  результаты копятся в device ff-slab, CPU-вклад мержится device-side (без host round-trip).
  Короткий промпт: prefill-moe compute 3066→1113ms, expert loads 418→250, prefill 4.8→2.9s
- **Routing 65x**: batch-роутер шёл через gpu.matvec — sync+download на каждый из batch×56 вызовов
  (~0.26ms каждый); плюс f32-fallback dequant по одному скаляру (block_size 1). Теперь один
  параллельный проход на слой с прямыми simd-dot: 4591→70ms на 322-токен промпте
- **Multi-token row kernels** (dot_q2k_q8k_multi/q3k): shared weight-decode для узких batch-ширин
- Width histogram prefill (короткий промпт): ширины 1-4 доминируют; длинный — width 8+ tiled
- **ЛОВУШКА: gpu.matvec для мелких матриц — всегда проверять sync-стоимость round-trip**
- Оставшееся на длинном промпте (322 tok, prefill 28.4s): compute-ish 10.8s (CPU tiled, теоретический
  пол ~1.3s при 500 GMAC/s — разрыв 8x не объяснён), attn-enqueue 8.8s (не декомпозирован),
  resolve 6.6s (большей частью backpressure enqueue'а GPU-цепочек — per-token chains перечитывают
  веса width× раз; batched dp4a GEMM для экспертов был бы структурным ответом)


## Сессия 3 результаты (batchv3 token-grouped GPU expert chains, commit 349e985)
- **gemv_q2_k_batchv3/gemv_q3_k_batchv3**: warp-per-row CUDA kernels, токены группами по 4,
  каждый суперблок весов загружается и декодируется ОДИН раз на строку независимо от ширины;
  fp32-порядок аккумуляции совпадает с single-token dp4a (max_rel 1e-5), опциональный device
  token-index массив собирает разбросанные routed-строки эксперта без host round-trip
- Batch MoE pass: norm slab квантуется 1 раз на слой в dedicated q8n, все hit-эксперты получают
  idx/wgt одним upload'ом, 5 launches на эксперт независимо от ширины (gate, up, silu_batch, down,
  scatter_axpy). TENSORHIVE_NO_BATCHV3=1 — A/B fallback на per-token цепочки
- **Stress-prompt (290 tok, routing collapse): prefill 20.9→15.9s, moe-resolve 6.2→0.37s**
- ЛОВУШКА arity: CUDA kernels с разным числом аргументов в одном launch-пути — лишние entries
  в kernelParams не читаются, НЕДОСТАЮЩИЕ = UB/segfault. batchv3 имеет 10-й аргумент tidx —
  передавать всегда
- ЛОВУШКА env: TENSORHIVE_EXPERT_GPU_MB НЕ существует — бюджет задаётся CLI --expert-cache-mb
  (default 512MB!). Замеры без флага меряют не то
- MAXT=256 cap в tiled activation workspace: routing collapse на повторяющихся промптах даёт
  width >256 → chunking на уровне ordered (веса перечитываются per chunk, редкий outlier)
- decode regression check: 117ms/токен (8.5 tok/s), когерентность на длинной генерации сохранена
- Оставшийся фронт: compute-ish CPU-пути ~11.5s vs compute-floor ~3s (tiled gemm внутренности:
  per-task utmp vec, TLS zeroing, byte-unpack); attn-enqueue 2-3s (q5k output proj всё ещё
  per-token fallback — batchv3 для q5k не написан); prompt 290 tok prefill 15.9s

## Языковые ограничения проекта (указание пользователя)
- Разработка ТОЛЬКО на: Rust, C, C++, CUDA, C#, F#, CPython (free-threaded/no-GIL), Assembler
- Python-патч-скрипты (patch_*.py стиль) НЕ использовать — правки через edit tool или
  инструменты на разрешённых языках
- Аналитические скрипты (replay, бенчи-парсинг): CPython no-GIL или Rust-примеры
- В одном репо может быть несколько языков одновременно — это нормально и приветствуется:
  каждую часть писать на том языке, где она выгоднее по скорости с учётом библиотек/экосистемы

## Сессия 4 результата (prefill drain hunt, commit после 3fb4796)
- **cudaHostRegister 33GB arena — скрытый одноразовый налог 1.4-1.6s на первый sync**:
  регистрация запускалась безусловно на первом MoE-слое, даже когда ни один эксперт не
  достигал wide-offload ширины. Device-wide paging стоимость всплывала в первом downstream
  stream sync и не принадлежала ни одной фазе — невидима во всех фазовых счётчиках.
  Теперь defer до первого реально широкого эксперта
- **Методология sync-бисекции (TENSORHIVE_DDL_PROBE)**: sync_dev пробы на границах секций —
  единственный рабочий способ атрибуции stream-backlog. Двойной download подряд разделяет
  fixed-cost sync (~0.05ms — дёшево) от work-waiting
- **Консервация стоимости при удалении sync'ов**: устранение sync-патологии ПЕРЕМЕЩАЕТ
  ожидание в следующую sync-точку (whack-a-mole) — оценивать только по total prefill
- **Merge sync batching**: per-token синхронные cuMemcpy в device-merge = batch полных
  stream-drain'ов на слой (504 sync'а на width-9 prefill, ~1.8s). Один contiguous
  upload + один wide axpy на слой — фикс
- **Attention-weight preload при старте** (4 параллельных потока, overlap с disk-bound
  ramtier fill): attn-enqueue 1230→15ms при width 9. Ленивая загрузка по первому
  использованию — pageable cuMemcpy внутри attention-сегмента, фиксированная цена
  независимо от ширины батча
- Итог: 9-токен prefill 3.9→0.8s; натуральный 334tok prefill fastest 12.9s / full 15.7s
- ЛОВУШКА: phase-events (evt_ms) в host-bound режиме меряют GPU idle gaps — НЕ чистое
  GPU-время; интерпретировать только после устранения host-блокировок
- **МЕТРИКА длинных прогонов ненадёжна**: identical long-prefill configs измерены 12.9s и 24.9s
  в одинаковой конфигурации (gpuw-wall 3241 vs 7150 — GPU chain execution time itself varies 2x).
  Машина деградирует под серией прогонов (thermals/memory pressure accumulation).
  A/B выводы по long-prefill требуют interleaved повторов; узкий prefill (9tok) стабилен

## MMQ tensor-core интеграция (2026-12-17, сессия 10) — крупнейший prefill-выигрыш
- Вендоренные llama.cpp MMQ kernels живут в src/cuda/mmq/ (MIT, ATTRIBUTION.md);
  slim instantiation src/cuda/mmq-slim.cu → mmq.ptx через build.rs (nvcc -ptx -arch=compute_80,
  compute_80 PTX JIT-ится на sm_120). q2_K=ggml_type10, q3_K=ggml_type11 в mangled names.
- Rust launchers в cuda.rs: mmq_q2k/mmq_q3k/mmq_quantize_d2s6/mmq_quantize_d4.
  Критично: cuFuncSetAttribute(f, 8, 64*1024) обязателен — дефолтный 48KB static
  лимит sm_120 молча-ish отвергает launches (CUresult=1). Shared: q2k nbs_x=128·100·4,
  q3k 128·84·4 (sram stride таблица mmq-config.cuh).
- Activation layouts НЕ взаимозаменяемы: q2_K consumers читают D2S6 (half scales per-64
  + sums per-16), q3_K читают D4 (float scale per-32, без sums — у q3_K нет min-терма).
  Таблица upstream: quantize.cu mmq_get_q8_1_ds_layout().
- Интеграция в ОБОИХ chain'ах batchv3: VRAM-hit и wide-miss offload — wide-miss
  это большинство prefill compute. Dispatch при width>=8 за TENSORHIVE_MMQ=1.
- Output planes НЕ нужно padding'ить под tile width: kernel маскирует запись
  (col_high=min(col_low+J, ncols_dst)).
- Validate: examples/mmqvalid.rs — dense + ids-gather + q3k, reference обязан
  использовать quantized-dequantized активации (сравнение с fp32-сырыми = phantom FAIL ~20%).
- Измерено (interleaved A/B, 4029-tok prefill, all-resident compute-bound):
  q2k-only gate/up: 391s→177s (2.2x); +q3k down: 350s→90s (**3.9x**), greedy output bit-identical.
- Chain-time model width~1000: dp4a 30+30+30ms → mmq 5+5+7ms — expert compute
  почти весь critical path в compute-bound prefill; после MMQ квантизация/silu/scatter/attention
  становятся следующимом.

## MMQ tensor-core post-integration findings (2024-12-17, commits 81b5fa4..c616915)
- MMQ prefill speedup ratio is 4-7x machine-state-dependent (dp4a baseline far
  more sensitive to host memory contention); absolute times not portable across
  sessions — only same-session ratios are meaningful
- CUDA-event phase timings ([prof] step_gpu qkv/down) measure STREAM time
  including idle — on a host-starved stream they are NOT kernel cost.
  Dense attention MMQ (q5_K+DS4 implemented, fully validated) moved nothing:
  proof that qkv/oproj phases were never compute. Never optimize phase-times.
- Validation metric trap (second instance, now in design doc): fp16 activation
  scale noise amplified by output cancellation — use RSS-of-products denominator
- Prefill decomposition puzzle (4K prompt, chunk 1024, ~30s wall): gpuw expert
  chain GPU-execution total only 1.3s, DMA upload 33.6GB but copy-engine time
  trivial, host MoE resolution+compute ~5s, attention enqueue negligible —
  over 60% of wall unaccounted by existing counters. Per-layer pipeline drains
  (hit-chain sync_stream, norm-download sync) are prime suspects; chunk width
  scaling (512→1024 = 30% win) implies per-chunk fixed costs dominate.
  NEXT: instrument host walltime inside the MoE section per phase, or test
  TENSORHIVE_HITCHAIN_NOSYNC experiment (added this session).
- TENSORHIVE_PREFILL_CHUNK default now 1024; 2048 degenerates 6x for unknown
  reasons — capacity interaction uninvestigated

## Сессия 4 — prefetch-ahead pipeline (2024-12-17, commit b1cb0b3)
- **КЛЮЧЕВАЯ РЕСТРУКТУРА PREFILL**: стена была host-side сериализация, не compute.
  Каждый слой стримил эксперты только после routing'а ЭТОГО слоя — copy engine и
  compute stream никогда не overlapped'ись: per-layer wall = routing+streaming+compute+drain.
- Решение (по образцу Strata lm_run): ring slab NSLOTS=2 слота по ~1GB; pass i пишет слот
  i%NSLOTS; copy stream ждёт chain-end event последнего пользователя слота (device-side,
  без host); во время wide-offload pass'а i эксперты pass'а i+1 разрешаются (дёшево —
  arena/mmap lookups) и копии enqueue'ятся СРАЗУ в следующий слот — copy engine стримит
  L+1 пока L считается. Consumption пропускает upload — только stream_wait на persistent
  per-expert copy event.
- Результат (горячая машина 88°C, throttle ~5x): prefill probe-промпта 1476 tok
  18.1s → 7.5s; hit-chain секция 1.4-4.3s → **12ms**, wide-offload 3.0-3.4s → **161ms**,
  pref hit 297/302 streaming-копий.
- **hit-chain drain убран правильно**: sync защищал только lifetime host idx/wgt массивов
  для async uploads — теперь engine-level keepalive (gpuw_idx_keepalive), очищается на
  входе следующего слоя (уже после norm-download drain). Тот же latent use-after-free
  был и в wide-miss пути — исправлен там же. TENSORHIVE_HITCHAIN_SYNC восстанавливает drain.
- Оставшиеся bottleneck'и по декомпозиции: (1) warmup слоя-0 ~2.5s — slab alloc +
  arena registration + первая серийная streaming без prefetch + cudaMalloc storm —
  лечится prefetch'ем слоя-0 во время загрузки модели; (2) steady-state ~55-70ms/слой-pass
  — уже kernel-bound, дальше только kernel-оптимизации (MMQ efficiency vs width);
  (3) norm-download lockstep ~4ms/слой — fundamental dependency, цена мала.
- examples/pfvalid.rs — бит-валидация numerics (checksum logits fingerprint, prefetch
  on/off обязан совпадать — execution order неизменен). На degraded машине VRAM-аллокации
  flaky — валидация после reboot.
- ЛОВУШКИ: ring требует slab >= 2GB (TENSORHIVE_GPU_OFFLOAD_SLAB_MB=2048+), иначе fallback
  на старое поведение; slot_bytes должен покрывать худший слой (~872MB при нуле static);
  prefetch gated xs.len()>=64 (decode не затрагивается); TENSORHIVE_NO_PREFETCH для A/B.


## Сессия 5 — bottleneck reversal (2024-12-17): GPU starved, стена в fault-bound streaming

- **nvidia-smi под нагрузкой prefill: SM util 1%, power 37W** — GPU почти пустой.
  Kernel-efficiency гипотезы мертвы для prefill до устранения starvation.
- **Streaming rate production: 3.05 GB/s** (35.9 GB/pass за 11.8s при c2048).
  Потолки: disk 13.4, copy engine 54, mmap single-thread fault 1.6 GB/s.
- **Parallel mmap faulting scales** (examples/faultprobe.rs): 1t 1.61 / 4t 8.62 / 8t 10.51 GB/s —
  warming threads законный рычаг; TENSORHIVE_WARM_THREADS (default 6), TENSORHIVE_NO_WARM off-switch.
- Re-streaming тёплых страниц почти бесплатен: c4096 == c2048 (single-pass не помогает) —
  цена стриминга в COLD first-touch уникальных байт, не в объёме. Layer-major мёртв.
- VRAM planes: scores/probs capped at TENSORHIVE_ATTN_SCAP (default 64) rows; wide attention
  sub-batched через cublas — scap256 быстрее scap64 на ~3s/prompt (interleaved).
  flash fp32-scalar на wide катастрофичен (+25s) — не форсить.
- chunk optimum c2048; slab optimum 2048MB (4096 хуже — cache squeeze);
  cache extremes 4G→58s vs 15.5G→28s — резидентность важна, но marginal в рабочей зоне.
- Noise discipline: машина троттлит ВСЕГДА (охлаждение не справляется, пользовательское
  ограничение) — noise band ±3s на полном prefill; только interleaved A/B median-of-3.

## GUI + universal models (2026-12-17/18, commits 7665b67..) — сессия 11
- **gemma3 полностью поддержан** (5 одновременных отличий от llama-семейства, факты из
  llama.cpp source не HF): sandwich norms (post-norm ДО residual), embedding scale sqrt(embd)
  runtime, exact-erf gelu, per-layer rope theta (local 10k/global 1M, global il%6==5),
  sliding window 512. Валидация: "Water is made of hydrogen and oxygen atoms." посимвольно
  == llama-completion CPU+GPU. Методология numpy-bisect в /tmp/gguf_numpy.py + cmp_multi.py.
- **Tauri+SolidJS GUI** (mobile/) — chat-first LM Studio style. Ключевые решения:
  шаблоны чата рендерятся клиентом и постятся в /v1/completions (serve уже имел stop-strings
  и raw-prompt passthrough — tensorhive пересобирать не надо); serve получил permissive CORS
  (webview origin != 127.0.0.1); scan GGUF читает tokenizer.chat_template из метаданных —
  ВАЖНО: dolphin-mixtral реально ChatML а не [INST], filename-эвристики ошибаются;
  multi-part GGUF схлопываются к part-1; engine spawn с free-port scan (осиротевшие serve
  не блокируют); download resume byte-identical через Range/206 проверку (cargo test).
- **Prefix cache теперь покрывает generated tokens** — раньше registration обрывалась на
  границе prompt, в multi-turn чате ответы ассистента re-prefill'ились каждый ход.
  Фикс: cache_completed_prompt_blocks вызывается и для decode-региона (history уже
  содержит generated ids, kv.len — естественная граница forwarded). Тест
  chat_followup_reuses_prefix: turn2 prompt 64tok -> prefill 16 (75% reuse), output
  бит-в-бит cache-disabled референсу. Инвариант пула: free+cached==total (блоки в кэше
  не leaked — evict при давлении в grow_seq).
- ЛОВУШКИ сессии: (1) cargo test НЕ компилировался с gemma3 — unit-test в cuda.rs не получил
  win-параметр attn_paged_batch, lib при этом собиралась; (2) heredoc в exec съедает один
  уровень backslash-escaping — патчи с \n в строках писать без backslashes или через write tool;
  (3) GPU-тесты cont.rs флейкают под cargo test parallelism — VRAM-конкуренция 7B-контекстов
  + process-wide env mutations (TENSORHIVE_ATTN и др.) — прогонять отдельно или -test-threads=1;
  (4) python на Windows не понимает /tmp пути git-bash — использовать C:/Users/user/AppData/Local/Temp.

## Правило ведения роадмапа (обязательное, добавлено пользователем)
- При работе по docs/TENSORHIVE-ROADMAP-RU.txt ПЕРИОДИЧЕСКИ сверяться с ним и
  отмечать статус прямо в документе: что выполнено (коммит, дата), что проверено
  (имя теста/лога/команды), что частично, что не проверено и почему.
- Не объявлять задачу выполненной без воспроизводимого доказательства;
  диагностические копии и временные флаги не считаются исправлением.
- Статусы обновлять в той же ветке работы, коммитить вместе с исправлениями.

## Критическая находка: expert_weights_norm для mixtral-gguf (2024-12-18)
- GGUF mixtral-семейства от llama.cpp несут arch "llama" (отдельной mixtral-архитектуры
  в gguf НЕТ), ключи экспертов в namespace llama.* — fallback `arch=="mixtral"` для них
  мёртв. Проверять expert_weights_norm фактическое значение пробником, не по коду
- Эталон: HF/mistral-inference/llama.cpp ВСЕ нормируют top-k веса к сумме 1; при
  uniform-роутинге raw-веса дают ~25% эталонного MoE-вклада — модель работает (residual
  доминирует), но деградирует в повторения заметно быстрее; KL между режимами ~5.9
- Регресс-валидация logits-diff бессильна, когда эталон сам сломан той же ошибкой —
  нужна внешняя сверка (llama-cli greedy continuation, CPU, -ngl 0)
- РЕСУРСЫ: не запускать два тяжёлых прогона параллельно — машина уходит в swap
  (52GB модель x2 процесса + 24 потока каждый); llama-cli на полной модели ~0.7 tok/s

## qwen4exp engine (2026-07, commits 4221718..fe3ae46) — машинные факты
- **env-lock convoy**: std::env::var_os в hot path (dot_q8 per-row) — глобальная блокировка
  stdlib на Windows убивала parallel int kernels в 12-470x. Кэшировать env в OnceLock ВЕЗДЕ.
- **field order = drop order в Rust**: CUDA-буферы и cache должны дропаться ДО контекста —
  иначе flaky segfault на teardown, проявляется только при некоторых состояниях машины.
- **llama-server CUDA-сборки держит VRAM даже с -ngl 0** — убивать перед любыми замерами,
  иначе бюджеты/скорость плывут (9.3GB обнаружено занятым).
- MoE GPU decode: cost = host-side launches (~14us каждый на WDDM, 2160 launches/токен
  в moe!) + miss uploads (pageable cudaMemcpy ~1.8GB/s); GPU execution только 3ms/токен.
  Плато без CUDA graphs: ~5.5-5.9 tok/s на этой машине.
- pinned-staging workers: нейтрально/хуже — host memcpy конкурирует за DRAM bandwidth.
  Несколько pageable-copy workers не масштабируются (driver staging serialization).
- hit-rate в коротких тестах working-set-limited, не capacity — мерить на 64+ токенах.
- Улучшения в порядке приоритета: CUDA graphs per-layer chains > batch prefill GEMM >
  quantize hoisting > cudaHostRegister экспертов.

## qwen4exp сессия auto-prewarm (2026-07, commits f601d15..023575d)
- **Auto-prewarm scale-to-fill = главный выигрыш проекта: decode 64.2-64.9 tok/s
  sustained** (baseline 45-49; strata parity 79.65 — gap 1.63x → 1.23x)
- Механика: dynamic budget был ~19.5GB но prewarm top-128=5120 заполнял лишь
  ~10GB — пустая VRAM; routing tail за top-128 тяжелее заявленных 1.5%.
  dyn_cap = 0.8*budget/per_expert_bytes/n_layer clamp(32,256), drain unbounded
- hit-rate счётчик мёртв как метрика — загрязнён prewarm admissions (misses
  в статистике это в основном first-touch prewarm, не demand)
- Spin полностью убит (0.0ms), GPU busy 85-90% — starvation решена;
  bottleneck теперь kernel time, node-floor dominated (9-12us/узел serial)
- Q06/WV/devres/cache-политики больше не perf-релевантны — не воскрешать
- Следующая задача: expert chain fusion (phaseA+silu, phaseB+combine),
  спецификация в WORKLOG.md — ожидание 1.6-2.4ms/token к parity

## qwen4exp сессия fusion (2026-07, commits 9c3a396..9f41ec7)
- **Expert chain fusion (9c3a396)**: exp_downcomb (down+combine, per-expert outputs
  больше не материализуются) + exp_phasea_q4k merge. 8 узлов → 4-5. chainbench:
  76.9→46.1us/слой. ABBAx2: 51.63/39.37 → 68.67/86.16 tok/s. ids байт-идентичны.
  Env gates: TENSORHIVE_Q4_NOPHASEA/NODOWNCOMB
- **Dense fusion + sampler (9f41ec7)**: gemv2_q8_0_q8 (qkv+beta merge) + gemv2_f32
  (router+shexp merge) — оба bitwise-replicated, gate TENSORHIVE_Q4_NODENSEFUSE.
  sampler top-k heap: 1.65→0.31ms/tok
- **Методология: циклический greedy bench ЗАВЫШАЕТ цифры** (99-101 tok/s) — реальная
  генерация 51-68. Проверять на real prompt temp0.7. hit-rate инвертирован (bench
  75% vs real 98%). GPU SM util 1-2% — decode latency-bound, не occupancy
- Каждая сериализационная граница 7-11us независимо от размера kernel (chainbench)
- chain window/слой ~135-150us при ~46MB memory work — 2x overhead запас остаётся
- Машинные аномалии экстремальны: однажды 2.82 tok/s uniform slowdown, не воспроизвелось

## qwen4exp сессия q8v2+epilogue (2026-07, commit a0023f5)
- **q8_0 v2 vectorization ИЗМЕРЕННО МЁРТВА** (q8bench.cu в C:\Users\user): splitk v1
  уже memory-bound на больших shapes (qkv 1300+GB/s L2-assisted, v2naive ±5%);
  мелкие shapes latency-floor 128-276GB/s. Не воскрешать — нет там выигрыша
- ssm_out+combine epilogue fusion: kernel-level verified (+1.25us vs ~10-15us узла),
  ids байт-идентичны. Для эффектов <8% — ТОЛЬКО kernel-level изоляция + ids gate
- **ТЕРМАЛЬНЫЙ ДРЕЙФ — главная методологическая ловушка машины**: в sustained серии
  монотонная деградация 80→73 tok/s независимо от конфига; end-to-end ABBA не
  разрешает эффекты <8%. Рецепт: n=100 короткие прогоны, плотное чередование,
  kernel-level изоляция для мелких эффектов
- Не мерить nvcc-bench параллельно с generation — числа мусор
- real generation на выходе сессии: ~75 tok/s (temp0.7 rp1.0), hit 90%
- Следующий большой рычаг: rslv+moe spin 1.3-3.2ms/tok (miss latency в критическом
  пути) — спецификация в WORKLOG хвосте

## qwen4exp сессия inline+devres (2026-07-24, commit 7b59146)
- write_value32 РАБОТАЕТ на pinned host memory в этом WDDM стеке (pinflagprobe):
  copies+sync_stream 54us, copies+writeflag+spin 101us hot-loop для 3x700KB
- Upload worker roundtrip стоит ~750us discovery→completion (400us Windows
  thread wakeup при core parking + 350us batched svc) — inline admission
  (7b59146) устраняет, но end-to-end эффект мал: upload latency УЖЕ перекрыт
- **devres корректен (mixflag fix работает, ids байт-идентичны) но МЕДЛЕННЕЕ
  host mode: 52.2 vs 64.7 dense ABBA** — +3 узла/слой сериализации + watcher
  miss-path. НЕ дефолтить.
- Структурная истина decode: chain 5.7+exp 5.0ms GPU-serialized kernels —
  host полностью перекрыт в обоих режимах. spin/rslv мертвы как perf-задачи
  окончательно. Рычаги: WINDOWS multi-token (2x класс), megafusion (20-30%).
- Ловушка валидации: старый ids_ref не воспроизводится cross-сессия —
  fragile fork позиция 2. Использовать same-binary A/B reference.
