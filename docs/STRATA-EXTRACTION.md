# Strata engine — полное извлечение механизмов (2025-07, для переноса в tensorhive)

> Поправка для замера 79.49 tok/s: это описание ветки q4lite, а не доказанный
> профиль запущенного бинарника. Строки его лога ведут в `program/generate.cpp`
> и `core/verify.cpp`. Для переноса сначала читать [аудит и задачи](Q4-DECODE-TASKS-RU.md).

Источник: D:\tmp\strata-src\engine\src (ветка q4lite).
Механизмы задокументированы до уровня протоколов, не выборочное чтение.

## 1. АРХИТЕКТУРНАЯ ФОРМУЛА СКОРОСТИ — почему 103-125 tok/s против наших 45-70

Центральный факт: **единицей стоимости является VERIFY-WINDOW, а не токен**.
Каждый байт весов эксперта читается один раз на окно из N=2..16 позиций, а не
один раз на токен. Все остальные механизмы служат этой амортизации или устраняют
её остаточные издержки. Даже при acceptance ~1.02-1.12 (наш замер) окно остаётся
единицей pipeline; реальный acceptance на их workload выше (MTP + prompt-lookup).

## 2. DECODE-WINDOW PIPELINE per layer (q4_engine.cu ~1480-1660, specmoeoff)

Порядок операций на слое внутри окна из N позиций:

1. **router_fused**: один launch = router gemv + shared-expert gate dot + softmax +
   top-k selection (вместо наших 4-5 launches). Пишет ridx/rw на device.
2. **Асинхронный D2H** ridx (P=N*top_k интов) + xr (N*D float активаций) — tiny copies.
3. **GPU-resident experts запускаются НЕМЕДЛЕННО**, конкурентно со всем ниже —
   grouped kernel, grp_min=2 (эксперты с 2+ токенами идут в grouped path).
4. Host ждёт tiny copies (spin на event), классифицирует холодные эксперты — ТРИХОТОМИЯ:
   - **Case A — MoRE pre-staged**: эксперт УЖЕ в VRAM потому что lookahead
     спрогнозировал его на прошлом слое и DMA случился заранее. Стоимость = 0 сейчас.
   - **Case B — multi-hit cold (hits >= 2 в окне)**: DMA один раз в staging-буфер
     VRAM на отдельном dma_stream, GPU исполняет после event-join.
     Веса читаются один раз на N токенов — PCIe-стоимость амортизирована.
   - **Case C — single-hit cold**: CPU pool считает из DDR5 — вообще без PCIe.
5. CPU pool результат копируется HtoD coalesced contiguous runs.
6. Параллельно шагу 4-5: **MoRE lookahead для слоя il+1** (см. ниже).

Всё перекрыто по трем ресурсам: compute stream (GPU), dma_stream (PCIe copy
engine), CPU pool. Ни один ресурс не ждёт другой дольше tiny-copy latency.

## 3. N=1 PURE DECODE — doorbell протокол (CUDA-graph совместимый!)

q4_specmoeoff.cu ring_doorbell / wait_scatter_doorbell:

1. `k_specmoeoff_doorbell_ring<<<1,256>>>` — device kernel копирует ridx + xr
   в MAPPED HOST память (DoorbellBlock) + инкремент seq counter.
2. CPU watcher thread поллит seq, видит новый слой, считает ВСЕ холодные эксперты
   слоя на CPU pool, пишет результаты в тот же mapped block + release-флаг.
3. `k_specmoeoff_doorbell_wait<<<1,32>>>` — device kernel spin'ит на host-written
   флаге (НЕ host-side sync! GPU ждёт device-side, граф не прерывается).
4. `k_specmoeoff_doorbell_scatter<<<N*top_k,256>>>` — раскладывает результаты
   из mapped block по финальным позициям ye.

ВСЯ цепочка захватывается в CUDA graph — включая spin-wait. Host не участвует
в steady-state кроме CPU-pool вычислений. Это ровно та архитектура, которую мы
строили в devres — подтверждение конвергентности + production-детали:
- DoorbellBlock самодостаточен (routing + activations + results в одной mapped области)
- scatter отдельным kernel после wait — копирует в финальные позиции
- никакого mirror-patch таблиц — misses НЕ идут через GPU вообще

## 4. MoRE LOOKAHEAD — предсказание routing следующего слоя (CKA=0.91)

more_prefetch_next / k_more_lookahead_router — ключевой и самый дешёвый механизм:

- Пока слой il считается, на dma_stream запускается gemv router'а слоя il+1
  против ТЕКУЩИХ входных активаций (hidden state residual stream).
- Обоснование: cosine similarity соседних слоёв residual stream ~0.91 (CKA) —
  routing следующего слоя предсказуем с 91% точностью БЕЗ обученного предиктора.
- Результат: multi-hit cold эксперты следующего слоя DMA'ятся в VRAM ЗАРАНЕЕ —
  когда слой приходит, они уже resident (Case A — нулевая стоимость).
- Стоимость: один extra gemv на слой (router size) — почти бесплатно.
- Сортировка кандидатов по predicted hit count; бюджет = половина staging buffer;
  ping-pong slots по чётности слоя.

## 5. CPU POOL — latency-оптимизированный, не throughput (q4_moe_cpu.cpp)

Принципиально отличается от нашего one-expert-per-worker:

1. **Все потоки пула жуют ВСЕ промахи слоя вместе** — atomic work-stealing
   64-row chunks, три фазы со spin-barriers: gate/up → SwiGLU+FWHT → down.
   Минимизируется LATENCY слоя, не throughput пула — потому что GPU ждёт merge.
2. **Группировка по эксперту**: веса эксперта распаковываются один раз на все
   его токены окна (амортизация и на CPU!).
3. **fp32 FMA kernels** (НЕ integer maddubs!): распаковка superblock в int32
   транспонированные lanes один раз → cvt в fp32 → чистые fmadd цепочки.
   Активации fp32 transposed, НЕ квантизованы — нет q8 noise, нет per-group
   scale extraction во внутреннем цикле. 4 независимых accumulator'а на токен —
   полный ILP. Результат: memory-bound streaming ~10-30 GB/s/core vs наши 2-3.
4. **FWHT-128 rotation**: активации поворачиваются Walsh-Hadamard перед down-proj,
   веса хранятся pre-rotated — ортогональное преобразование, математически точное.
5. AVX-512 VNNI версии для машин с ним (у нас нет — но есть AVX-VNNI 256-bit).

## 6. GROUPED GPU KERNELS (q4_moe.cu k_route + k_grouped)

- k_route: device-side counting sort (token,slot) pairs по эксперту, tiling
  по kGNT токенов — один launch, нет host sync.
- k_grouped: grid (row-blocks, tiles) — каждый блок читает строки весов один раз
  и множит на kGRB×kGNT активаций из registers/LDS. acc[kGRB][kGNT] в регистрах.
- Активации q8-quantized on device (k_quant_q8) — меньше трафика.
- Стоимость эксперта масштабируется по числу его токенов: "an expert with 1 token
  in a verify window of 8 costs the same as in decode" — arithmetic per token
  та же, но weight read делится.

## 7. ФОРМАТЫ КВАНТИЗАЦИИ — собственные S-forms, не GGUF k-quants

- S2/S4/S8 forms: code planes + scales planes + offsets, group 64, superblocks 256.
  Спроектированы для быстрой распаковки (SWAR/lookup tables e8p).
- Pack конвертирует GGUF k-quants в S-forms при построении — decode-time формат
  оптимизирован под скорость, не под совместимость.
- CPU side держит k-quants (Q4_K gate/up, Q5_1/Q8_0 down) для AVX-512 VNNI path.

## 8. СТАТИЧЕСКОЕ РАЗМЕЩЕНИЕ + ПОПУЛЯРНОСТЬ

- Эксперты СТАТИЧЕСКИ разделены: VRAM-resident (popularity-ranked по профилю)
  vs host-resident. Профиль строится из --dump-routing трейсов, shipped с моделью.
- "Every extra GB holds ~700 more experts, and every expert on the GPU is one the
  CPU does not have to compute" — резидентность главный рычаг.
- STRATA_ROUTE_PRIOR=1.5 — роутер предпочитает resident экспертов (opt-in, KL cost).
- LRU decode cache тоже есть (lru.admit_and_fill для N<=4) поверх static placement.

## 9. ПРОЧИЕ ПЕРЕКЛЮЧАТЕЛИ (меньшие выигрыши, но системность)

- KV cache int8 выше 4K контекста дефолтно, int8 tensor-core attention (QSA)
- HC (hyper-connection) fusion: up-projection + gr_mix в одном kernel
- STRATA_EXPDEC: gate/up window experts с q8 rows в shared memory
- MLA split-K batch-invariant для verify окон
- CUDA graphs per window size n=2..64 — verify+commit захвачены
- lookup-max-t 12: prompt-lookup окна дефолтно, +11-18% на agent workloads
- PCIe share rule: L/(L + k*R) — измеренный сплит CPU vs DMA по pool rate

## 10. GAP ANALYSIS — почему у нас 45-70 против их 103-125

Декомпозиция разрыва (2.3-2.5x) по компонентам:

1. **Нет verify-window амортизации** (главный фактор): мы читаем веса эксперта
   на каждый токен заново. Они — раз на окно. При N=2-4 кратное снижение трафика.
   Даже при acceptance ~1.1 на нашем workload — их скорость из windowed machinery.
2. **CPU kernels в 5-10x медленнее** (наши 2-3 GB/s/core против их fp32-FMA
   streaming): integer-maddubs dependency-bound vs dequant-fp32 с амортизированной
   распаковкой. Плюс их pool latency-оптимизирован.
3. **Нет трихотомии**: у нас все промахи одним путём. У них multi-hit DMA
   (амортизирован), single-hit CPU, predicted pre-staged (бесплатно).
4. **Нет MoRE lookahead** — их DMA скрыт за compute предыдущего слоя.
5. **Нет popularity-размещения** — наш hit-rate 30-36% capacity-bound случайным,
   их placement по профилю + prefetch скрывает остаток.
6. **Fusion**: их router_fused 1 launch против наших 4-5, 12+ переключателей.
7. **S-forms против k-quants** — форматы, заточенные под decode speed.

## 11. ПЕРЕНОСИМОЕ В ПОРЯДКЕ ROI + НАШИ ПРЕИМУЩЕСТВА

1. fp32-FMA CPU kernels с transpose+амортизацией — прямая замена нашим dot_q8
   (k-quants распаковываем в fp32 тем же духом, unpack-логика другая)
2. MoRE lookahead — один router gemv на слой, почти бесплатно, огромный эффект
3. Pool latency-optimization: all-threads-per-layer phases вместо one-expert-per-thread
4. Трихотомия multi-hit/single-hit — требует window infrastructure
5. Verify windows — большая работа, главный множитель; у нас уже есть
   CUDA-graph whole-token capture, что облегчает window graphs

Наши преимущества/равенство:
- devres+merge_cpu архитектурно конвергентна с их doorbell — валидация пути
- whole-token CUDA graph capture уже есть
- arena large-pages — горячие веса в RAM (они mmap)
- их CPU pool barriers 3x/слой — можно pipelining слоёв сделать лучше
