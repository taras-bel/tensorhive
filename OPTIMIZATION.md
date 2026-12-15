
## 2026-04: Развязка загадки in-graph gap — power/thermal throttling (профилирование)

Per-kernel timeline профилирование (CUDA events, инфраструктура `TENSORHIVE_PHASE`)
плюс микробенч-эксперименты дали окончательную развязку разрыва «in-graph шаг ~10.6ms
против memory floor ~5.5ms на burst bandwidth»:

1. **In-graph kernel latency floor — всего 0.78-0.9 µs/ядро** (замерено захватом графа
   из 100-400 tiny kernels). ~400 мелких ядер/шаг × ~1µs ≈ 0.4-0.5ms — launch count
   НЕ является объяснением разрыва. Megakernel для устранения запусков — бесполезен.
2. **Sustained bandwidth ноутбучного GPU падает с ~690 до ~500-520 GB/s за первые
   ~1.5 секунды непрерывной нагрузки** (power cap 175W, SM clock 1837 vs max 3090 MHz,
   84°C). Burst-замеры (все ранние бенчи, включая «836-844 GB/s») меряли холодный GPU.
   Memory clock остаётся на максимуме — bandwidth падает из-за нехватки SM-clock для
   memory-level parallelism при power throttling.
3. Симуляция реальной цепочки (граф из mixed-shape gemv + dependent tiny kernels):
   shape mixing стоит ~13% (840 → 726 GB/s burst), tiny dependent kernels между gemm —
   всего ~0.9µs каждое. В sustained-режиме та же симуляция даёт ~505 GB/s — совпадает
   с реальным in-graph временем шага с точностью ~10-15%.
4. Вывод: **ядра decode находятся на roofline физически доступной sustained-памяти**.
   Оставшийся резерв ~10-15% — shape-mixing и остаточные мелкие ядра. Единственные
   реальные рычаги decode speed дальше: уменьшение байт на токен (speculative verify
   батчами — реализовано; более агрессивная квантизация — вне scope) и амортизация
   весов по батчу (batchv3 — реализовано). Охлаждение/power-limit — пользовательский
   аппаратный рычаг (175W — max для этой платы).
5. Методологическое правило: **все bandwidth-замеры обязаны быть sustained (30+ сек)
   или interleaved с baseline** — burst-замеры на этом GPU завышают на 30-60%.

Инфраструктура: `TENSORHIVE_PHASE=1` теперь печатает per-section CUDA-event разложение
шага (`[prof]`) с fine-grained слоем-0 (`[prof-l0]`). События внутри захваченного графа
на replay не обновляются (нужен EXTERNAL-флаг) — читаются только eager/захватные шаги.

## 2026-04: Speculative decoding — реструктуризация и честные замеры

Измерения показали, что исходная prompt-lookup спекуляция была чистым убытком
(verify-batch + дополнительный single forward на итерацию). Реструктурировано:
каждая итерация — ровно ОДИН batched forward [seed, drafts...], correction/bonus
становится seed следующей итерации (классическая схема, single forward устранены);
при отсутствии drafts — прямой graph-ускоренный forward() вместо batch-пути.
Вывод токен-в-токен идентичен plain greedy (проверено diff-ом на двух промптах).

Честные interleaved-замеры (honest tok/s = generated/decode-wall):
- Высоко-репетитивный контент (acceptance 15/17): 95-99 vs 79-86 tok/s — **+15-24%**
- Обычный код (proposals ~4% итераций): ~10% убыток — verify batch остаётся eager
  (группа len>1 не подпадает под decode-only CUDA-графы), стоит 20-35ms
- Потолок prompt-lookup на общем тексте фундаментально низок: триграммы повторяются
  редко, потолок speedup = tokens/iteration ≈ 1.06x на коде даже при бесплатном verify

Вывод: фича оправдана только для репетитивных нагрузок (переформатирование,
повторяющийся код/данные). Graph-capture verify-шагов нецелесообразен: attention
paths для len>1 групп имеют shape-вариативность по pos0 (est_work branch, gather
размеры от длины контекста) — захват нестабилен, а выигрыш ограничен нишей.
Флаг --speculative остаётся opt-in. В bench добавлена честная метрика
(honest tok/s = реальные токены / decode wall) — старая decode_tps считала
итерации и вводила в заблуждение для спекулятивного режима.

## 2026-04: Prefill — int8-KV attention fix, q8-пороги, фикс краха (коммиты 3f1b58c, 59a9e1d)

Два коммита, подтверждённые замерами:

1. **int8-KV prefill attention через gather-dequant** (3f1b58c): раньше int8-KV prefill
   гонял примитивное serial-PV ядро для любых групп (~0.5 TFLOPS, attention = 54%
   времени prefill при chunk 512). Новый kernel kv_gather_int8 деuantизирует кэш
   в тот же fp32 scratch layout что kv_gather_paged — дальше общий tensor-core
   cuBLAS/flash путь. 512-чанк: 283-315ms -> ~180ms (паритет с fp32-KV).
   Decode-группы gl=1 остаются на прямом paged-int8 ядре битово неизменно.
   Попутно: тихий fallback prefill->sequential теперь логирует ошибку —
   маскировал причины и стоил часов отладки (OOM-каскад ниже тоже так скрывался).

2. **q8_min_batch 384 -> 16** (59a9e1d): чанки 64-383 шли через f16 cuBLAS путь,
   который строит fp16-реплики всех весов (~2x размера int8-реплик). На 24GB карте
   реплики+KV+workspace исчерпывали VRAM, allocation failures каскадились —
   decode после prefill падал с "GPU GEMV failed for blk.0.attn_q.weight".
   Любой промпт чуть длиннее границы чанка крашил decode. q8-путь на tail-чанке 285:
   225-229ms против 776-892ms у f16 (+ краш). f16 остаётся только fallback для
   dtype, не покрытых q8-конвертером. Decode batch<16 — bitwise-exact batchv3,
   numerics continuous batching не изменились. verify.ps1 PASS, 54/54.

Факты для будущих оптимизаторов prefill:
- Attention cost квадратичен, и within-chunk половина прямоугольника gl×gl всегда
  wasted (causal): меньшие чанки тратят меньше attention-FLOPs, но чаще перечитывают
  веса. Замер на 4205-tok промпте: chunk512 быстрее 2048/8192 — дефолт 512 разумен.
- **Термальное насыщение доминирует длинные prefill**: прогоны подряд деградируют
  2.5x (3780ms -> 9712ms тот же конфиг). Sustained prefill throughput на этом
  ноутбуке ~1100->400 tok/s по мере прогрева — burst-цифры 2000+ tok/s честны
  только для холодного старта. Все сравнения — только interleaved.
- q8 GEMM эффективность ~20-60 TFLOPS против теоретических сотен — следующий
  большой кандидат, но power-cap 175W ограничивает реальный потолок.
- batchv3 НЕ масштабируется на mid-batch (41-285): warp-per-row inner-loop структура
  теряет bandwidth катастрофически (~30 GB/s) — это ОК, т.к. q8 покрывает этот
  диапазон, но если q8 недоступен (dtype) — mid-batch остаётся медленным.
