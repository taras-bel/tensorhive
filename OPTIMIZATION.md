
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
~~Флаг --speculative остаётся opt-in.~~ **ОБНОВЛЕНО 2025-12-17**: retest на
repeat-back workload дал +43-54% decode при 100% acceptance и bit-identical
output; adaptive suppression ограничивает downside на creative до ~3%.
Speculation теперь ON по умолчанию (opt-out `--no-speculative`). В bench добавлена честная метрика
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

---

## Сессия: batch prefill + kernel ceiling analysis (mixtral Q2_K)

### Закоммиченные результаты
- `33942cc` batched prefill для Q2_K: flat parallel batch experts + per-token
  GEMV fallback (TENSORHIVE_BATCH_FORCE=1). 257-tok prompt: 137s -> 58s
  (1.9 -> 4.4 tok/s). Greedy output bit-identical sequential path.
- x4-token/x4-row fused kernels: bit-exact но бесполезны (1.16x/1.06x).
- repack_q2k_x8: механический порт llama layout (не подключён).

### Ключевые замеры-приговоры
- llama.cpp CPU (-ngl 0): pp256=**44.24 tok/s**, tg32=3.22 — эталон потолка.
- llama.cpp CUDA (-ngl 99): pp256=30.3, tg32=1.16 — хуже CPU! GPU-стриминг
  экспертов по PCIe мёртв как идея для этой машины/модели.
- pure maddubs+madd chain: 133 GMAC/s/core; production kernel: 16-19.
  Запас есть, но bottleneck НЕ латентность и НЕ хоистинг — структурные
  shuffle_epi8/cvt в scale handling. Лечится только repack layout.
- prompt-lookup спекуляция: draft 0/2 на реальном тексте — dead end.
  Нужны качественные драфты (MTP) — смотри Flash-Next.
- Batch prefill НЕ сокращает compute — только memory traffic. При union
  всех экспертов memory перестаёт быть лимитом, compute становится стеной.

### Проект repack+tiling (следующий большой шаг, ~10x prefill)
Завершённые исследования (всё в коммитах):
1. Layout block_q2_Kx8 декодирован: d[8]/dmin[8] fp16, scales[128]
   (out[i]=in[(i%16)/2].scales[(i/16)*2+(i%2)]), qs[512] (8-byte группы
   ротацией по строкам: [i*8,i*8+8) = row (i%8) bytes [(i/8)*8,+8)).
2. repack_q2k_x8 в quant.rs — порт, не проверен (нужен kernel для валидации).
3. Осталось: q8_Kx4 activation interleave + ggml_gemm_q2_K_8x8_q8_K порт
   (generic autovectorized версия в llama repack.cpp ~2112), валидация
   bit-exact vs dot_q2k_q8k, интеграция в moe_ffn_batch flat path.
4. Q3_K down-proj потом аналогично (block_q3_Kx8 в llama есть).
5. Важно: repack удваивает память если хранить — варианты: repack-on-load
   один раз (RAM tight) или repack-per-chunk (+2x traffic но 5x compute win).

### Flash-Next download state
- shard1 complete с .done маркером. shard2: linear .part contiguous +
  tail3/seg00-15 fixed-range (start 24.30GB floored 1MB, seg 281MB).
  HF throttle ~450KB/s per-IP aggregate — параллелизм не помогает.
  Сборка: python C:/Users/user/assemble_flash.py — self-checking.
- Total 28,800,138,432 bytes; url в .part.src файле.
