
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
