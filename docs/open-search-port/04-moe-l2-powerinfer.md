# moe-l2 + PowerInfer + ipex-llm: независимая production и negative measurements

Источники: `yalun753/moe-l2` (140★, Python proxy + patched llama.cpp, Windows-native, RTX 3060–5090), `Tiiny-AI/PowerInfer` (9.9k★), `intel/ipex-llm` (8.8k★). Сканировано 2026-07.

## moe-l2 — измеренные negative-константы (главная ценность)

Проект гоняет Qwen3-235B/DeepSeek-V4-класс на consumer-картах через mmap+pinned DMA. Не наша архитектура (нет CPU-compute, нет прямого дискового пути — miss просто fault'ится через mmap), но negative-измерения точны:

1. **UVA/cuBLAS zero-copy — измеренная катастрофа**: UVA direct reads **5.8 GB/s vs 25.1 GB/s cudaMemcpy**; cuBLAS на UVA-указателях **в 11× медленнее**. Напряжение с ninfer zero-copy-at-T=1 правилом. Разрешение: ninfer читает streaming `__ldcs` в custom-ядрах (не cuBLAS), на PCIe Gen3/4, малыми объёмами; moe-l2 прогоняет cuBLAS прямо на host-памяти. **Уточнённое правило: zero-copy допустим только для custom streaming-load ядер, никогда — для library GEMM на host pointers.**
2. **Adjacent-token expert overlap всего 42%** на 235B-классе — predictive preloading проигрывает; имперический negative в тот же счётчик, что weaver.
3. **Overlap copy/compute бесполезен для мелких экспертов**: 60µs copy vs <10µs kernel — нечего перекрывать. Режимная арифметика: pipelining окупается только когда copy ≫ compute (наши 100MB-эксперты: copy ~7ms PCIe / ~100ms диск — режим противоположный, pipelining критичен).
4. **Pin-churn дорог**: 0.43ms page-lock + ~1.7ms fault-read на холодный эксперт; 30-turn сессия V4 трогает 29GB distinct экспертов → dynamic pinning halves speed. Unregister **до** madvise(DONTNEED) — pinned страницу ядру не вернуть.
5. **cudaMemcpyAsync через несколько cudaHostRegister ranges падает** — merge в одну регистрацию. CUDA pitfall в чеклист.
6. **WDDM slot calibration**: crash на 23240 slots, stable на 18000; slots safety factor 0.66 (Windows) vs hard-limit 0.53 MiB/slot (Linux). Конкретные числа для VRAM-budget sizing.

## Cache benefit formula и тревожный Mixtral-пункт

Их эмпирика: выигрыш кэша ∝ expert_size × hit_rate. DeepSeek (1.55MB, top-6): prompt +211%. Qwen (~1MB): ноль. **Mixtral (252MB-expert-kласс, top-2): negative** — при всей величине экспертов hit rate не материализовался в их per-layer timestamp LRU.

Напряжение с mixtral-offloading (LRU-4/8 → 60% hits!). Вероятное разрешение: их slot budget = n_layers×top_k×3 — ровно на грани cyclic-scan zero (MoE-Infinity инсайт!): при slots ≈ working set LRU даёт ~0. Они натолкнулись на cyclic-scan эффект, не имея языка его описать. Для нас — ещё одно подтверждение, что **slot-бюджет обязан быть кратно выше cyclic working set, а политика — cyclic-aware**. Replay ответит точно.

## Domain router maps + flywheel — новый механизм среднего веса

Per-domain статические таблицы экспертов (8 доменов, TF-IDF классификатор промптов, 59.3%→78.1% точность после self-training на реальном трафике), selective pin по таблице, hot-swap таблицы mid-session с soft_resize кэша. Per-layer locality study: **глубокие слои 78% domain-specific, мелкие — общие** → per-layer бюджеты и backbone-pinning shallow слоёв.

Оценка для нас: репетитивность coding-workloads — это «один домен»; механизм решает проблему multi-tenant смены контекста, которая у нас не стоит. Откладывается, но per-layer specificity — аргумент за per-layer sizing в replay.

## PowerInfer — negative transfer, концептуальная валидация

- Механизм привязан к ReLU-sparsity; Mixtral (SwiGLU) не подходит — они сами тренируют sparse-модели (ProSparse/TurboSparse) потому что sparsity не появляется бесплатно. Не переносимо.
- Концептуально: их миграция к MoE (SmallThinker-21BA3B) — признание, что **MoE routing есть structural activation locality**, не требующая переобучения. Валидация самого класса, не механики.
- 9.9k★ и коммерциализация (Tiiny AI Pocket Lab) — consumer-локальный inference это растущий рынок, а не ниша-ошибка.

## ipex-llm — Intel packaging, не механика

DeepSeek-R1-671B на 1–2 Arc A770 через llama.cpp portable — впечатляет, но это Intel-упаковка llama.cpp offload-путей с Arc-ядрами, не независимый механизм. Полезно как существование-доказательство для Intel-экосистемы; заимствовать нечего. P/E-core правило остаётся evidence-based упрощённым.

## Все найденное — сводная таблица изменений программы

| Находка | Источник | Эффект на программу |
|---|---|---|
| llama.cpp mainline moe-cache | upstream | benchmark-baseline меняется; методология валидирована |
| Cyclic-scan zero; LCNU | MoE-Infinity | eviction-политика: LCNU-класс вместо LRU/LFU как primary кандидат |
| kNN trajectory 0.72–0.78 | MoE-Infinity | warming-кандидат для repetitive workloads, post-baseline |
| «prediction = prefetch signal, not eviction» | MoE-Infinity | архитектурная декомпозиция |
| prefill = 52% потока, отравляет статистику | MoE-Infinity | forward_mode в trace schema с первого дня |
| Mixtral flat popularity, static +3.3 п.п. | fiddler | static placement деприоритизирован |
| LRU hit ~40/60% при k=2/4 | mixtral-offloading | replay ground truth ориентир |
| gate_{l+1}(h_l) | mixtral-offloading 2023 | warming-кандидат #2 (дешевле kNN) |
| CPU 10× дешевле copy при batch-1 | fiddler | калибровка #2 независимая |
| UVA zero-copy cuBLAS 11× slow | moe-l2 | zero-copy только custom streaming ядра |
| pin-churn costs, WDDM slots | moe-l2 | чеклист + sizing константы |
