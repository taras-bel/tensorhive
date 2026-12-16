# Академические системы: mixtral-offloading + fiddler — Mixtral-специфичная статистика

Источники: `dvmazur/mixtral-offloading` (2.3k★, arXiv 2312.17238, дек 2023 — первый consumer-Mixtral offload) и `efeslab/fiddler` (ICLR'25, arXiv 2402.07033). Оба — про Mixtral-8x7B, то есть **наша модельная семья**. Routing-статистика здесь прямо переносима (с проверкой на 8x22B).

## 1. Mixtral popularity — FLAT, и это главный факт для placement

Fiddler Appendix C, 256 экспертов Mixtral-8x7B, ShareGPT-калибровка:

- mean normalized popularity 0.71, **std 0.08**, p25=0.67, p75=0.76; min 0.22. «Relatively balanced» — Mixtral routing НЕ skewed (в отличие от Qwen/DeepSeek, где топ-20% несут 59% accesses).
- Static top-56/256 placement: **25.2% hit vs 21.9% random — всего +3.3 п.п.!**

Подтверждает нашу раннюю калибровку (38.7% предсказуемость vs 25% random на 8x22B). Выводы:

- **Static frequency placement на Mixtral почти бесполезен** — вся игра в temporal locality и adaptive caching. Это инверсия приоритета относительно Qwen/DeepSeek-мира, где heatmap placement «захватывает основную ценность» (krasis). Replay на наших трейсах решит окончательно, но априор: на Mixtral ожидать от static placement немного.
- Популярность стабильна cross-dataset (их sensitivity study) — если уж использовать static, то one-shot profiling достаточен.

## 2. LRU hit rates на Mixtral — temporal locality существует

mixtral-offloading (paper §3.1, OpenAssistant): эксперты активируются **runs'ами по 2–4 токена** или повторно «с gaps». LRU hit per layer (из 8 экспертов, top-2):

- k=2 resident → **~40% hits**
- k=4 resident → **~60%+**

На 8x22B (те же 8 экспертов/слой) при VRAM-кэше ~3–4 эксперта/слой эквивалента — ориентир 40–60%. NB: per-layer равномерный бюджет — первое приближение; entropy-sizing (krasis) при плоском распределении даст почти то же, но per-layer различия стоит замерить.

## 3. gate_{l+1}(h_l) prefetch — оригинальное изобретение здесь

mixtral-offloading paper §3.2 (в коде нет — «upcoming»): **применить gate слоя l+1 к входному hidden state слоя l** (residual stream меняется мало). Recall падает с дистанцией lookahead: 1-слой хорошо, 10 плохо. Измеренный вклад: LRU отдельно +79% (T4), prefetch добавляет +5–33% в зависимости от bandwidth.

Это тот же механизм, что smolmaxxing перевылобрёл в 2026 — **независимое изобретение #2**, и сравнение с MoE-Infinity: их gate-proxy — частный случай «cross-layer routing signal» с recall@8≈0.59. Дешевле kNN, хуже точность. Оба — в replay-матрицу как кандидаты на warming, не critical path.

## 4. Fiddler cost-model — количественная рамка CPU-vs-copy

Измерения (microbench, bf16 Mixtral):

- weight copy CPU→GPU на эксперт = **2–5× GPU compute time** того эксперта
- GPU expert latency ~константа на batch 1–32 (weight-load bound)
- CPU expert latency ~линейна в batch (compute-bound)
- activation copies **<1%** per-token latency — negligible
- batch-1: CPU exec ≈ 7 units vs 70 units GPU-miss — **CPU в 10× дешевле PCIe round trip**

Их механизм — activation GPU→CPU + compute + output back, min-max partition 2^8 brute force. Всё это мы знаем из production-систем глубже, но их числа — независимая калибровка отношения стоимостей. Для Q2_K 100MB-экспертов ratio ещё сильнее в пользу CPU при дисковом пути.

## 5. Naive baseline квантифицирован на Mixtral

accelerate-style offload (mixtral-offloading Table 2, batch-1 decode): **0.66–1.39 tok/s** в зависимости от GPU. Полный алгоритм: 2.09–3.06 tok/s. Это strawman-точка отсчёта для Mixtral-класса — и она согласуется с нашими 0.75–0.85 tok/s на 8x22B (модель вдвое больше, та же механика). Реалистичный потолок их системы: ~3 tok/s на 8x7B с половиной экспертов resident. Наш таргет 1.6+ tok/s на вдвое большей модели при правильной дисковой подсистеме — сопоставимо по физике.

## 6. Качество 2-bit HQQ — их floor, не наш

2-bit experts g=16: MMLU 65.6% vs 70.5% FP16; 3-bit — 68.5%. Напоминание: sub-3-bit PTQ стоит качества; мы на нативном Q2_K не платим этот налог повторно — но валидация обязана включать MMLU-подобные метрики, не только perplexity (согласуется со smolmaxxing-уроком long-form coherence).

## Изменения в программе по итогам академики

1. **Static placement деприоритизирован для Mixtral** — реализуем (replay дешёвый), но ожидание низкое; основная ценность — adaptive политики (LCNU-класс) и CPU-lane.
2. **Equal-split per-layer как baseline** в replay, entropy-sizing как refinement — не наоборот.
3. mmap-эпоха этих систем (обе mmap/HF-based) объясняет их низкие абсолютные числа — direct-read архитектура даёт нам фору, которую они не имели.
