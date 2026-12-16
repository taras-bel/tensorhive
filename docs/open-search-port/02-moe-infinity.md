# MoE-Infinity: trace-driven cache research program — важнейшая находка открытого поиска

Источник: `EfficientMoE/MoE-Infinity` (форк с расширенной research-программой), arXiv 2401.14361. Ключевые артефакты: `benchmarks/cache_simulator/`, `research/decode_policy_study.md`, `research/prefetch_eviction_study.md`, `research/default_policy_study.md`, `research/capture_report.md`. Репозиторий: `/tmp/moeinf` (не постоянен — извлечь при реализации).

**Это самая ценная находка открытого поиска.** Они построили и выполнили ровно ту trace-driven cache-policy research-программу, которую мы планировали как measure-first блок, — с реальными SGLang-трейсами, 13 политиками и измеренной статистикой. Артефакты крадутся напрямую, результаты меняют несколько позиций программы.

## 1. Cyclic-scan zero — фундаментальный инсайт decode-кэширования

Decode обращается к слоям **циклически** (L0, L1, …, L55, L0, …). Working set за цикл = layers × top_k ключей. Измерено на реальных трейсах: **ниже размера working set LRU/ARC/SIEVE/LFU-K дают ровно 0% hits** — циклический scan вытесняет каждого эксперта до того, как его слой вернётся. Классические политики не просто субоптимальны — они максимально неправильны для decode-режима.

Для нас: Mixtral-8x22B — 56 слоёв × top-2 = 112 ключей/цикл. VRAM-кэш даже в 200 слотов — всего ~2× working set. **Вся кэш-политика decode обязана проектироваться в терминах cyclic distance, а не recency.**

## 2. LCNU — layer-cycle next-use политика

`score(L,e) = d(L) + layers·(1/p − 1)`, вытеснять max. Где `d(L)` — точное число слоёв до следующего запуска слоя L (cyclic-scan терм); `p` — сглаженная вероятность роутинга `β·ema + (1−β)·(count+4·prior)/(visits+4)`, prior = top_k/num_experts; α=0.3, β=0.5 подобраны на tuning-половине и независимо перевыбраны на второй модели (валидация переносимости гиперпараметров).

Декомпозиция чистая: **первый терм отвечает на вопрос «когда слой вернётся», второй — «вернётся ли эксперт вообще»**. LCNU захватывает ~2/3 Belady-oracle hits ниже working set, бьёт лучшую из 12 классических политик на +1.9…+5.2 п.п. (235B) и +0.1…+4.8 (30B). Вариант `lcnu_p` зануляет prefill-свидетельства — важно при mixed streams.

Конвергенция: krasis layer-walk eviction при prefill и ninfer-идиомы — частные случаи того же cyclic-scan понимания. LCNU — первая **формализация** с измеренным превосходством. 13 политик в их harness (lru, lfu, arc, 2q, lirs, s3fifo, sieve, w_tinylfu…) — готовый референс для нашего replay.

## 3. kNN trajectory predictor — prefetch частично реабилитирован

Измеренный recall@8 (next layer, held-out):

| Predictor | Qwen3-30B | Qwen3-235B |
|---|---|---|
| previous-token reuse | 0.438 | 0.387 |
| co-activation P(e'@L+d\|e@L) | 0.593 | 0.551 |
| naive Bayes | 0.655 | 0.602 |
| online logistic | 0.722 | 0.661 |
| **kNN routing-trajectory** | **0.779** | **0.714** |
| same_id (их старый engine) | 0.058 | 0.059 (шанс 0.0625) |

kNN: 8 прошлых decode-токенов, чьи `(layer,expert)`-множества последних 8 слоёв больше всего overlap'ятся с текущим токеном (вес `overlap^8`), голосуют за экспертов следующего слоя. 128 B/token signature, ring bank 8192 токена/слой (~1 MB/слой host — для нас 56 слоёв ≈ 56 MB, несущественно); bank 2048 сохраняет 99–100% выигрыша. Top-2 кандидата маршрутизируются в 94%/91% случаев.

**Разрешение противоречия weaver**: transition-matrix умер (1.9%) потому что предсказывал популярность; same_id на шансе — подтверждено здесь независимо. Но trajectory-matching — 0.72–0.78. Предсказание возможно на уровне **траекторий роутинга**, не статистики. Caveat важен: MMLU-формат может льстить kNN (повторяющиеся паттерны) — но **наш target-workload, агентные coding-циклы, ещё более репетитивен**, чем MMLU. Позиция программы уточняется:

- steady-state prefetch по-прежнему не в критическом пути
- но kNN-warming при repetitive workloads — кандидат на измерение в replay harness **после** базовой системы, с обязательной held-out валидацией на наших собственных трейсах
- «do no harm»/probation admission обязателен: staged, evicted first, dropped at gate if unrouted

## 4. «Prediction is a prefetch signal, not an eviction signal»

Oracle next-8-layer routing добавляет ≤0.7 п.п. к LCNU при eviction — знание будущего почти не помогает вытеснению. Но тот же oracle — основа prefetch-выигрыша. **Самая чёткая декомпозиция программы**: eviction и prefetch — разные задачи, разные сигналы, разная ценность информации. Не смешивать в одной архитектуре.

## 5. Prefill-популяция — измеренная гигиена трейсов

- **52% «decode»-accesses в naive merged stream — утёкший prefill**; их собственные опубликованные hit rates были завышены на ~20 п.п. до исправления. Capture hygiene: фильтровать по `forward_mode`/width обязательно.
- Prefill трогает ~70 экспертов/слой однократно (3300–6400 distinct keys) и отравляет и eviction-статистику, и predictor banks.
- `lcnu_p` вариант: prefill-проходы дают нулевое routing-свидетельство.

Для нашего trace recorder: писать `forward_mode` в каждую запись с первого дня.

## 6. Measured timing model (калибровочные константы)

- PCIe 5.0 pinned H2D: **57.1 GB/s**; 165 µs за 9.4MB BF16-эксперт; layer compute 189 µs (30B) / 221 µs (235B) на RTX PRO 6000 → максимум 9.08/20.81 ms compute/token, которые prefetch может спрятать. Link за слой двигает лишь 0.67–1.14 экспертов — **horizon 1 достаточен** (не нужно предсказывать дальше следующего слоя!).
- Hy3-FP8 end-to-end: effective pipeline 9.3 GB/s против 52.4 raw H2D — **fetch pipeline, не PCIe, является связующим**; 5.6× headroom. Квантификация pipeline-efficiency gap: даже зрелые системы теряют 80% линка в механике.
- Cap issued transfers ≤2/слой для FIFO-безопасности.

## 7. Recency-статистика роутинга (для replay ground truth)

| | Qwen3-235B | Qwen3-30B | Qwen1.5-MoE |
|---|---|---|---|
| топ-20% ключей — доля accesses | 0.59 | 0.58 | 0.30 |
| P(same expert next token, same layer) | 0.39 | 0.43 | 0.15 |
| при независимом роутинге | 0.19 | 0.16 | 0.07 |

Last-used эксперты в 2–3× вероятнее частотного предсказания — **recency-сигнал реален поверх skew'а**. Cross-layer: текущий слой предсказывает следующий recall@8≈0.59 > previous-token 0.44.

## 8. Что красть напрямую при реализации measure-first

1. `benchmarks/cache_simulator/policies.py` — 13 политик + LCNU, готовые референсы.
2. `prefetchers.py` — kNN и baseline-предикторы для сравнения.
3. `research/timing_model.py` — cost-модель.
4. Trace schema: `records[].topk_ids_of_layer` [layers, seq, top_k] + `forward_mode` — наш recorder пишет совместимо, тогда их harness работает на наших трейсах без портирования.
5. SGLang capture runbook (`collect_traces_sglang.md`) — если понадобятся трейсы чужих моделей.
6. 12+ addendum-исследований (bank sizing, cost-fit, flash-crowd robustness) — второй проход при необходимости.

Ограничения переноса: их трейсы — Qwen/DeepSeek мелкоэкспертные; Mixtral flat-popularity меняет skew-терм `p` в LCNU. Формула переносима, константы — нет, реплей на наших трейсах обязателен. Их модели — PyTorch research-grade; production-чистота за нами.
