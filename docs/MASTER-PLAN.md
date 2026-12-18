# Мастер-план tensorhive — синтез всех исследований, статус реализации, остаток

Составлен 2026-12-16 по полному перечитыванию документов `docs/` (~9100 строк,
8 коллекций портов + 14 standalone-отчётов) и сверке с кодом/git-историей.

## Покрытие моделей и автоматический подбор — 2026-12-19

Новая общая задача для CLI, GUI и serve: **каждый файл проходит одну
процедуру, но не получает одну и ту же оптимизацию**. [План C09–C12 и
волны C03](MODEL-COVERAGE-RU.md) дополняют [очередь §16.4–16.5](TENSORHIVE-ROADMAP-RU.txt).
Это проект, не объявление совместимости.

1. Сначала паспорт без загрузки весов, проверка комплекта и список блокеров.
   Затем граф C01, проверка операций C02, резерв C08 и калибровка C04.
   Рецепт семейства переиспользуется; фактическая проверка привязана к весам,
   численной схеме, железу и задаче. Точный путь не зависит от успеха R.
2. Автоматически строить набор применимых тестов. На dense оптимизировать
   размещение и выполнение; на MoE отдельно измерять P и, по выбору, R;
   на гибридах и циклах дополнительно проверять состояние и откат.
3. Расширять покрытие по общим операциям, не по названиям. Сначала маленький
   проверяемый граф, затем обученный представитель, другие варианты и backend.
   Начать с существующего каталога, Safetensors для микротестов, Qwen3.5,
   Inkling и Moonlight как ступени к Kimi. Не загружать флагман для отладки слоя.
4. Публиковать покрытие по [фиксированной выборке HF](HF-SAMPLE-2026-12-19.md)
   и по семействам отдельно. Инспекция, реальный запуск, точность, ускорение
   и поддержка мультимодальных входов — разные результаты.

## Решение на 2026-12-19 — точное исполнение и управляемое упрощение

Срез репозитория `32d5f89`. Действующая очередь и критерии приёмки —
[роадмап, §16.4](TENSORHIVE-ROADMAP-RU.txt). Дальше в этом файле — история
решений по сессиям, а не список открытых задач. В частности, старые диагнозы
про hardcoded renorm и универсальный предел prefill не описывают текущую базу.

**Включаем Learned Functional Routing в основную программу исследований,
не в штатный inference.** Цель остаётся прежней: ускорить реальный запрос
к MoE крупнее VRAM и повторный запрос к длинной истории. Два отдельных зачёта:

| Направление | Что можно менять | С чем сравнивать | Когда остановиться |
|---|---|---|---|
| P — доставка без изменения модели | Размещение, момент чтения, очередь, вытеснение | Штатные top-2, `.pop` и переходы соседних слоёв при том же бюджете | Нет выигрыша по времени ожидания и p95 либо изменились выходы |
| R — приближённый decode по явному выбору | Считать штатную пару или только её лидера | Полная модель для качества; фиксированный top-1 и простые политики при равной стоимости | Нет преимущества на новых запросах после учёта цены решения |

**Почему именно сейчас.** `60103c5` восстановил нормировку Mixtral в GGUF
`llama` с экспертами; явный bool из файла имеет приоритет. `39c5a52` проверил
математику слоя и CPU-паритет на одном файле. Старые числа renorm-off не
годятся для обучения, выбора порогов или обещания скорости при равном качестве.
В новом режиме на 15 задачах учитель решил 14, top-1 — 13, top-1 с пропуском
семи MoE-блоков — 12. Значит, сначала нужно научиться **сохранять вторую
ветвь там, где она важна**, а не увеличивать глубину среза.

### Последовательность инвестиций

1. **База.** Закрыть красный библиотечный тест, зафиксировать модель, входные
   ID, разрешённые настройки и единый режим prefill. Проверить, что отказ
   от всех упрощений возвращает штатный результат. Не переносить CPU-паритет
   на CUDA, batching, speculative или serve без отдельной проверки.
2. **Точный путь P.** После B10/C08 снять свежий top-2 спрос до любой подмены.
   По слоям сопоставить простои и байты промахов: где уже нет времени ожидания,
   предзагрузка не приоритет. Для длинной истории отдельно измерять холодный
   prefill и повтор с prefix hit; не приписывать ускорение кэша контроллеру.
3. **Проверка ценности R до обучения.** На CPU сравнить постоянную пару,
   top-1, периодическую подмену, сохранение пары на первых шагах и правило
   «не срезать уже резидентного e2». Сопоставить с офлайн-выбором по известной
   цене ошибки. Если даже он не даёт полезного выигрыша, остановить ветку.
   Если достаточно простого правила, не добавлять обучаемую модель.
4. **Только после положительной проверки** — маленький предиктор, затем
   отдельный профиль запуска через C01/C02/C08. Сначала измерить P и R
   по отдельности, затем их сочетание: P меняет цену e2, R меняет спрос.
   Не переносить профиль R в точный режим через KV или статистику `.pop`.

**Единица решения важнее размера классификатора.** В пилоте подмена одной
позиции меняет все 56 MoE-слоёв. Для воспроизведения этого решения доступны
только признаки до первого изменения. Альтернатива — решать по слою, когда
известны его router и резидентность; тогда нужны отдельные послойные метки.
Средние по всем слоям того же токена — диагностика, не вход первого решения.

**Что не объединяем.** Пропуск полного слоя D, изменение пула экспертов E,
пропуск только FFN и сокращение top-k — четыре разных вмешательства.
В [концепции срезов, §14](CORE-SLICING-CONCEPT-RU.txt) D2 и рост резидентности
при E дают кандидатов на повтор, не готовые профили. D8+ и агрессивное E
не ставить впереди контроля качества; CPU-эффект D не переносить на GPU.
Оптимизации MMQ, IO и KV остаются независимой точной линией. Возвращаться
к ядрам только при измеренном ограничении вычислениями, к IO — при ожидании
данных. Результаты и поправки: [протокол, R0.35](LEARNED-CONTROLLER-RU.md).

### Где проходит граница между прототипом и продуктом

| Узел | Уже есть в дереве | Что должен доказать следующий опыт |
|---|---|---|
| `gguf` → `model` → `capreg` / `memplan` | Чтение параметров, реестр операций, оценка памяти | Профиль совместим с конкретным файлом и укладывается в пик с учётом дополнительных буферов |
| `engine` → `tier` | Ограничение top-k, наблюдение маршрута, прогноз и доставка | Видны и исходный спрос, и реально выполненные эксперты; сэкономленные чтения не выданы за ускорение |
| `reffwd`, `r0oracle`, `slice` | Подмены, изоляция вмешательства, диагностика срезов | Одинаковая маска и одинаковая фаза на стенде и целевом пути; пустая маска не меняет выход |
| `cont` → prefix cache | Цепочка хешей блоков токенов и повтор KV | Одинаковые токены разных вычислительных профилей не дают ложный hit |
| `main` → `bench` / `logits` | Замер скорости и сравнение распределений | Один манифест запуска связывает скорость, качество и фактически выбранный backend |

Первые артефакты — парный отчёт «точный / кандидат» и таблица стоимости
промаха по слоям. Для неё различать VRAM, RAM и SSD: наличие в RAM не
означает нулевую цену вычисления, а асинхронная доставка может уже скрывать
промах. Смысл имеет только время, остающееся на критическом пути запроса.

## 0. Session-6 update (prefill endgame — стена теперь честно compute)

Prefill 4029-tok prompt ctx 4200: **28.2 → 19.1s** best-interleaved за сессию.
Дорожка: ring-slab pipeline + prefetch-ahead (b1cb0b3 эпоха) → planes/scap sizing
→ host-fix pack → async merge → eager registration. Финальная структура стены
uniform per-layer ~135-175ms:

- **expert chains ~90-100ms/слой** — MMQ q2k+q3k tensor-core, effective 13.8-15.7
  TMAC/s vs isolated bench 21. Bench plateau уже при width 32 — width НЕ проблема.
  Gap = sustained clocks + chain elementwise overhead (quantize/silu/accumulate
  ~260MB traffic per expert vs 109MB weights — но HBM-fast, sub-ms) + q3k down
  kernel незамерен отдельно. Kernel micro — rabbit hole на отдельную сессию.
- **attention path ~20-36ms/слой** (qkv 11 + attn-core 7-18 + oproj 6.7) —
  attn-core растёт с depth позиций. scap256 optimum (шире хуже — score-matrix
  traffic). Flash-proper — чистый kernel project, ~2s/prompt потенциал.
- **host-serial ~20ms/слой** — в основном norm-download (50MB pageable DtoH,
  fixed 5ms staging + wait). Router-on-device — умеренный проект (~1s/prompt).

Убитые этой сессией serialization drains (оба!): merge-upload sync был вторым
скрытым drain'ом на слой; lazy cudaHostRegister 36GB arena (1.4-1.6s) сидел
внутри pass-1 — теперь eager в startup (pass1 wide-offload 2869→30ms).

Ключевые negative-факты сессии: warming/page-cache irrelevant (всё arena-resident,
диска в prefill нет вообще); c4096 single-pass хуже структурно (397ms/слой planes
pressure); slab4096/deeper-ring хуже; scap512+ хуже; prodmc ~0 (copies never block);
registered-regular-pages DMA 42.9 GB/s — копии никогда не были стеной после arena.

Decode статус: 5-6 tok/s (moe host 140-175ms/tok) — large pages fragmentation
(err 1450) стоит 2x arena bandwidth, reboot восстанавливает. Decode moe-path —
отдельная большая сессия, не тронута.

## 0.1 Session-7 update (decode levers — speculation flipped + large pages без reboot)

Два крупных decode-выигрыша, оба validated interleaved и запушены:

**Speculative decoding ON by default (59347e8)**: retest на правильной нагрузке
(repeat-back agentic workload) опроверг старый creative-text вердикт «мёртв»:
+43-54% decode (4.84-4.91 → 6.92-7.54 tok/s, draft-k 8-12), acceptance 100%,
output bit-identical. Adaptive suppression ограничивает creative downside до
~3% (одно measurement window), поэтому включено по умолчанию для greedy с
`--no-speculative` opt-out. Defaults draft-n 4 draft-k 8. Server continuous
batching НЕ покрыт — per-sequence draft divergence не ложится в lockstep.

**Multi-arena large pages (1200b08)**: single-alloc ceiling был 16GB, но
multi-chunk cumulative даёт 23.6-27GB на этой aged машине — фрагментация
обойдена БЕЗ reboot. Greedy descending chunks + stride-exact accounting +
per-span cudaHostRegister. Production: ~25-27GB large covering ~75% tier.
Validated: decode +13% mean (3/3 interleaved pairs), prefill тоже улучшился
(замер в процессе). Reboot всё ещё ценен: полное покрытие + bigger chunks.

Decode-декомпозиция под новым режимом (moe-prof): load:compute ~52:48,
streaming уже у large-page roofline (7.3GB/token cpu-lane, ~126ms при 58 GB/s).
**Дальнейший decode выигрыш = уменьшение байтов, не bandwidth**: VRAM-hit-rate
(40%, headroom ~5GB есть но рискован), полное large coverage post-reboot.
Attention/router overhead ~10+7ms/tok — вторично.

Методологические ловушки сессии: python text-mode write на Windows молча
конвертирует LF→CRLF (full-file diff noise — fixed, .gitattributes pinned);
heredoc backslash collapse делает replace silent no-op; tier.rs имел raw NUL
byte (git binary) — fixed.

## 0.2 Session-8 update — universal-model проект: arch-support matrix

### Validated working (against llama.cpp, на этой машине)
- **llama/mistral/mixtral** — flagship, все оптимизации
- **llama-3.x** (scaling llama3), **qwen2 dense, qwen3 dense** (qk-norm + neox rope) —
  исправлены в сессии 8, token-id exact + correct generation

### Arch-coverage реализованная ранее (перечит показал — не дублировать!)
- qk-norm per-head перед rope — CPU/device/batch все пути
- shared expert qwen2moe-style sigmoid-gated — decode + batch
- qkv biases, tied embeddings, key/value_len, BOS==EOS arch-aware
- hybrid SSM/GDN refusal внятный (check_runnable)

### Пробелы по приоритету (подтверждены чтением кода)
1. **expert_weights_norm** — hardcoded mixtral-renorm; qwen2moe НЕВЕРЕН
   (нужен parse bool + expert_weights_scale; qwen3moe norm=true, qwen2moe false)
2. **gemma-family pack**: embedding scale sqrt(embd), gelu-tanh вместо silu,
   sliding window (5:1 pattern local:global), per-layer rope theta,
   attention scale override — ломает gemma3 даже на коротких промптах
3. **sliding window attention** — mistral/qwen2-longctx тоже, не только gemma
4. **deepseek routing** — sigmoid scores + expert bias + group topk + scaling;
   MLA attention — большой проект
5. phi3 fused qkv, yarn scaling, IQ1-3 quants, softcapping (gemma2)

### Методология correctness-bisect (золотой стандарт сессии)
examples/qwendump.rs деquant->f32 + numpy reference forward в ggml semantics
-> сравнение logits/topk -> flip одной rope/arch гипотезы за раз.
qwen2 root cause найден за час: conversion permutes q/k только для llama-arch.

## 1. Источники — что за документы и что каждый внёс

| Коллекция | Предмет | Главный вклад в программу |
|---|---|---|
| ninfer-port (01–07) | Единственная production-экосистема с SSD expert tier на Windows/RTX 5090 (infernix 177–192 tok/s на 122B MoE) | Архитектура ядра: read-in-place, eviction=discard, demand-на-CPU, decayed-LFU, IOCP/polling-ring, measurement culture |
| kt-port | ktransformers: MESH (io_uring+O_DIRECT) и GEC (LFU+probation) | Frequency placement как первый шаг; replay-first; negative landmines |
| exl3-port | exllamav3 форки | paired-row CPU kernels, decode-weighted placement, speculation verify-parity, sm_120 kernel tricks |
| strata-port | Strata форки | Router lookahead, IO scheduler, exchange rotation, PCIe zero-copy |
| sglang-port | sglang paged_experts | Референс-реализация дисковых экспертов (~14 tok/s DeepSeek на 16GB); prefill expert-major waves |
| vllm-port | vLLM форки | Weightless speculation (suffix/ngram), expert slot pager, zero-copy vs bulk-copy contest |
| trtllm-port | TensorRT-LLM | Лучший production suffix-automaton драфтер; expert telemetry; async staging sync |
| weaver-port | weaver (Rust, 2-недельный проект) | NVMe roofline corpus, pager blueprint, **prefetch-impossibility** (oracle 1.9% precision) |
| mlc/mistralrs/modular/lmdeploy/mlxlm/open-search | Вторичные экосистемы | Memory discipline, Rust idioms, negative results по model-based drafting |
| binarius/krasis/smolmaxxing/strata-qwen4/ort-genai | Standalone движки | expert_split арбитраж, CUDA-graph residency, cache-aware routing, WDDM-константы Microsoft |
| hako/solomon/squish/openvino/hfscan/lalamo | Negative-space сканы | Подтверждение: ниша disk-bound MoE пуста; entropy-coding мёртв для Q2_K (измерено 2.2%) |

## 2. Что РЕАЛИЗОВАНО — с вердиктом эффективности

### Эффективно (дали измеренный выигрыш)

| Фича | Из документов | Измеренный эффект |
|---|---|---|
| Zero-copy overlapped expert IO (polling ring, pooled aligned storage) | ninfer-01 verbatim | 0.71 → 1.38 tok/s — первый большой шаг |
| Static popularity placement + persistent `.pop` таблица | kt-02, ninfer-02 §8, krasis-1 | hit-rate 37.7% → 52.8%, decode → 4.5–4.9 tok/s |
| Large pages (2MB) для RAM tier | ninfer/weaver scaling law | bandwidth doubles, tier стал default |
| dp4a v2 GEMV kernels q2k/q3k/q5k | llama.cpp parity | 7–8× GPU weight-read speedup |
| Decode pipeline latency pack (spin-sched, stream flush, pinned download) | ninfer-07 | составляющая пути к 8 tok/s |
| Prefill через RAM tier (arena-resident experts вместо перезаписи) | — | prefill 21.8 → 4.4–7.7s |
| CPU kernel software prefetch + q3k rows4 | exl3-01 (halfbit) | gateup 1.54→1.41ms, down 1.09→1.02ms; parallel-probe 27→66 GB/s |
| GPU offload VRAM-resident экспертов в prefill | sglang-06 prefill waves дух | prefill-moe compute 3066→1113ms |
| Batch routing одним проходом + f32 simd-dot | measure-first | route 4591→70ms |
| dp4a batched attention fallback | vllm-07 дух | attn-enqueue 7853→2192ms |
| batchv3 token-grouped expert chains q2k/q3k | thireus rows/CTA дух | prefill 20.9→15.9s |
| q5k batchv3 (attention output) | то же | attn-enqueue 2980→1665ms |
| miss-expert GPU offload через batchv3 + copy-stream overlap | ninfer-02 demand-path инверсия | natural prefill 21.2→14.5–14.8s, 304/307 experts на GPU |
| Replay harness (tools/replay.py) + trace recorder v2 | measure-first всего корпуса | LCNU/LRU/Belady эталоны воспроизведены |
| CUDA graph decode step | ort-genai/ninfer | в составе decode pipeline |

### Реализовано, но измеренный тупик (зафиксировано, не возвращаться)

| Фича | Почему мертво |
|---|---|
| ~~n-gram speculative decode~~ | **ВЕРДИКТ ОТМЕНЁН (2025-12-17)**: retest на repeat-back agentic workload дал +43-54% decode (4.84→7.54 tok/s, acceptance 100%, output bit-identical), adaptive suppression ограничивает creative downside до ~3%. Теперь ON по умолчанию с `--no-speculative` opt-out. Старый вердикт был измерен на creative text — неправильная нагрузка |
| DMA split-compute (CPU+GPU split expert) | copy engine голодает под CPU memory pressure: 54 GB/s соло → ~15 GB/s конкурентно; окно 2.9ms вместо 0.9. Opt-in оставлен |
| UVA zero-copy kernel reads | 8.2 GB/s — тупик как у moe-l2; copy-engine HtoD 54.8 GB/s, kernel-reads не достигают |
| Phase-splitting gate/up для DRAM-локальности | нейтрально в parallel-реальности |
| Thread-count tuning (8/12/16 vs 24) | 24 оптимальны, гипотеза закрыта |
| rows4 CPU kernel в parallel production | bit-exact, +21% single-core, но memory-system-bound — нейтрален |
| Router prediction lookahead | weaver-04: transition-matrix oracle 1.9% precision, информационно мёртв; routing у нас near-uniform — слабая предсказуемость (static top-2 = 38.7%) |
| Entropy-coding весов | Q2_K на entropy floor — zstd 2.2%, мертво навсегда |
| Expert pruning | smolmaxxing E164: 98.6% coverage → +34% PPL, мертво навсегда |

### Реализовано частично / требует доработки

- Динамический admission: tier.rs имеет decay/LFU/CRF механизмы, но placement сейчас **статический**; dynamic slots (star1872: +34–57% над static при bounded copies) не включены в production
- IO: polling ring есть, но **IOCP priority classes** (demand>restore>prefetch, sub-read splitting) нет
- ~~MMQ tensor-core kernels~~ — ЗАВЕРШЕНО (session 6): q2k+q3k MMQ полный tensor-core expert chain, см. секцию session-6 ниже

## 3. Что НЕ реализовано — полный остаток по приоритету ценности

### Tier 1 — большие архитектурные рычаги (потенциал ×2–×5 к decode)

1. **Weightless n-gram speculation — правильно** (ninfer-05, vllm-01, trtllm-01)
   Статус: код есть, verdict "мёртв" основан на неправильном тесте (креативный текст).
   По документам: +42% decode на agent replay, +76% на file-return turns; copy-miss
   backoff делает цену ошибки ~0. Наша целевая нагрузка — agentic/coding — ровно там,
   где copy-drafting выигрывает. Нужно: verify-parity harness (exl3-04: md5-identity
   greedy), expert-union cost model, backoff при miss, измерение на repetitive workload.
   **Это самый большой непроверенный рычаг decode.**

2. **Dynamic expert cache: decayed-LFU admission с copy-cost economics** (ninfer-03)
   Статус: статический placement работает, но star1872 измерил +34–57% dynamic над
   static при discipline "hit-rate × bytes − copy-cost" (не hit-rate!). Механизмы в
   tier.rs частично есть. Нужно: admission cap (≤2/слой/call), ghost counts, замер
   replay на наших трейсах прежде production. Осторожно: LRU выигрывает hit-rate и
   проигрывает traffic — replay решает.

3. **CPU/GPU miss-split arbitration — cost model как pure function** (binarius expert_split, capy-flash calibrate)
   Сейчас: miss-эксперты decode считаются на CPU без арбитража. Нужно: time(split) =
   max(cpu-time, bus-time), константы измерены на этой машине (bus ~48 GB/s measured,
   CPU team bandwidth под contention — re-measure), fewest-calls-first ordering,
   32-token window cap. Unit-testable pure function.

4. **IOCP priority-classed read queue** (ninfer-01B)
   Demand(8) > Restore(4, 1MiB sub-reads) > Prefetch(1, 256KiB) под total depth 13;
   sub-read splitting делает приоритет реальным; retry protocol ERROR_NO_SYSTEM_RESOURCES
   verbatim. Сейчас у нас polling ring без классов — prefetch может душить demand.

### Tier 2 — prefill и residency (потенциал −30–50% prefill)

5. **Prefill streaming breadth: expert-major waves + layer-walk eviction** (sglang-06, binarius)
   htsglang: 7–16× H2D reduction; 55min→3.4s. Layer-walk eviction override: при prefill
   каждый слой обходит всех экспертов, LRU выселяет ровно то, что нужно следующему слою —
   victim = expert чей слой придёт последним. Сейчас prefill streaming есть (GPU offload),
   но eviction policy не prefill-aware.

6. **batchv3 kernel оптимизация — kernel at 1–3% int8 peak** (свежий замер сессии)
   Width-72: gate 12.9 GB/s / down 9.7 GB/s weight-traffic; ~1.15 TOPS против 100+
   потенциальных. Измерено: v3 baseline 2.31ms vs fp-hoist v4 2.57ms (хуже). Гипотезы:
   activation re-reads (7.2GB L2 traffic per matmul), weight decode redundancy ×18 per row
   при width 72, fp32 scaling math per (idx,token). Направления: wider token groups,
   decode-once-smem, tensor-core int8-limb composition (binarius §4). Осторожно:
   ninfer-06 — "latency-bound kernels don't benefit from fewer instructions" — мерить
   end-to-end, не microbench.

7. **gpuw-wall gap: 3.84s GPU vs 10.5s compute-ish counter** (свежая находка сессии)
   GPU chains реально 3.8s из 14.5s prefill. ~10s — CPU-сторона: узкие experts на CPU,
   attention residue, norm-download sync. Декомпозиция CPU-пути prefill — следующая
   измерительная задача перед любой оптимизацией.

8. **Layer-sensitive slot allocation** (capy-flash qwen4_slot_curves)
   Слоты по measured slot-demand curves, не uniform-per-layer. exp(H) per-layer у нас
   7.32/8 — близко к uniform, но refinement дешёвый.

### Tier 3 — инфраструктура и будущие рычаги

9. **SSD prompt-cache tier (content-addressed)** (vllm-04, mlxlm-03, lmdeploy-04)
   shivam: cross-session prefill 4.5→2418 tok/s; jsboige post-restart replay 1.41s vs 11s.
   Для agentic workloads — огромный TTFT рычаг. Включает: sha256 blocks, per-block routing
   decisions (zero-cost perfect prefetch list при повторном префиксе), KV delta persistence
   для mutable tail.

10. **KV+MTP snapshot persistence** (strata-08): TTFT −73–90% при повторах.

11. **Cache-aware routing bias — opt-in качество-за-трафик** (smolmaxxing-1)
    GGML_MOE_BIAS: misses 13%→2%, но +0.7% PPL при bias 0.005 (calibrated per-model).
    Только за KL-validation harness, opt-in флаг. Не по умолчанию никогда.

12. **fp16 MMA accumulate sm_120** (echowarp, exl3-05): +6% one-liner класса для
    tensor-core paths. Когда появятся mmq kernels для q2k — включить.

13. **MMQ tensor-core kernels для q2k/q3k** (vllm-07, llama.cpp mmq.cu)
    "tensor-core mmq not dp4a" — guidance для prefill widths. llama.cpp mmq prefill
    213→2440 tok/s у jsboige. Большой kernel-проект; batchv3 сейчас dp4a-based.

14. **CUDA-graph dynamic residency: device pointer table** (krasis-2) или VMM arena
    (ort-genai/ninfer). Для decode graphs с динамическими expert slots. Сейчас decode
    не использует CUDA graphs для MoE части — предварительное условие.

15. **Decode-phase-weighted placement histograms** (exl3-02, danielusg hit 0.843→0.945)
    Двойные гистограммы decode/prefill, decay, per-layer quotas. Наш `.pop` — простая
    версия; refinement: раздельная статистика по фазам.

### Tier 4 — измерительная инфраструктура (precondition ко всему)

16. **Verify-parity harness** (exl3-04): forced-proposal oracle до любого drafting.
17. **Per-round cost tables + expert-union accounting в replay** (ninfer-05 §2).
18. **Physical-bound sanity checks в бенчах** (ninfer-06): каждый microbench сверять
    с roofline; "we measure end-to-end token rate only".
19. **ABBA ordering + median-of-3 как закон** — частично есть, формализовать в harness.

### Явно отложено / отклонено документами (не делать)

- Persistent cooperative MoE kernels — disk-bound, compute 10% decode (duyyudus дефер)
- int4 KV attention — KV 224MB, не bottleneck (exl3-08)
- Model-based drafting (MTP/DFlash trained heads) — lmdeploy rollback verdict, mlc negative
- Adaptive speculation depth — три независимых negative measurement; adaptive drafter
  on/off/choice — живо, но после v1
- Entropy coding, expert pruning, vocab pruning — мертво навсегда
- mmap+NO_BUFFERING mixing — 4× coherency tax (ninfer-01)
- fp8 compute paths — tcgen05 sm_100-only, на 5090 бессмысленно (modular-03)
- AMX/AVX-512 эксперименты — на 285HX нет AVX-512

## 4. Ключевые measured constants из документов для нашей машины

- infernix: decode flat 177–192 tok/s across 4× memory spread — **prefill платит за
  scarcity, decode нет** → инверсия цели: decode QoS = overlap+cache policy,
  prefill throughput = streaming breadth
- capy-flash: CPU lane ~300 experts/MTP-window при 40–50 GB/s — наш потолок CPU:
  112 visits × 100MB = 11.2 GB/token → ~3.5 tok/s даже с perfect overlap —
  **CPU lane не может быть primary для нас, это miss-tolerance**
- hit rate is life: каждый hit экономит 100MB DRAM (CPU) или 100MB NVMe (SSD)
- Microsoft: CPU-expert thread priority `highest` → +9% decode rounds (one-liner!)
- smolmaxxing: P-cores only, E-cores на barrier-per-tile дизайнах вредят (285HX гибрид!)
- Windows NORMAL_PRIORITY_CLASS enforce — BelowNormal стоил −28% CPU (strata-qwen4)

## 5. Методологическая конституция (из всех документов, обязательна)

1. End-to-end token rate — единственная решающая метрика; microbench информирует, не решает
2. A/B/A чередование, median-of-3, greedy где возможно
3. Каждый opt-in defaults OFF если не bitwise-identical
4. Negative results документируются в feature-доке, не забываются
5. Каждый замер скорости — 2 конфигурации: fastest (TOPK_DECODE=1) и full quality
6. Never tune speculation на synthetic corpora (corpus acceptance trap)
7. KL gates пре-регистрируются до просмотра результатов

## 6. Replay-вердикты этой сессии (измерено на свежих трейсах, 2026-12-16)

**Dynamic cache admission — МЁРТВ для нашего режима** (закрывает T1.3):
replay на natural trace, cap 168: static oracle 54.8% (cheat), static blind 45.7%,
LRU dynamic 50.3% при **55.7 copies/token**, decayed-LFU 47.7% при 7.4 copies/token.
Экономика: +2% hits экономит 244MB/token compute, а 7.4 copies стоит 806MB/token
upload — NET NEGATIVE. Причина расхождения со star1872 (+34-57%): их эксперты
NVFP4 2.7MB (copies почти бесплатны), наши Q2_K 109MB. Routing near-uniform —
temporal locality слабая. **Static placement является правильной архитектурой,
мы в 2% от oracle ceiling. Dynamic admission не реализовывать.**

Следствие для стратегии decode: hit-rate capped ~53-55% VRAM capacity и это
почти потолок. Оставшиеся рычаги decode — только speculation (linchpin:
narrow-batch verify cost amortization) или радикально новые идеи.

## Update — session 4 (drain hunt, commits 387c865..bfb762d)

**Prefill pathologies eliminated** (sync-bisection methodology, TENSORHIVE_DDL_PROBE):
- host_register(33GB) ran unconditionally at layer-0 — 1.4-1.6s device-wide paging hidden
  in the first downstream sync; now deferred until first genuinely wide expert
- device merge per-token sync memcpys (504 stream drains/width-9-prefill) — batched
- attention weights now preloaded in 4 parallel threads at startup (was lazy pageable
  memcpy inside attention segment — fixed cost independent of batch width)

Measured: 9tok prefill 3.9→0.8s stable; long prefill 12.9-15.7s but **machine variance
x2 on long runs (gpuw-wall 3241 vs 7150 identical configs) — thermal/memory degradation,
long A/B measurements require interleaved repeats**.

**Remaining big levers (unchanged priority)**:
1. batchv3 kernel efficiency — 3.1 TMAC/s compute-bound at width 72 (microbench
   isolated from machine noise — iteration is reliable even on degraded machine)
2. two-stream pipelining: chains on separate stream, norm-download waits only for
   attention (real dependency analysis: ff-add needs chains, norm download does NOT)
3. speculation verify cost — unverified whether merge-fix changed narrow-width economics

### batchv3 kernel ablation (nvcc microbench, width-72, machine-noise-isolated)
- v3 baseline 2.81 TMAC/s; v4 coefficient-hoist WORSE (register pressure)
- v5 drop-qsa-dp4a WORSE — kernel NOT dp4a-throughput-bound; group-sum precompute dead end
- v6 stripped (loads+dp4a only, no fp scaling) only 3.5 TMAC/s — arithmetic is not the wall;
  the bottleneck is memory-access/latency structure (per-4-byte activation loads).
  Future kernel work must target vectorized/widened activation loads and shared-memory
  staging, NOT arithmetic reduction. fp16 MMA / tensor-core paths do not address the wall.

### batchv3 kernel scaling study final (nvcc microbench, noise-immune)
- **Throughput ceiling ~3.3 TMAC/s is FLAT from width 4** (0.122ms@w4, linear to 2.47ms@w72)
  — no width-amortization loss exists; weight-decode repetition is irrelevant because
  weight reads are NOT the bottleneck at any width
- dp4a IS native hardware on sm_120 (IDP instructions in disassembly, not emulated)
- No register spills anywhere (v3 56 regs, v7 64); occupancy not obviously collapsed
- Every arithmetic-reduction variant NEUTRAL-OR-WORSE: coefficient-hoist -14%,
  qsa-elimination -25%, group-of-8 -20%. Instruction stream per idx: ~1.2 LDG per IDP
- VERDICT: scalar dp4a path is at its structural ceiling; only tensor-core MMQ fragment
  restructure (q2k bits -> MMA tiles) can fundamentally change per-MAC cost — large
  project, requires ncu stall analysis first (Nsight Compute NOT installed on this machine —
  install is a prerequisite for any further kernel work; blind iteration proven useless)

### batchv3 kernel — ncu profile characterization (final, session 4)
Nsight Compute IS installed: `C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\target\...\ncu.exe`
Profile of gemv_q2_k_batchv3 width-72 production shape:
- **L1/TEX throughput 86% — the bottleneck**; DRAM 1.7%, L2 56%, Compute-SM 74%
- 335M LSU wavefronts vs 147M LSU instructions = **2.3 wavefronts/instr** — the warp
  splits into 4 octets each reading a DIFFERENT q2k block's activations: one warp-load
  spans 4 discontiguous 32B segments instead of 1 contiguous 128B line
- L1 hit rate 82% (activations resident — memory CONTENT is fine, TRANSACTION STRUCTURE is not)
- Occupancy 70% achieved / 75% theoretical (register-limited: 56 regs)
- Shared-memory staging proven NET-NEGATIVE (v8 1.56 vs 2.89 TMAC/s): LSU pipe serves
  shared too, staging cost duplicated per block, occupancy drops
- Future surgical direction with expected value: restructure lane-to-block mapping so
  each warp-load is fully coalesced (one warp = one block, contiguous activation reads)
  — potential 1.3-1.5x; also da[b*8..+7] vectorizable as 2×float4 instead of 8 scalar
  loads (-6 wavefronts per token-tile). Full MMQ tensor-core restructure remains the
  only path past ~2x but is multi-day expert work.
- Given gpuw-wall is only ~26% of long prefill, kernel surgery max payoff ~1.5-3s;
  CPU-side segments remain the larger target

### MACHINE VARIANCE ROOT CAUSE — thermal throttling (session 4 finale)
The x2 long-run variance is GPU thermal throttling, confirmed by nvidia-smi:
- idle/light load: SM 1672-1755 MHz; sustained GPU load: collapse to 697 MHz
  (even 217-375 MHz transients) vs 3090 MHz max — a 2.5-4x clock swing
- sustained temperature 84-89°C; laptop thermal envelope shared with CPU
- Implications: (1) all sustained-workload measurements must control thermal state —
  measure after saturation for production-representative numbers, or interleave A/B
  tightly; (2) microbench burst numbers are BOOST-clock numbers, not sustained reality;
  (3) GPU-heavy prefill offload economics are thermally diminished in sustained use —
  the CPU/GPU expert split optimum shifts toward CPU under thermal saturation;
  (4) perf/WATT becomes a first-class metric on this hardware

### Sustained thermal degradation curve (measured, bench width-72)
batchv3 throughput under continuous load: t=1s 2.86 TMAC/s @1605MHz degrades to
t=12s 1.60 @262MHz, then stable plateau **~1.6-1.65 TMAC/s = 56% of burst**.
Throttle response is immediate (1-2s of sustained load) on a heat-soaked machine.
- CPU team rate 0.45-0.52 TMAC/s is thermal-independent — sustained GPU advantage is
  ~3x not 6x, but offload remains correct (upload cost is copy-engine, less affected)
- ALL kernel microbench numbers in docs are burst-state; multiply by ~0.56 for
  sustained-production estimates
- Measurement protocol: GPU benchmarks must report thermal state; A/B comparisons
  valid only interleaved within the same thermal epoch

### CPU expert kernel width-scaling — verify economics decoded (noise-immune microbench)
examples/wscale.rs / wscalepar.rs, production q2k gate shape (33MB, DRAM streaming):
- serial per-token cost: w1 0.487us → w4 0.319us/row — multi-token sharing gives only
  1.53x at width 4 (kernel is dependency/compute-bound, not memory-bound — confirms
  AGENTS.md single-core finding)
- **parallel team: w1 is memory-bound (43.5 GB/s ≈ ceiling), per-token 0.046us/row;
  w4 compute-bound (14.6 GB/s — memory idle), per-token 0.034us**
- Verify arithmetic: width-4 verify pass = 0.138us/row vs 4 sequential decodes
  4×0.046=0.184 — speculation compute saving only ~25%, NOT the naive 4x.
  Speculation's real win must come from amortizing FIXED per-token overheads
  (sync/launch/attention — the ~2ms/layer decode floor), not expert compute
- PRIORITY REORDER: decode fixed overhead (~120ms/token non-expert per AGENTS.md
  decomposition) is the largest decode lever — bigger than speculation, bigger than
  any expert-path work. Speculation is a multiplier ON TOP of whatever the fixed
  floor is — cutting the floor first multiplies everything

## Update — session 4 final: THE LATENT DEFAULT-CONFIG BUG (biggest find)

**The default engine configuration was silently crippled for the project's entire
history**: TENSORHIVE_STATIC_PER_LAYER defaulted to 0 → zero static VRAM placement →
ramtier miss-set estimation covered all 48.9 GB of experts → never fit free RAM with
the 10 GB reserve → silent fallback to disk-reread zero-copy decode at 0.4-0.8 tok/s.
Whether any historical run was fast depended on an ENV VAR being set — an undocumented
activation lottery that explains much of the cross-session decode variance attributed
to hardware. Fixed: placement depth auto-derives from the VRAM cache budget
(ceil division), fill is rank-interleaved so budget truncation drops least-popular
ranks uniformly. Verified default config: 141 static + 307 ramtier experts,
decode 6.98 tok/s fast-config, prefill 0.8s, coherent full-quality.

**Decode floor decomposition (fixed config, fast mode, ~96-130 ms/token)**:
- moe host 61-104 ms — CPU-expert compute from ramtier, memory-bandwidth-bound — the whale
- dl 18-28 ms — per-layer norm download sync latency (~0.4 ms × 56 layers, WDDM pipeline)
- chain 6-8 ms GPU work — small
- resolve 0.00 — ramtier absorbs all resolution; the tier architecture is fully operational
- Speculation copy-test: 237 vs 300 ms/token interleaved (+21%) but prompt did not
  produce a true copy workload — rigorous re-test still owed

## Update — speculation re-test AFTER session-4 fixes + library evaluation

**Speculation is now NET-POSITIVE — verdict overturned** (was zero-speedup pre-fixes):
true-copy workload (explicit copy instruction, 100% acceptance, draft-k 6):
baseline 192 ms/token vs speculative 142 — **+35% interleaved**. Verify width-7 pass
costs ~5.2x single decode — amortization still weak (union-inflation + narrow-width
batch scaling) but the session's batch-path fixes (merge batching, drain removal,
batchv3) crossed the breakeven. Matches ninfer-05's +42% on copy workloads.
NEXT LEVER: verify cost structure — width-5..7 expert-union memory bandwidth;
when that amortizes, speculation approaches its 7x ceiling on copy workloads.

**External library evaluation (web research, 2026)** — full version in conversation:
- No library computes k-quants — confirmed permanently; only ggml derivatives
- Tensor-core rewrite reference: **llama.cpp MMQ (int8 tensor core mma.sync,
  q2_K per-halfblock q8_1 trick PR#7921) + Marlin kernel design**; both use
  Ampere-era atoms that are what sm_120 actually executes (tcgen05 is sm_100-only!)
- CRITICAL VALIDATION: mul_mat_vec (dp4a-style) beats MMQ at batch 1-2 EVEN ON
  RTX 5090 — crossover batch 4-8 (PR#26079 measured on sm_120). Our decode path
  is correctly dp4a; batchv3 wide prefill IS in MMQ territory
- CUTLASS flagship Blackwell paths sm_100a-only — dead end; TensorRT-LLM int4
  does not even run on sm_120 ("SM120 GEMM only supports nvfp4")
- CPU: nothing beats custom VNNI; oneDNN u2/u3-WOQ exists but needs repacking,
  AVX2-VNNI path unproven, no k-quants support
- If ever requantizing: trellis (EXL3 / ik_llama IQn_KT) dominates 2-3bpw quality;
  NVFP4 is the only vendor-supported 4-bit path on sm_120
- FlashInfer attention integrable from Rust (baracuda-flashinfer precedent) but
  low ROI — attention is small vs the fixed overhead floor

## Update — session 5: speculation economics measured per-config + MMQ reference located

**draft-k tuning: UNDECIDABLE at machine noise floor** — same-config variance across
rounds (8.9 vs 6.2s decode-sum) exceeds cross-config differences; default draft-k 6
kept. Longer drafts weakly trend better but unprovable without many more repeats.

**Speculation per-config verdicts (copy workload, 100% acceptance)**:
- full-quality top-2: +35% (192→142 ms/token) — solid net-positive
- fast top-1: neutral (5.8 vs 5.3s single-run, within noise) — top-1 halves expert
  work per token, union-inflation of verify hurts relatively more
- decode-sum in good thermal states ~110-144 ms/token speculative vs ~192 baseline

**dl sync analysis: structurally inherent** — per-layer norm download cannot overlap
same-layer work (routing needs the norm; attention of l+1 needs ffn output of l).
The serial dependency chain is fundamental; speculation is the amortizer for this
cost class, not pipeline tricks. Deprioritized.

**MMQ feasibility confirmed, reference implementations located locally**:
- /d/infer_research/repos/llama.cpp/ggml/src/ggml-cuda/mmq.cuh (1287 lines, MIT) —
  has genuine int8-MMA q2_K path: ggml_cuda_mmq_vec_dot_q2_K_q8_1_mma +
  load_tiles_q2_K; dp4a variants exist for non-mma fallback only
- /d/infer_research/strata_forks/repos/zsariboga/src/prefill/moe_mmq.cu (752 lines) —
  MoE-expert MMQ prefill integration reference, closest to our use case
- effort estimate: multi-day expert port; only pays at effective batch 4-8+
  (wide prefill experts), never for decode — matches both llama.cpp crossover
  data (PR#26079 on sm_120) and our kernel characterization

## Session 6 — P0 union-inflation QUANTIFIED: speculation is near its memory floor

Instrumentation added: PASS_NARROW/WIDE counters in moe_ffn_batch (narrow passes
in the batch path are exclusively verify — width-1 decode never enters it),
printed as [+] union-inflation at end of generation.

**Measured on copy workload (100% acceptance, width-7 verify passes)**:
- 0.86 distinct experts/token/layer vs 2.0 sequential top-2 — memory traffic
  amortizes 2.3x per token. Union per pass ~6 experts/layer (3.0x inflation per
  pass) but spread over 7 tokens
- cpu-only fraction: 0.53 e/tok; gpu-resident share in verify ~38% — consistent
  with decode hit rates
- Width histogram inside verify passes: width1 ~51%, width2 ~31%, width3+ only
  ~18% of cpu expert-visits — multi-lane shared-decode barely engaged; the
  saving is union-driven streaming amortization, NOT width-sharing compute
- Verify-pass byte floor: 3.7 cpu-experts x 109MB x 56 layers = 22.6 GB/pass vs
  7 sequential tokens ~55 GB — the measured +35% end-to-end at 100% acceptance
  is close to what the byte savings permit once non-amortizing compute
  (width-scaling only ~0.65-0.7x per token even when shared) and fixed per-pass
  costs are accounted

**Verdict: speculation on copy workloads is near its structural ceiling.**
Further gains are incremental (draft length — noise-bound), not structural.
Natural workloads with acceptance <100% invert economics fast. Do NOT invest
more in verify-cost reduction — the floor is memory bandwidth itself, shared
with decode. Redirection: any bandwidth improvement (large pages tier etc.)
lifts speculation and decode together.

## Session 6 — P1 warp-per-block probe: numerically VALIDATED, but slower (negative)

The coalescing redesign was implemented exactly (docs/bench-q2k-v10real.cu with
full validation harness — first time kernel work has numeric correctness checking):
- q2_K inverse mapping derived: position p -> qs byte (h*32+s), bit-pair j=(r>>5),
  lane L owns positions L*8..L*8+7 — contiguous weights AND contiguous activations,
  never crosses scale/quant-group boundaries. Math verified against v3: 99.99%
  of outputs within fp-reorder noise (mismatches ~1e-3 borderline on near-zero
  outputs; a real indexing bug would corrupt 1/8+ of outputs completely)
- PERFORMANCE: v10 2.77ms vs v3 2.43ms — 14% SLOWER despite perfect coalescing

**Diagnosis**: per-block setup cost (2x h2f bit-twiddle chains, scale loads,
loop overhead) is paid 24 times per token-group vs 6 in v3 — the setup arithmetic
is comparable in volume to the entire dp4a count. Additionally weight loads are
inherently 4x redundant across j-group lanes (each byte holds 4 bit-pairs needed
by 4 different lanes) — coalesced but multiplied.

**Next-step hypotheses if this direction is resumed** (each a compile-measure cycle):
1. vectorize h2f via half2 intrinsics + hoist scale-nibble math out of token loop
2. shuffle-based cooperative load: 8 lanes load disjoint block bytes, shuffle-exchange
   to kill the 4x redundancy (shuffle cost vs L1-hit load cost — unclear win)
3. unroll b-loop and interleave tokens deeper to hide setup latency
Effort-to-value is poor vs MMQ: any further work here should first answer
"why does llama.cpp mvq dp4a beat MMQ at batch 1-2 but not at 4+" — the answer
may be that this kernel shape is simply near its own ceiling regardless of mapping.

## Session 6 final — coalescing direction CLOSED with mechanism-level evidence

Critical correction: production kernels.cu h2f ALREADY uses hardware __half2float —
the bench baseline was handicapped by a bit-twiddle copy. With h2fhw in both:
v3 2.28ms/3.17 TMAC/s vs v10-warpblock 2.20ms/3.29 — only +4%.

**Decisive ncu measurement on v10**: lsu wavefronts 144M / 113M requests = 1.27
per request vs v3's 2.3 — the coalescing redesign achieves EXACTLY its design
goal (near-perfect memory transaction structure), yet end throughput barely
moves. Conclusion: L1 wavefronts were a correct observation but NOT the causal
bottleneck — the kernel is limited by total instruction issue/latency volume
(929M instructions), not memory transaction efficiency. The 4x weight-load
redundancy inherent to contiguous-activation mappings eats the wavefront win.

**Deep structural finding** (why every redesign circles back): q2_K interleaving
means contiguous-weights and contiguous-activations are mutually exclusive
without either 4x weight redundancy (v10) or scattered windows (v3). The only
escapes: (a) activation permutation into weight-byte order — foldable into the
q8 quantization step at zero marginal cost, requires engine-side repack +
revalidation; (b) weight pre-swizzle at model-load time in VRAM; (c) MMQ tensor
cores with their own layout — which is exactly why llama.cpp's answer to this
wall is MMQ, not further dp4a surgery.

**Direction verdicts, final**: dp4a kernel micro-optimization CLOSED at ~3.2-3.3
TMAC/s ceiling for this shape (batchv3 production already optimal within its
class). All future GPU-side expert-compute effort -> MMQ port for wide widths
only. Validation harness (docs/bench-q2k-v10real.cu) is the durable artifact:
numeric correctness checking is now mandatory practice for kernel work.

## Session 7 opening — strategic synthesis: the system is bandwidth-saturated

Cross-checking all floor analyses against each other:
- decode: 7.9 GB cpu-expert bytes/token at top-2 with 35% gpu-hit; at large-page
  bandwidth ~58 GB/s the floor is ~136 ms — measured total decode ~117 ms
  INCLUDING non-expert work means effective bandwidth is even better; decode is
  AT the memory floor, not near it
- verify passes: within ~10% of their floor (session 6)
- hit rate in the resident regime is IRRELEVANT to streaming cost: every expert
  visit streams 109 MB through the cores whether it was a hit or not — hits only
  decide disk-vs-RAM, and nearly everything is RAM/VRAM resident now
- PCIe split-compute dead end confirmed by measurement (8.2 GB/s kernel reads,
  copy engine starves under CPU memory pressure)

**Bytes/token is the only metric left.** Three ways to move it:
1. fewer bytes stored per weight — requantization (model-side, quality risk)
2. more tokens per byte read — speculative decoding amortizes THE FLOOR ITSELF:
   width-7 verify reads each expert once for up to 7 tokens (0.86 vs 2.0
   e/tok). This is why speculation is not just latency-hiding here — it divides
   the bandwidth floor by the amortization factor
3. top-1 routing at decode — halves bytes, exists (TENSORHIVE_TOPK_DECODE=1)

Consequence for priorities: the remaining high-value research direction is
ACCEPTANCE-QUALITY speculation on natural/agentic text — longer drafts, better
draft sources — because every accepted token is pure bandwidth-floor division.
Copy workloads are already maxed (100%); natural text is the open frontier.
MMQ remains valid but bounded (12-17% long-prefill, see mmq-port-design.md) —
it does NOT move the floor because GPU wide-expert GEMM is the one component
that is not bandwidth-limited in the first place.

## Session 7 — natural-text speculation: the constraint is draft EXISTENCE

Measured on conversational natural text (write+explain prompt, 96 tokens):
ZERO verify passes — the ngram lookup never fires because natural text does
not repeat exact 4-token spans within the history window. Decode ran at the
unspeculated rate (~201 ms/token). The draft mechanism is exact-match lookup
over full history (prompt+generated): copy/structured workloads fire often,
conversational text essentially never.

Implication: speculation upside on natural text is gated by draft-source
quality, not acceptance tuning. Realistic directions: smaller n with
acceptance-aware tuning (more fires, lower hit rate), repetition-rich
workload targeting (code/JSON/structured output repeat n-grams naturally),
or model-based drafting (no small model exists — research-grade effort).
This is a workload-dependent feature, not a universal decode win.

## Session 7 — adaptive speculative engagement: measurement-based, validated

Workload map measured (draft-n 4, draft-k 6): copy 100% acc/+35%, JSON 72% but
~2.2 tokens/pass breakeven firing 5%, code 33% net-negative, conversational
zero firing. draft-n 2 dead (0% acceptance — exact-copy continuations after
2-token matches are essentially never right).

**Feature**: rolling-window comparison of verify ms/token vs plain ms/token —
no acceptance modeling, no magic constants, self-tuning across thermal states.
Suppression cooldown with exponential backoff 64->512 tokens (without backoff
the re-test cycle cost ~2.8s per 128 tokens on negative workloads). Critical
bug caught in review: the drafts-empty path `continue`d past the accounting —
plain iterations never entered the comparison, suppression could never trigger.

Validated: copy workload unaffected (full engagement, 100% acceptance),
JSON/code suppression engages within one 24-iteration window, speculative
overhead on negative workloads now ~0.4% (26.4s vs 26.3s baseline decode-sum —
noise). Speculation is now safe to leave enabled by default: never slower than
plain greedy by more than noise, full upside where repetition exists.

## Сессия 8-9 — MMQ phase 1: решающий позитивный результат (commit fe75620)

**Вердикт: tensor-core MMQ для q2_K подтверждён численно и по throughput — 3.4-6.4x над dp4a на production shapes.**

Standalone bench (docs/bench-mmq-q2k.cu, harness pattern: vendored instance obj + 80 строк host-stub'ов ggml):
- numerics: impulse 0/131072 exact, dense 0/1008 в fp16-noise (maxrel 1.65%)
- rows 16384 × cols 6144: width 8 → 11.1 TMAC/s (J8), width 16 → 18.4 (J16), width 32 → 20.0 (J32), width 72 → 21.2 (J32) — dp4a ceiling 3.3
- J должен соответствовать width (padding columns тратят compute); широкие батчи предпочитают J32 тайлы (SM occupancy)

**Методологическая ловушка (зафиксирована навсегда)**: валидация quantized kernel против fp32 reference с НЕквантизованными активациями — ложный FAIL ~20% на near-zero outputs; эталон обязан использовать quantized-dequantized активации.

**Caveat для phase 2**: bench переиспользует одни веса — 33MB частично сидит в L2 (48-64MB на 5090) — абсолютные цифры hot-cache; отношение к dp4a (instruction-volume аргумент) cache-независимо и направленно надёжно. Production-валидация в phase 2 — решающая.

### Phase 2 architecture analysis (integration surface исследована)

Интеграционные точки: moe_ffn_batch (engine.rs:4228), batchv3 dispatch (cuda.rs:401-403, 1825-1826, 1948). Ширины prefill-экспертов: prompt×top2/8 — типично 30-130 — глубоко в MMQ-territory.

**Ключевая архитектурная проблема**: tensorhive грузит kernel'ы как PTX через driver API и запускает из Rust напрямую — host-dispatch логики MMQ (stream-k решение, fastdiv, shared-mem расчёт, J-selection) в PTX нет. Варианты:
1. репликация launch-логики в Rust (~100 строк аккуратного кода: fastdiv init, config table для q2_K/Ampere, stream-k heuristic) + mangled-name lookup инстанцированных templates из PTX — fragile к nvcc-версии но detectable (fallback на dp4a)
2. DLL-shim с host-логикой на C++ — требует context-sharing танца с driver API, extraction из embedded bytes
3. выбрано направление: вариант 1 — PTX в тот же kernels.ptx через build.rs, mangled names извлекаются скриптом при сборке (deterministic для pinned nvcc), runtime проверка + graceful fallback

Ещё нужно: device-side quantize kernel f32→q8_1_mmq D2S6 (маленький, написать самим — логика задокументирована в bench harness), width>=8 dispatch, валидация greedy batch==sequential.

## Сессия 10 — MMQ phase 2: production integration, 2.2x long-prefill (измерено)

**Вердикт: tensor-core MMQ в production — крупнейший prefill-выигрыш проекта.**

Phase 2 завершена по плану из сессии 8-9:
1. slim instantiation TU (src/cuda/mmq-slim.cu) — J{8,16,32} fallback=false force_tiling=true, 381KB PTX через build.rs, driver-API module в cuda.rs
2. Rust launcher: fastdiv реплика + config table + shared-mem formulas — validation 0/888 maxrel 0.0041 (examples/mmqvalid.rs)
3. device quantize f32→q8_1_mmq D2S6 с ids-gather — точная реплика upstream quantize.cu логики
4. dispatch в batchv3 hit-chain И wide-miss chain при width>=8 за TENSORHIVE_MMQ=1

**Критический интеграционный факт**: wide-miss offload path (RAM/disk-resident эксперты, стримящиеся через gpuw slab) — это большинство prefill compute; интеграция ТОЛЬКО в hit-chain (VRAM-resident) дала бы малую долю выигрыша. Оба пути покрыты.

**End-to-end interleaved A/B, 4029-token prefill (ctx 4200, cache 19968MB, все 448 экспертов resident VRAM+RAM tier — compute-bound режим)**:
- OFF: 359.8s / 422.7s; ON: 178.2s / 175.9s — **mean 2.21x speedup, тайминги ON стабильны (1.3% спред)**
- greedy output когерентен; diverges от dp4a только fp-noise уровнем (D2S6 per-64 vs per-32 activation quantization — иное но валидированное округление)

**Архитектурные заметки**:
- dp4a down-projection (q3_K) после q2_K MMQ становится доминирующим элементом chain: width ~1000 per expert — gate 30ms+up 30ms+down 30ms dp4a-only → 5+5+30 с q2k-MMQ
- set_attr лимит shared memory: exact 64KB (sm_120 opt-in) — rc=1 без него
- mmqscratch grow-to-fit per-expert (max cols = expert_ff для down)

**Следующий шаг в работе**: q3_K MMQ instantiation (D4 activation layout, без sums — дешевая реплика) — цепочка до ~5+5+8ms, потенциал ещё ~2x chain-time.


## Post-MMQ prefill decomposition (2024-12-17, commits post-81b5fa4)

**Measurement hygiene restored.** The original A/B (90s vs 350s, 4.1x) and
later same-binary runs (34-43s) disagreed in absolute terms; a same-session
control puts dp4a-OFF at 305s vs MMQ-ON 43s — the speedup ratio is 4-7x
depending on machine state (the dp4a baseline is far more sensitive to host
memory contention because it moves more bytes through CPU compute). Absolute
prefill times are not portable across sessions; only same-session ratios are.

**Dense attention projections**: measured as large phase-times (qkv 10-20ms,
oproj 9-18ms per layer/chunk) but MMQ-izing them is performance-neutral —
the phase events measure stream-idle, not compute; at width>=512 weight reads
amortize and dp4a batchv3 was never the critical path. Infrastructure kept
(validated). Lesson: CUDA-event section timings on a starved stream measure
host/dma dependencies, not kernel cost — never optimize them directly.

**Prefill chunk width is structural**: default 512 -> 1024 gives 42.6 -> 29.7-34.0s
(~30%). Hypothesis: wide-miss experts re-stream RAM->VRAM per chunk with zero
cross-chunk persistence, so streaming volume scales with chunk count (8x
redundancy at 512 for a 4K prompt). chunk 2048 degenerates to 213s —
uninvestigated capacity interaction, do not cherry-pick chunk sizes blindly.
The endgame fix is the layer-major restructure (batch all chunks' tokens
through each expert in one pass — streaming redundancy eliminated by
construction, plus maximal expert widths), but overlap quality and the true
DMA-vs-compute split must be measured first (PF_GPUW_BYTES / gpuw-wall
counters exist for exactly this).


## nsys decomposition — puzzle SOLVED (2024-12-17, post-c616915)

Full-systems profiling of the 4K prefill (Nsight Systems, cuda trace):

| kernel | total | instances | verdict |
|---|---|---|---|
| mul_mat_q q2_K J32 | 4.41s | 1878 | expert gate/up + attn_q |
| mul_mat_q q3_K J32 | 1.96s | 883 | expert down |
| gemv_q8_0_batch | 1.84s | 224 | **catastrophe — see below** |
| attention kernels | ~1.0s | — | real but not dominant |
| HtoD memcpy | 4.65s engine-time | 5585 | overlapped, not critical |

Everything sums to ~9s of kernel time for a ~30s wall — GPU ~90% "busy"
per dmon yet power draw is only 36W at SM 1785 MHz (vs ~2.9GHz boost) —
the workload is latency-bound throughout, never power/compute-saturating.

**gemv_q8_0_batch was the hidden bandwidth vampire**: the v1 batch kernel
re-reads the entire weight row per token with zero sharing — 8.2ms for a
3.2-GMAC k/v gemm, i.e. ~6.6GB HBM traffic per instance, **~1.5 TB per
prefill** — that is what saturated the memory system and suppressed every
other kernel's throughput. q8_0 MMQ instantiation (type8, D4 activations,
sram stride 76) replaced it: prefill dropped ~30s -> ~21s — a 5x-larger
win than the kernel's own execution time, confirming the contention
mechanism. Lesson: in latency-bound regimes, killer traffic is invisible
in per-kernel time — memory-system-wide effects dominate.

**Production MMQ throughput scaling** (per-instance from nsys):
5.8 TMAC/s at width<64, 6.7 at 64-127, 7.5 at 128-191, 8.6 at 192-255,
~9.5 at 256-447, 10.7 at width ~600 — vs 20+ in the hot-cache standalone
bench. Two mechanisms: (a) memory contention from the q8 vampire (now
removed — re-measure!), (b) SM clocks 1785 MHz vs boost ~2900 at only
36W draw — the GPU never ramps because kernels are latency-mixed.
Width is the strongest throughput lever visible: the layer-major
restructure (all chunks per expert in one pass, widths 1000+) attacks
exactly this curve AND the per-chunk fixed costs simultaneously.


## Update — session 5 (2024-12-17, commits 389efd3..cafb23d+): MMQ завершён, стена перенесена в streaming

### Что реализовано за сессию (закрывает Tier-2.6, Tier-2.7, Tier-3.13 плана)

| Фича | Коммит | Измеренный эффект |
|---|---|---|
| MMQ q2_K/q3_K tensor-core expert chains (width>=8), vendored llama.cpp | 81b5fa4 | dp4a 350s → MMQ 88s на 4029-token prefill — **4.1x**, greedy bit-identical |
| MMQ q5_K dense projections + attention dispatch | a6cd44b | в составе пути |
| MMQ q8_0 для attn_k/attn_v | 523507d | prefill 30s → 22s (эпоха до prefetch) |
| Prefetch-ahead expert streaming + ring slots + hit-chain sync removal | b1cb0b3 | короткий probe 18.1 → 7.5s |
| VRAM auto-sizing expert cache vs ctx/slab/planes/dense | 5dd3fca | убивает overcommit-ловушку при больших ctx |
| Attention scores/probs cap 64 rows + sub-batched cublas | 678bb2d | -1.6GB planes при c2048; c2048 стал лучшим чанком |
| TENSORHIVE_ATTN_SCAP=256 | cafb23d | interleaved: 19.7s vs 22.6s (scap64) на полном prefill |
| mmap page-warming pool (6 threads) в prefetch production | uncommitted | НЕВАЛИДИРОВАНО — первый A/B неубедителен |

### ПЕРЕВОРОТ ПОНИМАНИЯ BOTTLENECK — GPU starving, не kernel-bound

Измерения полного prefill (4029 токенов, ctx 4200, c2048, slab 2048):

1. **GPU SM utilization 1%, power 37W** (nvidia-smi, 3 сэмпла mid-prefill) — GPU простаивает
   почти всё время. Kernel-floor гипотеза МЕРТВА: MMQ уже быстрый, ядра успевают.
2. **Streaming rate 3.05 GB/s** (upbytes 35.9 GB за pass 11.8s) — вот реальная стена.
   Для сравнения: диск 13.4 GB/s, copy engine 54 GB/s, mmap single-thread fault 1.6 GB/s.
3. **Fault scaling подтверждён** (examples/faultprobe.rs): 1 поток 1.61 → 4 потока 8.62 →
   8 потоков 10.51 GB/s. Параллельный faulting масштабируется почти до дискового потолка.
   Copy stream фолтит страницы последовательно одним потоком — вот почему 3 GB/s.
4. **c4096 ≈ c2048** (24-27s interleaved, noise ±3s) — halving streaming volume НЕ помогает.
   Объяснение: стоимость стриминга — COLD first-touch faults уникальных байт; pass-2
   при c2048 рестримит уже тёплые страницы (дёшево). Циклическая избыточность дешёвая,
   уникальный холодный объём одинаков при любом чанке → **layer-major restructure МЁРТВ
   как ценность** (его главный выигрыш — устранение re-streaming — ничего не стоит).
5. cache extremes: 4GB → 58s vs 15.5GB → 28s — резидентность всё же важна: resident
   эксперты вообще не платят fault-cost. Но marginal gains малы в рабочей зоне.

### Скорректированные приоритеты (заменяют Tier-1/2 для prefill)

1. **Streaming pipeline parallelization — ГЛАВНЫЙ и почти единственный рычаг prefill**
   Цель: 3 → 10+ GB/s. Пути:
   a. mmap warming threads (реализовано, валидация) — fault вперёд copy stream.
   b. Direct-IO overlapped reads в pinned staging (инфраструктура tier.rs есть,
      13.4 GB/s measured) + DMA copies без staging — окончательная форма если
      warming недостаточен.
   c. Readahead ordering: sequential locality важнее queue depth (27MB random blocks
      1.89 GB/s vs sequential 15.6) — очередь warming должна группировать по
      file-offset, не по expert-id порядку. НЕ реализовано — потенциально важно.
2. **Resident coverage** — каждый resident эксперт нулевой fault-cost. VRAM budget
   auto-sizing есть; дальше — только качественно новые идеи (сжатие?).
3. Router-on-device (download 50MB→2MB/слой) — ~1s/prompt класс, второстепенно.
4. Kernel work — ЗАКРЫТО для prefill: GPU starved, ядра не при чём.

### Dead list additions (доказано этой сессией)

- **Layer-major prefill restructure** — c4096 single-pass не быстрее c2048; re-streaming
  дешёвый потому что тёплый. Не делать никогда в текущей memory-иерархии.
- **MMQ width-efficiency tuning** — GPU utilization 1%: ядра не bottleneck. Все kernel
  проекты для prefill закрыты до устранения starvation.
- **slab 4096 / deeper ring** — 36s vs 22-27s при slab 2048 — хуже (cache squeeze).
  Ring depth 2 достаточно.
- **CPU+GPU hybrid split prefill** — CPU lane 0.45 TMAC/s vs GPU MMQ 10+ TMAC/s —
  4% максимум; не стоит сложности.

### Методологические добавления

- Машина ВСЕГДА троттлит (охлаждение не справляется — пользовательское ограничение);
  абсолютные замеры сравнивать только interleaved/within-session, noise band ±3s
  на полном prefill. Не использовать троттлинг как объяснение — он baseline.
- nvidia-smi utilization/power — обязательный первый замер любого bottleneck-анализа;
  1% utilization полностью инвертировал картину этой сессии.
- upbytes instrumentation обязана считать ВСЕ пути копий (prefetch production был слепым).
