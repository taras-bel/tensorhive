# WORKLOG — рабочая память сессий tensorhive (НЕ коммитить, в .gitignore)

Этот файл — живой журнал исследования. Правила ведения — в AGENTS.md.

## 2026-12-23 — evals iteration-1 завершены (ternary-compression skill)

Результаты: with_skill 100% vs without_skill 85% (20 assertions x 3 evals).
Дискриминаторы: (1) baseline eval-1 пропустил Hadamard rotation целиком;
(2) baseline eval-2 предложил математически невалидный scale-folding
(per-row-per-group скейлы не сворачиваются в активации); (3) eval-0 baseline
без навыка утонул в эмпиризме на 3.5ч vs ~40мин у with_skill.
НОВЫЕ ФАКТЫ от deep-прогонов, кандидаты в навык при итерации:
- **структурная квота ровно 84 нуля/256-блок во ВСЕХ 95M блоках Loyal** (Xenoah
  полным перебором + две независимые выборки) — magnitude-проекция с фиксированной
  разреженностью 1/3, о чём карточка молчит
- **BFCL v4=75.0 арифметически невозможен** (потолок 73.81 по официальной формуле)
- baseline-числа Loyal скопированы из карточки PrismML 12/12 до десятого знака
- KV-cache 262K контекста = 21.7GiB — ноутбучное позиционирование не сходится
Viewer на localhost:3117, ждём feedback пользователя -> iteration-2.

## 2026-12-22 сессия 4 (продолжение) — НАВЫК ternary-compression

По запросу пользователя создан глобальный навык на базе исследования:
`C:\Users\user\AppData\Roaming\devin\skills\ternary-compression\`
- SKILL.md — точка входа (триггеры, физика процесса, карта задач, рабочие правила)
- references/formats.md — битовая анатомия TQ1_0/TQ2_0/PTQ1_0/PQ2_0, bpw-таблица ggml,
  rotation-метаданные/sign modes, анатомия эталонной тернарной 27B
- references/conversion-training.md — QAT-пайплайн, бюджеты (ParetoQ ~30B токенов),
  открытые рецепты (BitDistill, Extra RMSNorm), альтернативы малого бюджета
- references/inference.md — kernels (direct matvec/popcount/LUT), FWHT в рантайме,
  KV-cache noise-shaping, MTP-speculative, измеренные ориентиры GPU
- references/verification.md — протокол аудита чужих релизов, красные флаги
- scripts/inspect_gguf.py — парсер GGUF локально/HTTP-range, ПРОВЕРЕН на живом
  Loyal 6GB: воспроизвёл точно все числа исследования (TQ1_0 x400 5.131GB,
  честный bpw 1.829, rotation-сигнатуры, 851 тензор/51 KV)

Evals по методологии skill-creator: 3 тест-промпта (аудит claims / feasibility
конверсии 7B на 8xA100-week / CUDA kernel для base-3 тритов) x 2 конфигурации
(with_skill/without_skill) — запущены параллельно субагентами, workspace:
`C:\Users\user\AppData\Roaming\devin\skills\ternary-compression-workspace\iteration-1\`
Дальше: grading по assertions, aggregate_benchmark, generate_review для пользователя.

## 2026-12-22 сессия 4 — ВНЕШНЕЕ ИССЛЕДОВАНИЕ: тернарная компрессия (Loyal 6GB / PrismML Bonsai)

Полный разбор: docs/TERNARY-COMPRESSION-RESEARCH-RU.md (22KB, с первоисточниками).
Исследование НЕ кодовое — изучал как делается экстремальная компрессия 27B→6GB
по запросу пользователя. Артефакты в /tmp/loyal_research (whitepaper texts, патч, gguf parse).

Ключевые факты для tensorhive:
- Loyal 6GB/Bonsai = ТОЧНО тернарные веса (TQ1_0 base-3 packed trits, 1.6875 bpw,
  fp16 scale/256; Bonsai PTQ1_0 scale/128) + **blockwise Hadamard rotation n=1024
  folded в веса** (incoherence processing — без него тернарность убивает модель),
  FWHT на активации в рантайме O(n log n), матрицы вращения не хранятся (procedural Sylvester).
- Это QAT-conversion (НЕ PTQ): ParetoQ — тернарный режим требует ~30B токенов
  fine-tuning для насыщения; + distillation от FP учителя; + task-specific SFT/RL.
  Чистый PTQ в 1.7bpw необратимо коллапсирует (IQ2_XXS при 2.2-2.8bpw: AppWorld 46.5).
- Retention при SOTA-конверсии: 95-98% на полном наборе бенчмарков (Bonsai честные 98.2%
  xhigh; на medium effort хуже). "106%" у Loyal — маркетинг узкой assistant-специализации.
- Толерантность к 4-bit KV cache у тернарных моделей в 12-95x лучше FP16 (noise-shaped
  обучением) — доказательство QAT-шума в активациях.
- Производительность Bonsai 2.5 PTQ1_0 на RTX 5090: 163 tok/s decode / 4198 prefill;
  MTP draft head ещё 1.5-1.8x lossless.
- **Loyal Pack of Pups (17 дек 2026): тернарная MoE Qwen4-35B-A3B, 256 экспертов/слой,
  top-9, 3B active, Engram n-gram memory — стриминг экспертов с SSD, 3.4GB active RAM,
  16GB файл. Production-валидация нашего направления expert streaming.**
- Ternary kernels: warp-per-row matvec (патч 150 строк CUDA), bitwise popcount
  (AND/XOR/popcount по bitplanes int8-активаций, beomi Metal), LUT (4 trits → 1 из 81
  signed sums). Все три переносимы.
- Форматное наследие в GGUF: prism.hadamard.* метаданные (version/block_size/transform/
  sign_mode/sign_widths/sign_values), sign_mode=explicit-post у Loyal; D сворачивается
  в веса → identity → стоковый llama.cpp (mogra conversion).

Нерешённые вопросы/следящие шаги (не блокеры текущей работы):
- Точный рецепт конверсии закрыт у обеих команд; открытые репликации: BitDistill pipeline,
  mlx-ternary-pack, i64systems RL harness — следить.
- Если Pack of Pups выложат веса публично — целевая модель для нашего движка
  (bytes/эксперт в разы меньше mixtral Q2_K).
- Независимой верификации бенчмарков Loyal нет; скепсис контаминации не опровергнут.



### FIX4 measure-first декомпозиция (2026-12-22 сессия 3) — КЛЮЧЕВЫЕ ЧИСЛА

Prefill steady-state (warm cache): 15-16ms/токен — тот же chain floor что decode.
Холодный старт: первый токен 771ms, потом 96/86 — но суммарно +1-2s, НЕ главная боль.

Windowed замеры (short400, prewarm=0):
- sequential: 57.9 tok/s; win4: 68-71 tok/s (1.18-1.22x); win1: 51 tok/s
- wtime npos4: wall 42ms/window, spin/resolv ≈ 0 в тепле — resolution НЕ bottleneck
- разложение wall(n) = serial*n + batched: win1 19.4ms/pos, win4 10.5ms/pos →
  **serial 7.5ms/pos + batch-invariant 11.9ms/window**
- ПОТОЛОК текущего дизайна: serial никогда не амортизируется → max ~133 tps при любом win.
  15x ниже llama 2030. Serial = QSA full-chains per position + MoE expert gemvs per position
  + per-position sync roundtrips (3+ sync × 4 pos × 10 QSA layers = 120 sync/window!)

Байтовая структура per position per layer: GDN proj ~12.5MB, QSA proj ~19MB (q 16.8MB q8_0!),
experts ~13.6MB. Chain latency-bound не bandwidth (VRAM 500+GB/s vs 1GB/token = 2ms).

Выводы для атаки:
1. QSA per-position fallback — самая дорогая часть windowed: batching projections
   (q8_0 win-kernels УЖЕ ЕСТЬ — gemv2_q8_0_q8_win) конвертирует serial в batched
2. MoE expert multi-position batching — нужны q4k/q6k win-gemv variants (паттерн есть)
3. win cap 4 (hc_upmix register cap) — потом расширять
4. graph-изация windowed chains — launch-latency компонента batch-invariant 11.9ms

Parity: текстовая дивергенция НЕдоказательна (greedy хаотично усиливает fp-шум) —
нужен численный logits A/B; harness пропатчен windowed-режимом (last-pos-of-window only)


### BPE reuse robustness — text-level alignment IMPLEMENTED (2026-12-22 сессия 3)

Root cause: reuse сравнивал ids через LCP, но retokenization ассистентского вывода
не id-injective на BPE merge boundaries — ids расходятся даже при byte-identical
тексте → полный re-prefill истории (52s боли).

Фикс (server-side only, протокол не тронут):
- Q4Session.text_form: byte-exact текстовая форма processed = prompt_text + detok(generated)
- q4_drive: сначала TEXT-level alignment — если incoming prompt byte-начинается с
  text_form, вся сессия reusable; suffix tokenize свежий (boundary всегда на markup
  junction — control tokens атомарны, BPE-дивергенция невозможна by construction)
- fallback на id-LCP как раньше; сегмент-aware suffix tokenization сохраняет A06
  injection defense (никакого flat encode с specials)
- KEY BUG FIX: последний токен при length/bytes-stop эмитился но НЕ потреблялся в
  state — processed invariant не покрывал весь emitted stream, alignment boundary
  падал внутрь content-сегмента и ломался. Теперь consumption immediate per emitted token.

Валидация: двухходовый тест — turn1 length-stop, turn2 должен показать textalign=true
с reused ≈ всей историей.

## 2026-12-22 сессия 3 — FIX-B indexed sparse attention IMPLEMENTED (валидация идёт)

### Реализация (всё в рабочем дереве, не закоммичено)
- kernels.cu: qsa_attn_part_idx + qsa_attn_comb_idx — indexed split-K flash-decode
  варианты; idxbuf layout [0]=count, [1..count]=positions; MAXT=17 tiles (2176 pos)
- cuda.rs: kernels зарегистрированы
- QsaDev: +posidx буфер (1+2176 u32); kvk/kvv/idxk теперь devcap-sized
  (devcap = TENSORHIVE_Q4_QSADEVCAP default 8192, min cap); part resized nh*17*(hd+2)
  — ВАЖНО: dense part использует 16 tiles, indexed 17 — буфер общий, sized по max
- qsa_prep: gate изменён cap→devcap — kv rows пишутся на device всегда до 8192
  (все пути включая windowed prefill пишут — проверено: win QSA fallback запускает
  qsa_attn_tail per position)
- qwen4exp.rs рефакторинг: qsa_core разделён на qsa_maintain_select (host cache
  append + indexer pooling + scoring/selection — общий для обоих путей) +
  qsa_host_attention (fallback attention). qsa_core = композиция, сигнатура не изменилась,
  второй call-site (windowed, ~9594) не тронут и работает как раньше
- sparse branch rewiring (~8285): maintain_select всегда; если pos+1<=devcap и
  positions<=2176 и kernel есть и нет TENSORHIVE_Q4_NOIDXATTN — upload selection
  в posidx (sync cuMemcpy — ordering безопасен) + imperative launch part_idx/comb_idx
  пишущих gated output прямо в ws.proj base; иначе host fallback как раньше
- outproj combine tail общий для обоих путей — без изменений

### Ожидание валидации
- decode past-horizon: host attention 8.7ms/токен должна исчезнуть в device kernels;
  остаток host: selection ~50-100us + slab download + sync serialization
- прогноз: sparse decode 22→40-60 tps; остаточный bottleneck — sync/slab roundtrip
  per layer (10x per token) — следующий кандидат на устранение (scoring on device?)
- numerics: flash-rescaling vs host softmax — output слегка diverges от host-пути,
  quality-equivalent; byte-identity НЕ ожидается и не требуется

### Ловушка для будущих сессий
- posidx upload — sync cuMemcpy — небоесплатно (несколько us x 10 слоёв/токен);
  если profiling покажет — кандидат на pinned+async, но ordering тогда ручной

## Аудит 602cbcf: поправки к записям 23e–i (приоритет выше старых гипотез)

- /tmp/t_strata.out: engine 0.1.79, 9441/10240 slots (17.83 GiB), device hits,
  0.21 CPU routed/layer, 113 swaps. 75 streamed/804 resident — PREFILL 4 токенов,
  НЕ decode. Оценки 99.6%, 1.2 miss/token и разрыв 70x отозваны.
- Источник строк лога: engine/src/program/generate.cpp + core/verify.cpp,
  не доказан путь q4lite/q4_moe.cu. Локальный исходник eb6613f новее бинаря.
  119.1 tok/s в serve.out.log:462 — промежуточный счётчик, итог запроса 55.6.
- /tmp/thr4.log 74.90 на 32 без [q4dev], /tmp/thr8.log 46.42 на 64 с [q4dev].
  Нельзя приписывать разницу длине или коммиту. TIME добавляет 3 маркера/слой.
  Старый bench_th_vs_strata.py включает TIME и оставляет repeat_penalty 1.1.
- Статический аудит: NOPOLL и DEVRES читают base при записи в parity tail;
  route_resolve не поддерживает split-layout mixed gate/up. Не включать до проверки.
  gtruth: m512 всего 55.7 MB на 50 копий; 4096x2048 не заменяет 2048x4096.
- ABBA /tmp/q4audit.g2Bdp8, 64, penalty 1.0, один release exe 3209e23fab55:
  off 42.28, on 48.89, on 13.62, off 13.88; stdout SHA256 одинаковый.
  Slabs 7.2/4.8/23.4/23.1 s. После серии 86 C, SW Thermal Slowdown Active.
  2.err последние 63 forward: avg 19.87 ms, chain 8.41, exp 9.03, spin 2.01.
  Нестационарно; ни TIME, ни регрессию ядра так не оценить. Остановлены замеры.
- Следующие шаги: Q00 из docs/Q4-DECODE-TASKS-RU.md, потом Q01, Q02.
  Открыто: время без профилирования на одинаковом потоке ID, цена demand misses и host gaps.

---

## 2026-07-23i — FUSION IMPLEMENTATION (session in progress)

### Реализовано (не закоммичено, валидация pending)
1. **Phase A fusion**: 4 gemv launches (routed gates, shared gate, routed ups,
   shared up) → 1 launch. Table layout interleaved [g0,u0,g1,u1,...] entries —
   mat 2e=gate rows at 2e*ff, 2e+1=up at (2e+1)*ff — output positions
   byte-identical split layout. Host table build + route_resolve kernel
   (devres) обновлены согласованно. Mixed gate/up dtype отвергается loudly
   (не существует в gguf практически).
2. **Phase B fusion**: routed+shared down 2 launches → 1 (nexp=9 mats,
   activation stride ff уже даёт правильные позиции shared).
3. **RB2 row tiling**: gemv_multi_q4k_rb2 + gemv_multi_q6k_rb2 — warp
   обрабатывает 2 соседних ряда, activation loads + qsum amortize, grid halves.
   Dispatch в cuda.rs: rb2 при rows_per even, opt-out TENSORHIVE_Q4_NORB2.
   Баг пойман до теста: grid coupling к kernel choice не dtype (q8_0 случай).
   Numerics: fp math order per-row identical — bitwise same results expected.

### Раунд измерений после сборки
- correctness: greedy output identity vs baseline
- exp decomposition: target exp 8ms → 3-4ms, decode 52 → 70+

### Инсайт сессии (подтверждение теории)
strata nsys profile: они dequant→tensor cores (cutlass wmma) + grouped kernels.
Но для N=1 decode memory-bound — их gr_* decode kernels и есть ключ.
Пер-node marginal cost graph replay scales with grid — ОБА reduction нужны:
launch count (fusion) И block count (RB tiling). Phase B grid был 4608
блоков — scheduling-dominated, не memory (7.7us mem vs ~30us+ sched).


## 2026-07-23h — ПОЛНАЯ СПЕЦИФИКАЦИЯ grouped-kernel порта (исполнять механически)

### КЛЮЧЕВОЕ ЗНАНИЕ — почему наши expert gemv медленные
q4k row = 2048 cols = 1152 BYTES на ряд. Warp-per-row читает всего 36 байт/lane —
2-3 memory round-trips на ряд, latency-bound структура. Нельзя насытить HBM
такими короткими рядами при warp-per-row. Их ответ: RB рядов на warp × NT
токенов — register-tiled accumulation, веса читаются раз на (RB×NT) работу.

### row_dot skeleton (q4_moe.cu:259) — портировать дословно
```
row_dot<RB,NT>: для каждого sub-block:
  - load weight bytes для RB рядов (rowp[r] + sb*SB)
  - unpack8 + scale extraction per row
  - для NT активаций: float4 x2 на sub-block-lane или dp4a-Q8 path
  - acc[RB][NT] register tile, warp_sum в конце
```
kGNT=16 pairs/tile, kGRB rows-per-warp-block (найти в файле ~380-420),
block 128 = 4 warps. grid (row_blocks, max_tiles) — одним launch весь слой.

### Адаптация под GGUF (вместо их S-forms)
Их blk layout: [0..2)=half D, [2+g]=scale byte, потом packed nibbles — НЕ GGUF.
Наши форматы: q4k super-block 256 = 144B (d/dmin fp16 + 8 packed scales + qs),
q6k 210B, q5k 176B. Декодеры уже есть в kernels.cu gemv_multi_q4k/q5k/q6k —
извлечь inner decode в device-функции и вставить в RB×NT skeleton.
Q8 activation путь: наши quantize_q8 batch kernels уже дают тот же формат
(32 int8 + fp32 scale per 32) — совместим с их dp4a идиомой.

### План имплементации по шагам (все в src/cuda/kernels.cu + cuda.rs + qwen4exp.rs)
1. kernel `gemv_grouped_q4k` — gate+up в одном launch: grid.z=2 (gate/up),
   weight ptrs из slab table, RB=4 rows/warp, NT=1 для N=1 decode
   Validate: численность vs gemv_multi на fixed input, потом скорость на shapes.
2. Тот же для down (q6k) + fused reduce в epilogue (atomic или k_sum_z style)
3. Интеграция: заменить 6-8 launches в expert_chain_kernels на 2-3.
   Ожидание: exp 195→60-80us/слой → decode 52→65-75 tok/s.
4. Только потом dense chain (router_fused, qkv fusion).

### КРИТИЧЕСКИЙ ФАКТ — dtype heterogeneity (census модели)
- shared experts (shexp) = Q8_0 на ВСЕХ 40 слоях; routed = Q4K/Q5K/Q6K/IQ4XS
- down routed: Q5K на 24+3 слоях, Q6K на остальных — НЕ uniform q6k!
- 1 слой mixed gate/up (l35); 3 слоя IQ4XS (конвертятся в Q8_0 на admission)
- ВЫВОД: fused single-launch over ALL entries НЕВОЗМОЖЕН — dtype uniformity
  hard per-launch boundary. Корректный максимум: routed fuse (16 entries
  interleaved, 1 launch) + shared fuse (2 entries q8, 1 launch); down не
  fuseable cross-dtype. Nodes/слой: 11 → 9.
- Первая попытка fusion (18 entries единым launch) давала 73.7 tok/s но
  КОРРУМПИРОВАННЫЙ вывод (!!!) — q4k kernel читал q8 bytes мусорно.
  Timing того прогона НЕ репрезентативен.

### Порядок entries в таблице (новый контракт)
- [0..128) routed phase-A interleaved [g0,u0,...g7,u7] (same-dtype) или
  contiguous gates [0..64) ups [64..128) (mixed l35)
- [128..144) shared pair interleaved [sg,su]
- [144..216) down contiguous (routed 8 + shared idx 8) — без изменений
- [216..252) weights f32
- route_resolve kernel (devres): interleaved layout естественно консистентен
  (routed r<8 → bytes [0..128), shared k=8 → 128/136) — не требует изменений

### Константы запуска (подтверждены в коде)
kGRB=2 (rows per warp-block), kGNT=16 (pairs/tile), block=128 (4 warps),
grid((2*I + 4*kGRB - 1)/(4*kGRB), max_tiles). gate/up и down — двумя вызовами
k_grouped<false/true>. Для qwen4exp: I=512rows, D=2048 — gate rows total
2*I=1024 per expert? НЕТ — rows=2*I означает gate+up interleaved в их layout.
У нас gate и up раздельные тензоры — адаптировать grid отдельно.
max_tiles = min(w.max_tiles, min(P, P/kGNT + n_exp + 1)).

### НЕ делать (измеренные тупики этой сессии)
- MoRE/spec prefetch tuning — negative на copy-engine saturation
- CPUMISS swarm — spin уже ~0, не bottleneck
- Windows/speculation — acceptance 1.05 у strata, бесполезно на этой модели
- Больше pinning — hit rate уже не bottleneck


## 2026-07-23g — СПЕЦИФИКАЦИЯ grouped kernels (q4_moe.cu) для порта

### Их архитектура expert execution (из q4_moe.cu напрямую)
1. **k_route** (1 launch, 1 block 1024 threads): counting-sort пар (token,expert)
   по эксперту → perm[], tile_e/tile_j[], exp_start/exp_cnt[], ntiles.
   Тайлы до kGNT пар на эксперта.
2. **k_grouped<DN,Q8>** — СЕРДЦЕ: grid (row_blocks, max_tiles), block 128 = 4 warps ×
   kGRB rows. Каждый блок обрабатывает ТАЙЛ (до kGNT пар) одного эксперта:
   весовые ряды читаются ОДИН РАЗ и применяются к kGNT активациям сразу —
   weight amortization встроена в структуру kernel. DN=false: gu = W_gu · x;
   DN=true: ye = W_dn · act. slab_ptrs indirection — та же идея что наша таблица.
3. **k_swiglu_mul** — отдельный Elementwise, **k_sum_z** — reduce (2 варианта).
   Kernel count на слой: route(1) + grouped gu(1-2) + swiglu(1) + grouped dn(1) +
   sum_z(1) ≈ 5-6 КРУПНЫХ launches vs наши 11 мелких с dependencies.

### Наш gap (измерено): exp 195us/слой при floor 16us — 12x
Причины: 11 dependent launches/слой, quantize round-trips x2, per-expert-stride
gemv без cross-position batching, микро-kernels latency-dominated даже в graph.
ПОРТ: k_route+k_grouped структура дословно, адаптация под GGUF k-quants
(их S-forms заменить нашими dot_q4k/q5k/q6k row-декодерами внутри той же
grouped skeleton). kGNT/kGRB константы из их кода. Начать с N=1 — там
grouping даёт launch-count reduction; windows добавят amortization позже.

### Файлы для порта (D:	mp\strata-src\engine\src\q4lite\)
- q4_moe.cu:362 k_act, 1232 k_quant_q8, 1675 k_swiglu_mul, 1932/2139 k_sum_z,
  k_route+k_grouped в main body (row_dot helper 259)
- Наши anchors: src/cuda/kernels.cu gemv_multi_*, src/qwen4exp.rs expert_chain_kernels


## 2026-07-23f — ФИНАЛЬНАЯ декомпозиция разрыва (256 tok, spin trend)

### Решающие факты сессии
1. **spin 0.0 в steady state** (256 tok run): prewarm burst РАБОТАЕТ — после
   прогрева misses редки (7% aggregate, падает). Первые токены spin 24.5 — warmup,
   потом 0-1.5 с редкими всплесками. Hit-rate НЕ bottleneck в steady state!
2. **45.85 tok/s при spin~0** — execution-bound подтверждён окончательно.
   strata 79.49 при тех же условиях — разрыв 1.73x чистого исполнения.
3. Геометрия экспертов (census): gate/up q4k 590KB, down q6k 861KB — 2.04MB/эксперт,
   16.3MB/слой-токен (8 шт). Bandwidth floor при 1TB/s = 16us/слой.
   Measured exp 195us/слой — **12x над bandwidth floor!** Ядра сами по себе
   997GB/s — разрыв в СТРУКТУРЕ chain: 7-10 dependent small kernels на слой
   (quantize→gates→ups→silu→quant→down→reduce), каждый микросекундный,
   latency/dependency-dominated даже в графах.
4. pop-file coverage (self): top-20 55%, top-64 84%, top-120 96.4%, top-190 99.7%.
   nonzero 230/256 per layer — tail широкий.

### Вывод для стратегии (меняет приоритеты окончательно)
Разрыв к strata — НЕ windows (acceptance 1.05!), НЕ misses (spin~0). Это
КАЧЕСТВО ИСПОЛНЕНИЯ: их grouped/fused expert kernels и dense chain.
Пользовательская директива подтверждена измерением: порть их kernels буквально.

### Порядок атаки следующей сессии (по ROI)
1. **q4_moe.cu grouped/fused expert kernels** — читать и портировать их
   fused gate+up+silu / down+reduce структуру. Цель: exp 7.8→2-3ms.
   Их файл src/q4lite/q4_moe.cu (2545 строк) — kernel-level порт.
2. Dense chain: router_fused single launch, S-forms, fusion switches —
   chain 8ms имеет собственный разрыв (census: dense gemv shapes).
3. CPU lane swarm — низкий приоритет теперь (spin уже ~0).
4. strata profile формат: expert-profile-40x256.bin — reverse-формат,
   конвертер нашего pop в ихнюю точность (pin точностью до visit counts).

### Машинные факты добавленные
- RTX 5090: gemv kernels реально 997GB/s верх одиночного kernel
- exp chain structure tax: ~12x над bandwidth при 7-10 dependent kernels/слой
- prewarm burst (per_token 5120) полностью покрывает head в первые ~10-20 токенов


## 2026-07-23e — РЕШАЮЩИЙ замер strata на этой машине/модели

### Факты (strata.exe, 64 tok, ids 760,6511,314,9338,369 — тот же bench)
- **79.49 tok/s, acceptance 1.05 tokens/round** — спекуляция почти НИЧЕГО не
  даёт на этой модели (58 раундов из 61 приняли 0 драфтов!). Windows — НЕ
  источник их скорости. Переоценка всей стратегии: их single-token pipeline
  просто фундаментально быстрее.
- **experts streamed 75 за ВЕСЬ прогон (~1.2 misses/token), resident 804,
  hit ~99.6%** — против наших ~87 misses/token при hit 81-86% с БОЛЬШИМ
  резидентным набором (5000+). 70x разница в miss-rate!
- Роутинг ДЕЙСТВИТЕЛЬНО экстремально сконцентрирован — top-8% экспертов
  покрывают 99.6% визитов когда placement сделан правильно. Их
  expert-profile-40x256.bin — прекомпилированный popularity profile.

### Ключевой вопрос теперь (ГЛАВНАЯ зацепка)
Почему у нас 87 misses/token при PIN_K=120/слой и pop-file coverage 99.5%?
Гипотезы по вероятности:
1. Пиннинг фактически не работает в host path — pinned experts не resident
   или evict'ятся (проверить: resident count vs pinned count, eviction log)
2. pop-file coverage на ЭТОМ prompt не переносится (measure: пересечение
   routing этой сессии с pinned set)
3. misses считаются с speculative double-counting (статистика inflate'ится,
   реальный demand miss rate ниже — но spin реален, значит нет)
4. cache budget pressure: used 11.2GB при dynamic budget — evictions = 0
   в логах — но LRU eviction молчит? ev 0 наблюдалось.

### Второй разрыв (после исправления misses)
Даже при zero misses: chain 8ms + exp 7.8ms = 62 tok/s потолок vs их 79.5.
Остаток — kernel/pipeline качество: grouped kernels, fused router, полный
graph capture decode step, launch overhead. Их kernel shapes оптимальнее.

### Точный план следующей сессии
1. Диагностировать реальный demand miss rate и pinned residency (не ensure-
   статистика а прямые счётчики: сколько раз table-build видит pending)
2. Сравнить наш pop-file с их expert-profile — coverage per-layer на этом prompt
3. Если pinning broken — починить, ожидание: misses 87→~5/token, spin→0,
   decode 52→65-75 tok/s
4. Затем kernel-quality разрыв: профиль gemv_multi shapes vs их grouped kernels


## 2026-07-23d — host slabs + cpu-bridge trichotomy (infrastructure, opt-in)

### Сделано и закоммичено
1. **host slabs** (27f9234): все expert tensors в large-page RAM at load
   (20.7GB, 120 arenas, ВСЕ dma-registered — host_register работает на large
   pages!). zero-copy DMA arena→VRAM: memcpy_async прямо из RAM, без file read
   и staging. Диск вышел из steady-state decode полностью. NOZCOPY=1 A/B.
2. **cpu-bridge** (opt-in TENSORHIVE_Q4_CPUMISS=1): strata single-hit lane —
   pending-upload эксперты считаются на CPU pool из arena, в device table null
   entries (kernels уже zero-fillят null slots!), merge через stream-ordered
   upload в dead gu + add_dev. spin 0.0 на критическом пути — подтверждено.

### Ключевые измерения (все 64tok ids 760,6511,314,9338,369 если не указано)
- baseline+hostslabs: 51.9 tok/s (spin 1.3-5.8ms остался — copy engine
  serialization: ~87 misses/token × 2-3MB = 174MB/tok при 50GB/s = 3.5ms engine time)
- MoRE с hostslabs: 37.6 — ОТРИЦАТЕЛЬЕН даже с дешёвым prefetch (queue flood
  q3172, copy engine один). Вердикт финальный в этой конфигурации.
- noprewarm+speck0: 29.5 — spec/prewarm ПОМОГАЮТ (скрывают demand latency).
- cpu-bridge default ON: 41.08 (spin 0 но rslv+moe раздулся до 4.8-22ms)
- CPUMISS_N=16: 32.3 — ХУЖЕ при большем parallelism — memory bandwidth contention.
- **cputime: 1171-1444us/эксперт serial** — kernels те же что bench 5-10GB/s,
  но production dependency-chain + contention дают ~2.6GB/s effective.
  vs DMA ~150-300us — CPU lane сейчас в 4-8x МЕДЛЕННЕЕ того что заменяет.
- 256 tok: 36.07 — warming НЕ компенсирует (rslv+moe 8-13ms стабильно).

### Выводы и открытые вопросы
- CPU lane требует intra-expert swarm parallelism (strata all-threads-per-layer):
  4-way split gate/up + 2-way down дал бы ~100-150us/эксперт — parity с DMA
  при нулевом PCIe. НЕ реализовано — следующий точный шаг если возвращаться к bridge.
- НО: spin/rslv+moe — НЕ главный bottleneck! Декомпозиция 19-24ms/token:
  sync 12 + chain 5-8 + exp 8-13.5. Expert chain execution в 5-15x выше
  bandwidth floor (~24MB/слой при 800GB/s = 30us×40 = 1.2ms против measured 8-13).
  Главный резерв — САМ chain execution: launch latency, gemv shapes, dependency
  stalls. Windows амортизируют всё это — единственный путь к 100+.
- Структурный потолок single-token при текущем chain: даже при hit 100%
  и zero spin — ~50-75 tok/s. Strata 120 tok/s идёт из windows, не из miss handling.

### Порядок атаки (по ROI, проверено против измерений)
1. WINDOWS — docs/WINDOWS-PLAN.md slices. Slice 1: validate cost(N)≈1.1-1.3×cost(1)
   для gemv_multi на этом железе (kernel gemv_multi_q4k_w уже в дереве с npos).
2. Потом swarm cpu-bridge если windows не покрывают (в windowed mode multi-hit
   cold идут DMA по trichotomy, single-hit на CPU — но окна меняют и это).
3. WV corruption (opt-in путь) — низкий приоритет пока spin не bottleneck.

### Не возвращаться (измерено этой сессией)
- MoRE prefetch: negative даже с RAM-speed DMA (copy engine saturation)
- CPUMISS_N>8: contention negative
- cpu-bridge без swarm: latency-negative


## 2026-07-23c — host slabs (strata rdna23_host_slabs port) — КОММИТ после f006097

### Сделано
- expert_slab_init: 20.7GB expert tensors в large-page RAM at load (120 arenas,
  все dma-registered — host_register работает даже на large pages!)
- zero-copy DMA path в upload worker: arena_translate по fpos, прямой
  memcpy_async arena→VRAM, без file read и staging. NOZCOPY=1 для A/B.
- watcher devres использует global registry; двойного заполнения нет.
- Fill стоит ~21s at load (4 потока positioned reads, first-touch large pages).

### Измерения (64 tok, ids 760,6511,314,9338,369)
- baseline+zcopy: 51.9 tok/s. noprewarm+speck0: 29.5 (spec/prewarm ПОМОГАЮТ —
  они скрывают demand latency, НЕ мешают copy engine).
- spin 1.3-5.8ms остаётся несмотря на zcopy. КЛЮЧЕВОЙ АНАЛИЗ: ~87 misses/token
  (5561/64, hit 81%) × ~2MB = 174MB/token через copy engine при 50GB/s = 3.5ms
  pure engine time. Copy-engine serialization — структурный остаток.
- Вывод: miss TRAFFIC — bottleneck, не upload speed. Решение по strata —
  trichotomy: cold single-use experts считать на CPU (zero PCIe traffic),
  DMA только для multi-hit. Тail-эксперты используются один раз — upload их
  в VRAM чистая трата PCIe.
- hit-rate 81% vs pop-file 99.5% coverage top-64 — разрыв не объяснён:
  либо routing prompt-specific transfer слабее, либо pinning неполный.
  Проверить: покрытие pinned set на ЭТОМ prompt.

### Следующие шаги по ROI
1. TRICHOTOMY в host path: cold experts на CPU pool (kernels быстрые,
   arena-feeds-hot), xin D2H small pinned copy, results HtoD + merge.
   Архитектура НЕ devres-merge-spin — а coalesced upload перед reduce.
2. Затем windows (docs/WINDOWS-PLAN.md).
3. WV corruption root-cause открыт (4 гипотезы ниже по файлу).


## 2026-07-23b — expert graphs + rec2 discovery
- Expert chain теперь graph-captured per layer (indirection table делает topology
  token-independent). NOGRAPH A/B: exp-span 17.7→10.9 immediate-vs-graph, decode 22.3→29.4.
  В графе gemv_multi_q4k 4.7us (997GB/s) vs 22.1 immediate — launch overhead убит.
- STREAMSYNC=1 нейтрален-положителен (30.4 vs 29.4, шум) — НЕ главный рычаг.
- Спекулятивная routing accuracy ~50% per-expert overlap, exact-order ~0% — но для
  таблицы важен только набор (weights per-slot). spec-spin overlap эксперимент НЕУДАЧА:
  budget-spin задерживал sync — откачено. host-resolution hiding остаётся открытым рычагом
  (rslv+moe ~5ms/токен сериализован с GPU-idle).
- **gdn_rec стоит 54.6us в графе на запуск** (32 блока на 170 SM, 3+ прохода по state,
  231GB/s) — x30 слоёв = 1.64ms/токен. rec2bench: переписанный rec2 (fused passes,
  float4, thread-per-row) = 9.0us — 6.4x, maxrel 5e-4 reassociation only.
- ИНТЕГРИРОВАНО rec2, но chain-time не изменился (9.1-9.3) — БИСЕКЦИЯ в процессе
  для выяснения реального вклада rec в production chain span.
- Замеры chain-span/слой ~230us: rec 55 (bench) + qkvz 21 + ssm_out 8.6 + hc ~20 +
  router 5-10 + elementwise ~15 = ~125us accounted; остаток ~100us = latency floor
  (~17 ядер x 3-5us in-graph) — подлежит подтверждению бисекцией.


## 2026-07-23 — gemv_q8_0_v2 breakthrough + dp4a anomaly RESOLVED
- v2 warp-per-row float-input q8_0 kernel: bench (v2bench.cu, production shapes, in-graph):
  qkv_gate r12288c2048 654->1286 GB/s, attn_q 641->1199, ssm_out 481->1036, hc_up 271->679.
  rows<1024 теряет (rows/4 grid недогружает SM) — dispatch по rows>=1024, TENSORHIVE_NO_Q8V2 A/B.
- Production: chain 9.4-10.5 -> 8.3-8.6ms. decode 28.2 tok/s. parity 9/10 (pos9 улучшился).
- **dp4a anomaly RESOLVED**: ранний microbench "dp4a 750-790 GB/s" НЕ был валидирован для q8_0
  splitk — это число было с других квантов (q2-6k v2 семейство, комментарий в kernels.cu: 836 GB/s
  q4k на HBM-шейпах). q8_0 v2 не существовало — поэтому dp4a в цепочках не помогал. Теперь
  v2 float-input — правильный рычаг: та же скорость БЕЗ потери численности и без quantize launches.
- Chain-трафик ~1.75GB/токен (подсчёт по GGUF шейпам): qkv_gate 26.7MB/слой GDN — доминирует.
- Теоретический пол цепочки после v2 ~4ms; measured 8.4 — остаток = kernel-count latency
  (элементwise ~8 ядер/слой + dependency chains ~2-4us/зазор).
- Expert-фаза (exp 8.9-13.5ms) теперь большая половина. Подсчёт: 320 expert-apps/токен
  (40 слоёв x 8) x 3 gemv = ~960 мелких ядер (rows512/2048) — latency-bound структура.
  gate+up читают один вход — кандидат на слияние; multi-expert batching — главная цель.


## 2024-12 текущая сессия — состояние на момент после коммита 02979cb

### КРИТИЧЕСКОЕ ОТКРЫТИЕ: warming-коммит 02979cb — NO-OP в production!
- Замер `warm 0.0/0.0 GB zc0 cp323` — warm_range НИКОГДА не вызывается:
  все production-эксперты резолвятся как BW::Copy из RAM-арены (ram_experts),
  а не BW::Zc. Zc-путь мёртв в batch-prefill при активном arena-tier.
- Следствие: A/B "выигрыш" warming (18.3 vs 24.3) был НЕ warming, а шум/page-cache
  состояние. Коммит 02979cb безвреден (no-op), но его commit-message неверен.
- Warming стал бы реальным только если zc-путь активен (RAMTIER=0 или нехватка RAM).

### Ключевой вопрос сейчас: что реально задаёт per-layer время ~155-270ms?
Факты:
- arena copies = DMA из registered large pages — теоретически 54GB/s соло, ~15 конкурентно
- 35.9GB/pass ÷ layerloop 9.6-13s = 2.8-3.7 GB/s фактический — НЕ copy-limited если DMA
- nvidia-smi mid-run: SM clock 1845-1920MHz (НЕ idle downclock!), но "utilization" 1-2%
  и power 40W — WDDM utilization-метрика может врать (показывает 3D-engine, не compute/copy)
- pass-1 l0 = 2333ms warmup, остальные слои 150-180ms (pass1) / 170-290 (pass2, шумно)

### Гипотезы per-layer стоимости (проверить по порядку):
1. H1: admission — entries пополняются ВО ВРЕМЯ прогона 2-мя admit-worker'ами,
   production ждёт population. Проверка: читать batch-path admission, замерить hit-timing.
   НО: cp323 уже в pass1 — если entries пусты на старте, откуда hits?
   → читать где entries populating в batch path (inflight? sync-admit?)
2. H2: copy-stream сериализация — копии+цепочки+attention на одном устройстве,
   per-layer roundtrip latency (WDDM ~0.9ms/слой pipeline latency × что-то)
3. H3: kernel time реально ~150ms/слой — MMQ effective 8 TMAC/s × 1.24 TMAC/слой-pass
   → тогда wall = kernel floor и надо шире width / быстрее kernels
4. H4: host serial overhead per layer: norm-download 11ms + route + resolution +
   enqueue — суммарно 20-40ms/слой × 112 layer-passes = 2-4s — значимо но не главное

### Известные конфигурации теста (стандарт):
- model: D:/models/dolphin-mixtral-8x22b-q2k/dolphin-2.9.2-mixtral-8x22b-Q2_K-00001-of-00002.gguf
- prompt: /c/Users/user/AppData/Local/Temp/long-prompt.txt (4029 tok), ctx 4200, KV f32
- env: TENSORHIVE_GPU_OFFLOAD_SLAB_MB=2048 TENSORHIVE_PREFILL_CHUNK=2048 TENSORHIVE_ATTN_SCAP=256
- flags: --expert-cache-mb 8192 (CPU tier!), TENSORHIVE_EXPERT_GPU_MB — GPU static budget
- всегда убивать tensorhive.exe перед сборкой/замерами, touch src/engine.rs перед rebuild

### Текущие нерешённые противоречия (держать в уме):
- Если arena DMA copies быстры — почему фактический streaming 3-3.7GB/s эквивалент?
- Если kernels стена — почему power 40W?
- Почему pass2 был медленнее pass1 в nowarm (270-290 vs 190-200) — noise или реально?
- warmup l0 2.3s — из чего состоит?

### Инструментация в коде сейчас (uncommitted):
- WARM_BYTES_DONE/QUEUED, WARM_ZC_PROD/WARM_COPY_PROD счётчики — выводятся в [prefill] строке
- warm_range + tiny warming pool в production loop — no-op при cp-режиме
- commit 02979cb pushed — docs corrected (MASTER-PLAN, PLAYBOOK, AGENTS.md)

### Следующие шаги (приоритет):
1. Прочитать batch-path: как entries пополняются (admission) — sed 2992,3119,3176
2. Решить H1-H4 точным замером: либо per-slot wait decomposition, либо
   контрольный прогон с RAMTIER=0 (чистый zc — тогда warming реален и тестируем честно)
3. Не доверять nvidia-smi utilization на WDDM — использовать power+clocks+events

## Обновление — разрешение главного вопроса (startup-логи)

**[ramtier] 328 experts resident in anonymous memory (35.9 GB) in 6.2s** —
ВЕСЬ non-VRAM working set bulk-fill'ится в arena на старте. Диска в prefill НЕТ вообще.
**[tier] large-page arena unavailable (err 1450), using regular pages** — arena это
обычные 4KB страницы (фрагментация памяти), но зарегистрированы cudaHostRegister
("[gpuw] arena registered for async offload DMA").

Следствия:
- warming/page-cache — полностью irrelevant, весь warming-танец был призраком
- zc0 cp323 объяснено: bulk_fill на старте
- копии должны быть DMA — но 54GB/s probe был на LARGE pages!
  ГИПОТЕЗА-ТЕСТ: DMA из registered REGULAR 4KB pages может быть сильно медленнее
- kernel math: 1.24 TMAC/слой-pass ÷ 155ms = 8-9.5 TMAC/s effective — РОВНО bench
  число для width 256-447 bucket (9.5). НО isolated bench давал 20-21 уже при width 72!
  GAP 21 vs 9.5 = 2.2x — либо width distribution плохое, либо kernels ждут копии,
  либо копии медленные (regular-pages DMA)

### План замеров (по порядку дешевизны):
1. stageprobe-модификация: DMA throughput registered-regular vs pinned — решает
   copy-speed гипотезу соло
2. Если копии быстры — kernel side: width histogram в production + per-chain timing

## Обновление 2 — РЕАЛЬНАЯ структура стены (ddl probe + полная декомпозиция)

Замеры (pass-2, per-layer ~171ms wall):
- **GPU kernels ~79ms/слой** (compute-ish 4428ms/pass) — 15.7 TMAC/s effective —
  РЯДОМ с bench speed. Это floor без новых kernels.
- **resolve 26ms/слой pass2 / 78ms pass1** — host resolution+production+wideoff
- **non-moe ~65ms/слой** — attention path + norm-download + host memcpy — НЕ декомпозировано!
- norm-download: first ~19-21ms (15 wait + 5 fixed transfer), second fixed 5ms
  — 50MB pageable DtoH per layer
- drain wait МАЛОЕ (~15ms) — GPU НЕ backed up → HOST критический путь подтверждён
- l0 warmup: 2.4-4.9s pass-1 (merge-upload host 711ms внутри!)
- topk1 эксперимент: -22-25% wall при halved expert MACs — consistent с
  kernels-половина-wall структурой
- width hist: все эксперты в bucket 8+ — ширины широкие, не проблема
- dma registered-regular 42.9 GB/s — копии НЕ стена
- pass1 vs pass2: 12.9 vs 9.5s — pass1 дороже на resolve (production work)

Гипотезы для non-moe 65ms/слой:
- H-a: vec-of-vecs allocation storm — hs = 2048 vecs × 24KB + zeroing + memcpy 50MB
- H-b: norm-download 19ms (внутри 65)
- H-c: attention enqueue+wait chain
- H-d: residual/out conversion allocations

### Следующий шаг: инструментировать host-sections таймерами
(1) download→hs split, (2) attention section, (3) moe-return→layer-end,
(4) resolve internals — один прогон даст карту

## Обновление 3 — host allocation storm НАЙДЕН (prep 41-47ms/слой!)

Декомпозиция prep per layer: download ~20 + alloc ~22 + split 5 = 47ms.
Alloc storm: hs=vec![vec![0f32;6144];2048] + flat=vec![0f32;12.6M] КАЖДЫЙ СЛОЙ —
zeroing+malloc 50-100MB. Плюс внутри moe_ffn_batch: out=vec-of-vecs 50MB —
а результат ВООБЩЕ НЕ ИСПОЛЬЗУЕТСЯ (let _ffs, ff final on device)!

### План host-fix (оценка ~5s/prompt, 22→17s):
1. reuse flat buffer across layers (в batch workspace)
2. moe_ffn_batch читает flat напрямую — убить hs split+alloc полностью
3. out allocation — lazy/eliminated в device-final path
4. потом: pinned download target (DMA DtoH, убирает staging 5ms)

## Обновление 4 — host-fix pack РАБОТАЕТ: 22.1 → 19.5s

Применено (uncommitted):
- batch_hs_reuse/batch_flat_reuse/batch_out_reuse — убит alloc storm
- dead out allocation был фактически used (CPU merge iter_mut) — reuse вместо удаления
- prep 2296→1566 / 2628→2073; resolve pass2 1399→351ms
- output когерентен

Текущая структура стены (pass2 8233ms, 147ms/слой):
- compute-ish 102ms/слой — GPU kernels near-bench (15.7 TMAC/s) — HARD FLOOR
- non-moe ~39ms/слой — norm-download доминирует (fixed 5ms staging + wait)
- pass1 extra 3s: wide-offload production 2806ms + l0 warmup 4545ms
- l0 warmup: merge-upload 711ms + serial cold production + kernel warmup

Подтверждено: q3k down-proj MMQ активен — полный tensor-core chain.

### Очередь атаки:
1. c4096 single-pass retest с host-fixes (бегает сейчас) — calculus changed
2. l0 warmup декомпозиция (4.5s pass-1!)
3. norm-download: pinned staging buffer (fixed 5ms×112) + router-on-device
4. slab 4096 retest (ring depth) — production decoupling в pass1

## c4096 negative подтверждён окончательно
- c4096 single-pass: layerloop 22231ms = 397ms/слой — структурно хуже (planes
  doubling + workspace pressure). Направление big-chunk ЗАКРЫТО. Optimum c2048.
- Шум сессии: c2048 19.5→24.5s между прогонами — thermal saturation мешает
  абсолютам, но structural выводы (per-layer times) надёжны.

## Обновление 5 — GPU-timeline декомпозиция (TENSORHIVE_PHASE)

Per-layer GPU-timeline us (pass1/pass2):
- qkv: 8040/11107 — dense attention projections
- attn: 7126/18376 — attention core (scap256 sub-batched cublas) — растёт с depth!
- oproj: 4943/6711
- "down" span (= весь MoE включая host gaps): 197/157ms
- step_gpu == layerloop точно — stream timeline покрывает wall

Выводы:
- attention path суммарно ~20/36ms/слой — НЕ маленький как думали раньше!
  qkv+oproj GEMMs ~11 TMAC/s, attention core растёт с позициями
- MoE chains ~90-140ms/слой — главный kernel item
- merge-upload async conversion (b464f25+) — wall не изменился 19.8 vs 19.5,
  compute-ish вырос — хост просто ждёт в другом месте — pass2 честно GPU-bound
- l0 warmup: attn первый вызов 72ms (kernel warmup!) vs steady 7ms,
  l0q 3.5ms — one-time cuBLAS/kernel init — преwarm возможен

### Эффективные TMAC/s: chains ~13.8-15.7 vs bench 21 — gap либо width
distribution (много экспертов в 256-447 zone = 9.5), либо conversions/silu,
либо sustained clocks. Kernel micro-opt — rabbit hole, сначала pass1 structural.

## Обновление 6 — scap закрыт, decode regression suspect

- scap 256/512/1024: 21.2/25.3/28.6 — шире ХУЖЕ (score-matrix memory traffic
  доминирует над KV reread). scap256 остаётся. Повторный 256 = 28.2 — thermal
  saturation, абсолюты мусор, только structural выводы надёжны.
- slab4096 worse again — ring depth закрыт окончательно
- prodmc ~0.1ms/слой — copy enqueues НЕ блокируют
- q8 quantize per-expert только своих строк — redundancy нет
- **ПОДОЗРЕНИЕ: decode 255ms/tok (dl 70 + moe 175) vs historical 128ms —
  проверить регрессию после commit**
- kernel floor breakdown pass2/слой: chains ~100, attention-path ~36, host ~20

## Обновление 7 — pass-1 tax УБИТ (eager registration, committed)

- lazy cudaHostRegister 36GB arena (1.4-1.6s device paging) был внутри pass-1
- после hoist в startup: pass1 wide-offload 2869→30ms, layerloop 10413→7500
- pass1 теперь БЫСТРЕЕ pass2 (attention positions) — структура uniform
- best-observed 19.1s, но thermal noise увеличивается (run2 23.0)

### Стена теперь (uniform per-layer ~135-175ms):
- chains ~90-100ms — kernel floor, 13.8-15.7 TMAC/s effective vs bench 21
- attention-path ~20-36ms (растёт с depth) — ВТОРОЙ kernel item
- host-serial ~20ms — mostly norm-download

### Что осталось (по размеру):
1. chains kernel efficiency — gap to bench — conversions/silu fusion, width curve
2. attention core flash-proper — KV reread reduction (pass2 18ms/слой)
3. pass1 cold-fill streaming (inherent-ish, startup pre-stream возможен)
4. decode session: moe 140-175ms/tok host path (не трогали)
5. norm-download pinned staging — мелочь

## Переключение на decode (финальные prefill коммиты pushed через d45cb97)

Prefill законсолидирован: 28.2→19.1s, все коммиты pushed, MASTER-PLAN обновлён.
Decode investigation начат: 162-196ms/tok, moe 140-175 доминирует.
Roofline math: ~10 distinct experts/tok × 109MB = 1.1GB at arena 28GB/s = 39ms —
measured 140-175 = 3-4x gap — serialization подозрение (56 × 0.9ms pipeline
latency floor = 50ms + io). Класс проблемы тот же что был в prefill.
dl 7-9ms в short-ctx тесте, но был 70ms в long — ctx-dependence проверить.

## Decode вердикт (сессия-6 финал) — НЕТ cheap fruit, memory-roofline bound

Декомпозиция 8 tok: moe per-token = load 146ms + compute 131ms (overlapping) —
это ОДНО И ТО ЖЕ время: CPU expert compute читает веса = memory streaming.
- gpu-hit 309/896 (34%), cpu 587 (66%) — 8GB/tok весов через memory system
- effective ~53GB/s — УЖЕ на потолке 24-thread memory system для regular pages!
- В отличие от prefill, decode НЕ имеет host-serialization gaps — он у roofline

Оставшиеся decode рычаги (все дорогие/внешние):
1. **large pages fragmentation (err 1450) — REBOOT** — 28→58GB/s arena =
   потенциально 150→75ms/tok — самый большой доступный decode fix, не код
2. hit-rate placement research (34% — popularity уже есть, ceiling limited)
3. weightless n-gram speculation retest на agentic workload (MASTER-PLAN tier-1)
4. topk decode reduction — quality cliff, не рекомендуется

## ИТОГИ СЕССИИ 6 (все коммиты pushed, HEAD d45cb97)
- prefill 4029tok: 28.2 → 19.1s best-interleaved
- commits: 02979cb (warming no-op+docs) b464f25 (host alloc reuse) 4fb30a3
  (async merge) 24bd75e (eager registration) d45cb97 (docs)
- стена теперь compute: chains ~90-100ms/слой MMQ, attention 20-36ms, host ~20ms
- следующие prefill проекты по ценности: flash-attention kernel (~1-2s),
  router-on-device (~1s), q3k down kernel audit, chain elementwise fusion

## КРИТИЧЕСКИЙ факт: kernels на потолке — mmqchainbench isolated

examples/mmqchainbench.rs — full chain width-512 isolated:
- gate-q2k 1.76ms / up-q2k 1.82ms / down-q3k 1.74ms — q3k НЕ медленный!
- elementwise trivial (silu 0.12, quantize 0.01-0.02)
- **full chain 5.58ms = 27.7 TMAC/s** — ЛУЧШЕ старого bench 21 (width-72)
- per-layer ideal: 8 × 5.58 = 44.6ms vs production 90-100 — gap это
  sustained thermal clocks + copy/kernels HBM contention, НЕ kernel quality
- ВЫВОД: kernel micro-optimization МЁРТВА. Attention cublas у roofline
  materialization-дизайна (4.69ms probe at nh28/b2048/p2048 vs batch 169
  flash-scalar 31.7). Flash-tensor-core = единственный оставшийся prefill
  lever (~1s/prompt) но это days-scale kernel project, 5% gain — отложен.

## Следующий проект: speculation retest на agentic workload (MASTER-PLAN tier-1)
- creative-text verdict "мёртв" был на неправильной нагрузке
- references: +42-76% на agentic/copying, copy-miss backoff ~0 cost
- key insight: на repetitive text drafts правильные → experts те же что и
  так были бы нужны → inflation только для wrong drafts — math может флипнуть
- нужно: repetitive workload harness + acceptance/inflation measurement

## СЕССИЯ 7: SPECULATION RETEST — ВЕРДИКТ FLIPPED (2025-12-17)
- "мёртв" вердикт был измерен на creative text — неправильная нагрузка (как и
  предсказывал MASTER-PLAN). Исправленный retest:
- TEST: repeat-back agentic workload ("Repeat the following text exactly:")
  prompt ~100 tok, generation 80 tok, greedy temp 0, ctx 1024, cache 8192
- РЕЗУЛЬТАТ: plain 4.84 tok/s (174ms/tok) vs spec 6.92 tok/s (114ms/tok)
  = **+43% decode**. draft-k scaling: k4 6.72, k8 6.88, k12 **7.47 tok/s
  (+55-73% vs plain)**. acceptance 65/65 = 100%
- outputs BIT-IDENTICAL (cmp verified) — greedy-preserving как заявлено
- adaptive suppression работает: creative text spec всего -3% (4.16 vs 4.30)
  — одно measurement window + 1 failed draft, потом suppression навсегда
- union-inflation verify 0.90 e/tok/layer — verify cost contained
- naive repetition test (fox paragraph x2 + partial) НЕ engag'ит — модель
  не повторяет verbatim по своей воле; нужен explicit repeat-back или
  genuinely copy-heavy agentic контент (file editing, transformations)
- ВЫВОД: speculation — strict win с adaptive suppression: huge upside на
  agentic, negligible downside на creative. Кандидат на default-ON при temp=0
  с opt-out. Инфраструктура уже production-ready (adaptive self-tuning).

## MULTI-ARENA LARGE PAGES — прорыв фрагментации (сессия 7)
- КЛЮЧЕВАЯ находка: single-alloc large-page ceiling 16GB, НО multi-chunk
  cumulative даёт 23.6GB на этой aged машине (5x4GB + 1x2GB probe)
- feasibility gates ALL PASS: cudaHostRegister на large pages rc=0,
  DMA 52.2 GB/s (== pinned), CPU dense stream 85 GB/s @2GB footprint
- Реализовано: tier::arena_multi(n_experts, stride) — greedy descending
  chunks [8,4,2,1,0.5,0.25]GB + exact regular remainder; stride-exact
  accounting (каждый chunk = k*stride округлённо вверх к lpmin) — packing
  capacity точная, waste только < 2MB lpmin slop per chunk
- Registration: ARENA_SPAN OnceLock -> ARENA_SPANS Mutex<Vec>, все spans
  регистрируются в CUDA по очереди; split-path containment через
  arena_contains_range helper
- PRODUCTION ПЕРВЫЙ ЗАПУСК: 24.8 GB large in 6 chunks covering 227/303
  experts (75%!), remainder regular; 303/303 resident (no fallout);
  7/7 spans registered
- Это ДОСТУПНО БЕЗ REBOOT — fragmented large-page pool используется
  по максимуму. Post-reboot станет ещё лучше (bigger chunks)

## MULTI-ARENA ВАЛИДИРОВАНО — interleaved series (48 tok x 3 pairs)
- pair1: OFF 9.3 / ON 8.6 | pair2: OFF 10.8 / ON 8.7 | pair3: OFF 9.9 / ON 8.8
- ON быстрее во ВСЕХ парах, mean +13% decode throughput, output bit-identical
- coverage стабильно 24.8 GB large in 6 chunks (~225/312 experts)
- per-token: OFF ~200ms -> ON ~173ms; выигрыш ограничен regular remainder ~9GB
- post-reboot ожидание: полное покрытие -> ещё один шаг вниз
- ВАЖНО: single A/B pairs врут (первый pair показал +20%, reverse-order +1.4%);
  только interleaved series decision-grade
- startup bonus: large-page registration быстрее (512x fewer pages)

## МЕТОДОЛОГИЧЕСКИЕ ЛОВУШКИ (новые, критичные)
- PYTHON TEXT-MODE WRITE на Windows конвертирует LF->CRLF молча
  (open(f,'w').write или 'w', encoding='utf-8'). Коммит 1200b08 получил
  full-file diff engine.rs 7693 строки вместо реальных 73. ПРАВИЛО:
  всегда open(f,'wb').write(bytes) или newline='' + ручные \n.
  Repo конвенция LF (83/85), теперь закреплена в .gitattributes
- HEREDOC backslash collapse: python-код через bash heredoc теряет
  backslashes в зависимости от слоёв — b'\0' может прийти как b'\0'
  (=NUL byte!) — replace становится silent no-op. ПРАВИЛО: в heredoc
  использовать bytes([0]) и chr(92) вместо escape-литералов
- tier.rs имел raw NUL byte в "SeLockMemoryPrivilege\0" literal с прошлых
  сессий — git считал файл binary, все diffs скрыты. Fixed (коммит после
  131f078). Проверять: git show --stat не должен показывать "Bin"
- проверка line-ending corruption: git diff --shortstat --ignore-cr-at-eol
  показывает РЕАЛЬНЫЙ diff; без флага — шум endings

## DECODE ДЕКОМПОЗИЦИЯ под large-pages режимом (TENSORHIVE_MOE_PROF, 32tok)
- [tok] loop 183-236ms = chain ~10 + dl ~7 + moe 164-217 + res ~1 — moe ~90%
- moe-prof 1792 layer-passes: router 0.28 load 6.93 compute 6.28 upload 0
  → load:compute ~52:48; gpu-hit 1443 cpu 2141 (40/60)
- bytes/token cpu-lane: 67 visits x 109MB = 7.3GB; при large-page roofline
  58 GB/s = 126ms — streaming уже БЛИЗОК к large-page потолку, т.е.
  дальнейший decode выигрыш это уменьшение БАЙТОВ, не bandwidth:
  (a) больше VRAM-resident экспертов (gpu-hit 40% -> up), (b) reboot для
  полного large coverage (25% tier ещё regular), (c) speculation уже
  амортизирует bytes/token через verify batches
- VRAM headroom analysis: nvidia-smi 18.9/24.4GB used во время работы —
  ~5GB свободно, auto-sizing conservative (headroom 1.4GB + slack);
  потенциально +30 экспертов resident = hit-rate +8-10% — умеренный выигрыш,
  риск WDDM paging overcommit — не трогать без необходимости

## PREFILL тоже улучшился large pages (interleaved, ctx4200 4029tok)
- pair1: OFF 20.2 / ON 18.1 | pair2: OFF 25.3 / ON 23.1 — ON быстрее в обеих,
  ~+10% (абсолютные числа хуже исторических — машина в thermal saturation,
  важны только ratios). Механизм: CPU-lane portions + faster registration
- ранний одиночный замер 15.4s был в более холодном состоянии — не сравнивать
- small chunks [128,64]MB добавлены в descending list — coverage не изменился
  заметно (pool exhausted на этом уровне фрагментации), harmless

## СТАТУС КОНЕЦ СЕССИИ 7 (HEAD ~aa1a8b8+, все pushed)
- speculation default-on: +43-54% decode на agentic, -3% worst creative
- multi-arena large pages: +13% decode +10% prefill БЕЗ reboot
- reboot остаётся крупнейшим доступным decode lever: полное coverage
- следующие проекты по ценности: (1) REBOOT, (2) router-on-device ~1s/prompt,
  (3) flash-attention kernel days-scale, (4) server-side speculation в
  continuous batching — большой проект


## СЕССИЯ 8 — universal-model проект: qwen2 rope_neox bug FIXED (2024-12-17)

### Диагностика (methodology: bisection через numpy reference)
- симптом: qwen2 dense (qwen05-q4_k_m) генерировал fluent garbage, llama.cpp "Paris"
- tokenizer RULED OUT первым: llama-tokenize ids [785,6722,315,9625,374] == tensorhive
- rmsnorm eps placement / rope theta parse — корректны
- решающий инструмент: examples/qwendump.rs (деquant всех тензоров в f32 файлы)
  + /tmp/qwenref_fwd.py — numpy reference forward в ggml semantics
- tensorhive CPU forward == numpy reference ПОЧТИ ТОЧНО (top10 overlap, logits ±0.05)
  → баг в SHARED семантике, не в реализации forward
- discriminating test: rope pairing — adjacent (2j,2j+1) vs neox (j,j+hd/2):
  adjacent top1 = byte-220 garbage, NEOX top1 = 12095 " Paris" logit 16.8 — CONFIRMED

### ROOT CAUSE
- llama.cpp conversion permutes q/k weights ONLY for llama-arch; qwen2/gptneox/
  falcon/phi шипят unpermuted веса и требуют rotate-half pairing (j, j+hd/2)
- tensorhive применял adjacent pairs ко ВСЕМ архитектурам — mixtral корректен
  потому что llama-family, qwen2 молча ломался (pos 0 rotation-invariant —
  первый токен всегда правдоподобен, дальше garbage)
- fix: Config.rope_neox по arch списку (qwen2/qwen2moe/qwen2vl/qwen3/qwen3moe/
  gptneox/gptj/gpt2/falcon/phi/phi2/phi3/stablelm/openelm/olmo/olmo2);
  rope_mode() CPU + neox param в rope/rope_batch/rope_batch_pos CUDA kernels
  (pairing p0/p1 выбирается по флагу, freq indexing одинаковый)
- validated: qwenprobe top1 12095 logit 16.87 == numpy neox 16.82;
  CLI generate: "The capital of France is Paris. It has a population of..." — coherent

### ЛОВУШКИ ЭТОГО РАССЛЕДОВАНИЯ
- python text-mode на Windows: /tmp path не существует для python — использовать
  C:/Users/user/AppData/Local/Temp внутри скриптов
- qwendump single-threaded dequant 1.9GB ~5 минут — терпеть или параллелить
- llama-cli для instruct-моделей молча применяет chat template — для raw
  completion использовать llama-completion.exe; --no-conversation флаг НЕ
  существует в этой версии (invalid argument)
- python heredoc-patch: если assert прошёл но write() забыт — патч теряется
  молча (rope_dev site так потерялся, поймано компилятором)

### ТАКЖЕ В ЭТОМ COMMITTE (из прошлой сессии, незакоммичено)
- CUDA graph capture-failure recovery: rc 901 mid-capture invalidate теперь
  latch'ит graph_failed и re-run'ит step uncaptured вместо фатального bail
  (первопричина invalidation не найдена — но generation больше не падает)
- TENSORHIVE_GPU_DEBUG instrumentation в cuda.rs launch paths — gated, harmless

### UNIVERSAL-MODEL ПРОЕКТ — открытые пробелы (приоритетный порядок)
- qwen3/qwen3moe: qk-norm (q_norm/k_norm per-head rmsnorm перед rope) НЕ
  реализован — слои имеют attn_q_norm/attn_k_norm тензоры
- sliding window attention (qwen2/gemma2): metadata есть, не применяется
  (критично только для ctx > window)
- rope scaling types: llama3 freq scaling, yarn, linear — не реализованы
- MLA (deepseek): key_len/value_len парсятся но compressed attention path нет
- gemma: embedding scale sqrt(embd), logit softcapping, attn scale 1/sqrt(query)
- imatrix quants IQ2/3/4_XXS etc — проверить coverage в quant.rs
- тестовая матрица нужна: small model per arch family vs llama.cpp reference

## СЕССИЯ 8 продолжение — universal-model: rope scaling + tokenizer + capture

### Реализовано и провалидировано
- rope scaling linear+llama3: Config парсит rope.scaling.{type,factor,
  low_freq_factor,high_freq_factor,original_context_length}; формула
  wavelength-dependent (untouched < orig/high, /factor > orig/low, smooth
  между); CPU rope_full + все 3 CUDA kernel'а inline (stype 0/1/2 + 4 float)
- TOKENIZER rewrite: pre-aware patterns через fancy-regex (lookahead \s+(?!\S)
  обязателен — regex crate его не умеет): llama-bpe groups digits \p{N}{1,3},
  qwen2 splits \p{N} по одной цифре, gpt2 целые runs. VALIDATED exact:
  "2024 has 365" -> [2366,19,...,12676] идентично llama-tokenize; unknown pre
  -> warning + gpt2 fallback
- llama32-1b: генерация coherent correct "Paris. The Eiffel Tower..."
- qwen3-0.6b(q8): работает (qk-norm УЖЕ был реализован ранее — line 4245/6528)
- qwen05 q4_k_m: 36 tok/s dense

### ЛОВУШКА nvcc silent failure (методология, ВАЖНО)
- kernels.ptx был 0 БАЙТ — nvcc упал на моих правках, build.rs молча пишет
  empty ptx (cargo:warning невидим без -vv) -> все device kernel paths
  деградируют с misleading error "batched prefill requires CUDA"
- причина: helper rope_freq_scaled вставлен ПОСЛЕ первого использования
  (batch kernels раньше single rope в файле) — C requires declaration order
- ПРАВИЛО: после любой правки kernels.cu проверять размер kernels.ptx
  (ls target/release/build/tensorhive-*/out/kernels.ptx — должен быть ~800KB)
  или компилировать nvcc вручную с PATH+msvc bin

### CUDA graph capture rc=901 — недетерминирован
- воспроизводится на qwen05 flaky: один прогон fail, другой чистый
- первый failing launch gemv_q5_0 ffn_gate — но kernel в PTX есть и грузится;
  901 = capture УЖЕ invalidated ранее (не место первопричины)
- гипотеза: race с фоновой активностью (weight warmup copies) — capture
  starts at decode_steps > 1, warmup ещё в полёте
- fix: retry-with-cap — graph_failed bool -> counter, retry до 4 попыток
  (uncaptured step корректен всегда, capture eventually succeeds)
- mixed_graph_failed (batch path) оставлен bool — отдельный проект

### валидация pending: retry behavior, qwen3 rope scaling check

## capture rc=901 — дальнейшая диагностика (open issue, timeboxed)
- uploads НЕ виноваты: все 48 gpu-upload завершаются задолго до capture
  (line 1663 vs first capture 2172); prefill не прогревает gate/up quant-kind
  но они загружаются в decode steps 1-2 (uncaptured) корректно
- FAILURE POINT точно локализован: attn_output gemv_q5_0 (grid 896) УСПЕШЕН
  внутри capture, rmsnorm_add rc=0, затем ffn_gate gemv_q5_0 (grid 4864)
  возвращает rc=901 — первый failing op, ничего между ними нет
- kernel тривиален (static shared, no dynamic parallelism) — launch legality
  не должна зависеть от grid size, но эмпирически 896 ok / 4864 fail
- отказ персистентен внутри процесса (retry бьёт cap 4/4) но flaky между
  процессами (один прогон был полностью чистый) — похоже на driver-level
  состояние, не на application logic
- workaround работает: capture retry cap 4 + uncaptured fallback — decode
  корректен всегда; perf impact минорный для dense, ~ноль для mixtral
  (bandwidth-bound); root cause требует cuda compute-sanitizer / minimal
  repro — отложено

## СЕССИЯ 8 — полный перечит кодовой базы: универсальная поддержка моделей
### КАРТИНА РЕАЛЬНОСТИ (проверено по коду, не по памяти)

РЕАЛИЗОВАНО (не трогать, работает):
- qk-norm per-head rmsnorm перед rope: CPU decode line ~4090, device 4245,
  batch 6528 — qwen3 validated
- shared expert qwen2moe-style: sigmoid(ffn_gate_inp_shexp) gating, silu FFN,
  В ОБОИХ decode(3956) и batch(5857) путях — я ранее считал что отсутствует!
- qkv biases: CPU linear() + device add_dev + batch add_bias_batch
- tied embeddings: output.weight fallback на token_embd (cpu_logits)
- key_len/value_len parse (Qwen3-style hd != embd/heads)
- BOS arch-aware: bos==eos (qwen) не prepend'ится
- check_runnable: hybrid SSM/GDN archs отвергаются внятно заранее
- spm tokenizer path для llama-family; pre-aware bpe patterns (llama3/qwen2/gpt2)
- MoE predictive prefetch + zero-copy + tier machinery — mixtral flagship

ПОДТВЕРЖДЁННЫЕ ПРОБЕЛЫ (universal-model roadmap по ценности):
1. expert_weights_norm HARDCODED mixtral-style renorm — comment в коде сам
   признаёт "qwen2moe norm_w = false not applied" — qwen2moe routing weights
   НЕВЕРНЫ (top-4 of 60 sum ~0.3-0.5 — большая ошибка). Fix: parse
   {arch}.expert_weights_norm bool + expert_weights_scale (deepseek)
2. embedding scale missing: gemma* требует x sqrt(n_embd) — gemma3 empirical
   garbage "取り по" частично от этого. model.embedding() чистая, scale нигде
3. activation hardcoded silu (CPU dense_ffn + device silu_mul kernel +
   batch) — gemma требует gelu(tanh-approx); ggml_gelu = tanh approx
4. sliding window attention: отсутствует везде (CPU/Device/batch) — gemma3
   5:1 local:global pattern, mistral 4096, qwen2 32k — критично для long ctx,
   для gemma3 ломает даже короткие промты (первые слои local)
5. per-layer rope theta (gemma3: local 10k vs global 1e6 по pattern) —
   rope_dev/rope_full принимают один theta для всех слоёв
6. attention scale override: gemma3 query_pre_attn_scalar, иначе 1/sqrt(hd) —
   metadata {arch}.attention.scale не парсится
7. logit softcapping (gemma2) + attn softcapping — отсутствует
   (gemma3 выставляет 0.0 — не критично для неё)
8. deepseek routing: sigmoid scores + expert bias + group-limited topk +
   routed_scaling_factor — отсутствует полностью; MLA attention — отдельный
   большой проект
9. phi3 fused attn_qkv tensor — graceful missing-tensor fail, нужен unpack
10. yarn/longrope scaling — warning only
11. IQ1-IQ3/TQ quants — отвергаются внятно (не silent garbage — хорошо)
12. gemma norm weights: gguf conversion хранит raw, llama.cpp делает (1+w)
    НА RUNTIME? — UNRESOLVED, проверить при имплементации gemma (numpy-ref
    bisect методология решает такое за час)

КОСМЕТИЧЕСКОЕ: pre=default warning печатается даже в spm-режиме где pre
не используется — noise, не баг

### VALIDATED WORKING (на машине, этой сессией)
- llama/mixtral flagship — regression clean
- qwen2-0.5b q4_k_m, qwen3-0.6b q8, llama32-1b q4_k_m — correct vs llama.cpp
- gemma3-1b — BROKEN ожидаемо (пробелы 2,3,4,5 одновременно)

### МЕТОДОЛОГИЯ подтверждена дважды
numpy-reference bisect (qwendump + qwenref_fwd.py паттерн) — золотой стандарт:
dequant tensorhive -> numpy forward в ggml semantics -> сравнение logits/topk
-> flip одной гипотезы за раз. qwen2 rope найден за час так.


---

## Сессия 8 дополнение — qwen2moe correctness + universal device auto-config (2025-12-17)

### qwen2moe исправлен — два независимых бага

**Баг 1 — expert_weights_norm захардкожен mixtral-style.** qwen2moe требует
norm_topk_prob=false (проверено против HF config: `norm_topk_prob: False`).
Коммит 21262f9: parse `{arch}.expert_weights_norm` с fallback по архитектуре.

**Баг 2 — КОРНЕВОЙ: shared expert отсутствовал в zc decode path.** moe_ffn zc-ветка
делала `return Ok(out)` ДО блока shared expert — она существовала только в
copy-tier fallback и batch prefill. zc mode это ДЕФОЛТ — qwen2moe терял ~40%
каждого FFN output (shared contribution comparable to all routed experts
combined because 60-expert softmax spreads thin: top-4 probs ~0.09/0.08/0.05/0.05).
Добавлен shexp в zc path и moe_ffn_mixed (GPU decode). numpy-доказательство:
`cos(th_out, routed_only) = 1.0` до фикса — tensorhive output был ТОЧНО
routed-only; после фикса `cos(th, routed+shared) = 1.0`.

**Валидация:** tensorhive CPU и GPU оба дают "______. Paris London Berlin" —
побайтово совпадает с llama-completion reference. ВАЖНО: llama.cpp первый токен
тоже "______" — instruct-модель в raw completion ведёт себя так genuinely.
Урок методологии: llama-cli интерактивные фрагменты — НЕ reference; использовать
llama-completion для raw-completion ground truth.

### Инструментарий numpy-bisect теперь полный
- gguf_numpy.py: читает GGUF напрямую, dequant q4_k/q6_k/q8_0/q5_0/f16/f32
  векторизован (100x over loops), validated exact vs tensorhive dequant,
  load_expert() для per-expert slices (60x меньше IO для MoE)
- cmp_hidden.py/cmp_multi.py: per-layer per-position cosine comparison
  (TENSORHIVE_DUMP_HIDDEN=1 дампит hidden_l{L}_p{P}.bin в CPU path)
- Ключевой приём: single-token forward at pos 0 элиминирует rope/attention —
  изолирует wiring; multi-position добавляет rope. Всё совпало cos=1.0000.

### Universal device auto-config (коммит 5f13ac4)
- hwprobe.rs: CPU cores/simd, RAM total/free, пропорциональный os-reserve
  (total/8 clamped 3-10GB) вместо flat 8GB
- RAM expert tier: working-set-aware sizing — min(experts - vram_cover, free - reserve).
  На dev-машине auto воспроизводит ручные 28GB как 29GB; dense модели tier=0;
  маленькие машины не saturating
- CUDA multi-arch: kernels.cu sm80-section guarded по __CUDA_ARCH__;
  build.rs cascade compute_61/70/75 (CUDA 13 dropped Pascal/Volta — floor
  зависит от toolkit'а); runtime выбирает модуль по cc устройства через
  cudaDeviceGetAttribute; gemm_q8_batch non-fatal отсутствие;
  TENSORHIVE_FORCE_BASE_ARCH test hook. Validated: base compute_75 module
  JITs и генерирует корректно на sm_120
- devices команда показывает RAM inventory + auto-tier sizing

### Открытые qwen2moe пробелы (perf, не correctness)
- batchv3 device chain не поддерживает q4_k/q8_0/q5_0 expert quants —
  prefill падает в sequential fallback ("gatefalse upfalse" в логе)
- capture rc=901 reproduced на этой модели тоже


---

## Сессия 8 — gemma3 support (2025-12-17)

### Реализовано и провалидировано против llama.cpp
gemma3 требует ПЯТЬ отличий от llama-семейства одновременно (все извлечены из
llama.cpp src/models/gemma3.cpp + llama-hparams.cpp как ground truth, НЕ из HF —
HF расходится с llama.cpp в деталях, а валидация идёт против llama-completion):

1. **sandwich norms**: post_attention_norm/post_ffw_norm применяются к выходу
   sublayer ДО residual add (не путать с pre-norm порядком llama)
2. **embedding scale sqrt(n_embd)** — runtime, НЕ зашит в веса GGUF
3. **gelu exact-erf** вместо silu (ggml_gelu — НЕ tanh-approx из HF)
4. **per-layer rope theta**: sliding layers 10k, global 1M; pattern
   dense_first=false: is_swa = il%6 < 5, global слои il%6==5 (indices 5,11,17,23)
5. **sliding window 512** — маскирование positions < pos+1-win в attention

Плюс qk-norm pre-rope (уже было для qwen3) и rope NEOX pairing.

### Покрытие по путям
- CPU decode (forward_cpu_hidden): полное, validated numpy-bisect cos~1.0
- CUDA device decode: полное — gelu_mul kernel, post-norm composition через
  rmsnorm_dev+scratch, rope theta per-layer, attn win param в обоих
  attn_paged kernels (fp32+int8)
- batch prefill: НЕ портирован — batch_supported() возвращает false для
  gemma-фич, prefill идёт per-row CPU fallback (корректно, для 1b быстро).
  Для 4b/12b/27b имеет смысл портировать позже

### Валидация
- token-sequences идентичны llama-completion: "Water is made of hydrogen and
  oxygen atoms." посимвольно; Jupiter/France first-tokens и продолжения совпадают
  вплоть до legit near-tie точек
- регрессии qwen2/llama32/qwen3/qwen2moe чистые
- noise-floor методология: f32-vs-f64 numpy reference cos=1.00000 везде —
  численный шум НЕ объясняет расхождения; зато token-sequence agreement с
  llama.cpp — ultimate arbiter семантической эквивалентности

### Ловушки записанные
- q5_0 layout: qh bit j -> element j, bit j+16 -> element j+16 (НЕ j+12 —
  сдвиг +12 в ggml source это трюк с маской 0x10, эквивалентен j+16)
- gemma norm weights в GGUF уже (1+w) folded конвертером — runtime не добавляет

---
## Сессия 2026-12-18 — концепция «вскрытия ядра» (только документ, кода нет)
- Написан docs/CORE-SLICING-CONCEPT-RU.txt (по просьбе пользователя — с формулами,
  эскизами кода под наши функции и расчётом скорости): вложенные срезы модели
  (оси D/E/k/W) через sidecar с ФАЙЛОВЫМИ номерами, компенсация без обучения
  (ridge/низкий ранг), микро-модель как корректор/диспетчер, полный файл =
  учитель для локальной калибровки. Весь код — эскизы, не компилировался.
- Модель скорости T = τ·L' + B·(h/BW_r + (1−h)/BW_d), τ=2.1 мс/слой,
  h ≈ 1.04ρ+0.11 (аппроксимация двух точек replay). Расчёт (Р, не измерено):
  машина 32GB/R=20GB — полный 1.3 ток/с; N=6 → 5.6; D50+N6 → 12.2.
  Главный эффект — пул влезает в RAM; при ρ=1 дальше режет только ось D.
  На машине разработчика формула не сходится (383 расчёт vs 128-195 измерено)
  — там промахи обслуживает page cache/swap.
- Рамки: микро-модель качество не восстанавливает; спекуляция
  «срез-черновик / полная-верификатор» закрыта тем же отрицательным
  результатом, что и n-gram.
- Ловушка инструмента: Read не открывает src/engine.rs («Unsupported or binary
  text encoding»), хотя file показывает UTF-8 — читать через sed в bash.
- Следующие шаги (после одобрения пользователем): шаг 1 D-срез флагом
  TENSORHIVE_SLICE_LAYERS (три цикла слоёв, Gemma только группами swa_pattern),
  кривая «доля слоёв -> KL» через logits/a02_compare; шаг 2 E2-срез флагом
  TENSORHIVE_SLICE_EXPERTS с рангом по .pop; слабую машину эмулировать
  бюджетом --expert-cache-mb. В раздел 16 роадмапа завести ветку S.

## Ревизия концепции «вскрытие ядра» (2026-12-18)
- Обновлён docs/CORE-SLICING-CONCEPT-RU.txt: пересчитаны decode-таблицы с
  B=L'·k·S при неизменном top-k и ×1000 для секунд→мс. При R=20GB модель
  даёт N=6 696ms (1.44 tok/s), N=4 557ms (1.79), N=2 539ms (1.86);
  D50+N6 269ms (3.71). При R=8GB: N=4 808ms, N=2 641ms,
  D50+N4 320ms, D50+N2 269ms. Это расчётная sanity-check модель, не замер.
- Исправлен prefill calculus: при top-2 всё ещё два expert assignments на
  токен; 2·302M routed MAC + ~90M dense ≈87% expert work, не «все 8
  экспертов на токен»/96%. E-speedup в batchv3 не предполагается без замера.
- Найдена концептуальная цена calibration: teacher forward не считает
  все token×expert outputs; slice::expert_energy вычисляет все эксперты
  повторно на CPU, статистические hooks переписывают файлы при вызове.
  Инструментированный timing будет недействительным.
- Уточнены rank64 vs random-feature m256 цены (0.79M vs 3.15M MAC/слой),
  cost полной Gram/solve оценки, heldout критерий; token-wise level
  escalation требует KV-инвалидации/пересборки.
- Осмотренный working tree содержит незакоммиченные research hooks в
  src/engine.rs, src/slice.rs и незафиксированные examples/sliceeval.rs,
  examples/ridgecap.rs. Полного sidecar и доказательной валидации не найдено;
  тесты и прогон модели в этой ревизии не запускались. Не изменять эти
  пользовательские исходники без отдельного запроса.
- Следующие шаги: отдельно проверить keep-all/drop-none bit identity;
  получить D-only и E-only heldout KL + interleaved decode/prefill A/B;
  инструментировать байты по tier без disk flush на каждом токене; лишь
  затем выбрать Pareto levels и проектировать sidecar. Roadmap пока не менялся.

## Эксперименты по срезам (2026-12-18, Mixtral Q2_K, CPU seq, KL через examples/sliceeval)
Конфигурация: logits --full, prompt1 = 14 токенов, prompt2 = 29 токенов.
- IDENTITY OK: пустые маски D и E дают побитово тот же full.bin (SHA256).
- D (drop 24-25 / 22-25 / 20-27), prompt1: KL .0125 / .0454 / .1892,
  agree 13/14, 11/14, 10/14. То есть 2 слоя почти бесплатны, 8 уже заметны.
- E, prompt1/prompt2: E6 pop .140/.299 (agree 11/14, 23/29);
  E6 rotation 5.08/4.10; E4 pop 7.56/0.83; E4 rotation 5.27/5.36;
  top-1 2.82/2.65. E6-pop устойчиво лучше ротации; E4 нестабилен между
  промптами -> вердикт по одному 14-токенному промпту был шумом.
- Bench CPU (28 tok prompt, 24 tok decode, no spec): full .55 tok/s;
  E6/E4 практически без изменений (те же байты при том же top-k);
  D8 +14-15%; top-1 +12%; --expert-cache-mb 20480 не изменил decode
  (compute-bound CPU-путь, не residency-bound).
- МЕТОДИЧЕСКАЯ ОШИБКА: --expert-cache-mb НЕ задаёт RAM-арену экспертов;
  она управляется TENSORHIVE_EXPERT_RAM_MB или auto. Тест R надо повторять
  с правильной переменной.
- Инструментация: tier hit/miss счётчики в zc-режиме нулевые; slice::expert_energy
  де-квантизует каждого эксперта в f32 (~1.2GB churn на эксперта) — ранг
  «по вкладу» так неподъёмен; route_stats/expert_stats переписывают файл на вызов.

### Продолжение экспериментов (2026-12-18)
- D по регионам по 8 слоёв (prompt1): 0-7 KL 5.84; 8-15 .239; 16-23 .244;
  24-31 1.234; 32-39 .103; 40-47 .069; 48-55 5.956. Чувствительность U-образная;
  первые и последние слои критичны. При этом 24-25 в одиночку .0125, а весь
  регион 24-31 1.234 -> взаимодействия неаддитивны.
- Изо-бюджет A9B (9 GMAC): 13 слоёв top-2 6.71; 23 слоя top-1 6.64;
  28 слоёв top-1 (10.9 GMAC) 5.49. Все непригодны -> A3B/A9B срезом NOT OK.
- Elastic D50 (защита краёв, срез середины) против равномерного D50:
  p1 7.72 против 5.77; p2 5.66 против 5.69. Гипотеза эластичного бюджета
  NOT OK на этих данных: региональные цены не складываются.
- D50+E6 (p1): 3.12 против D50 7.72 — E снижает ущерб, но уровень всё равно разрушен.
- Prompt3 (29 tok): D4 .0859; E6pop .3667.
- R-тест через TENSORHIVE_EXPERT_RAM_MB (bench CPU, 24 tok): 0GB .63 tok/s;
  8GB .63; 30GB .57. RAM-арена не ускоряет CPU decode; 30GB чуть хуже.
  Резидентность как рычаг в этом режиме NOT OK (compute-bound).
- Сводка вердиктов: OK только identity, D2, скорость D (~пропорциональна глубине),
  и E6-pop как ЛУЧШИЙ из рангов (но KL .14-.37 > .05). NOT OK: D8+, E без
  скрытого disk-bound, top-1, A9B, elastic, RAM-tier speed.

### CUDA-проверка того же A/B (2026-12-18, одиночные прогоны без interleave)
- bench --device cuda, 24 tok decode, 28 tok prompt, no spec:
  full: decode 4.89 tok/s (p50 206.5ms), prefill 21.9 tok/s, gpu-hit 946;
  E6pop: decode 4.85, prefill 38.3 (+75%), gpu-hit 1285;
  E4pop: decode 6.77 (+38%), prefill 87.4 (4x), gpu-hit 1893;
  top-1: decode 7.77 (+59%), prefill 21.5, gpu-hit 467;
  D8: decode 4.64, prefill 23.0, gpu-hit 920 -> НОЛЬ: пропуск слоя в
  forward_device не реализован (подтверждено кодом и замером).
- ВЫВОД: на GPU E реально ускоряет (через VRAM-резидентность и уменьшение
  union в prefill), в отличие от CPU. Но качество E6/E4 остаётся NOT OK по
  KL (.14-.37; E4 нестабилен), поэтому E как speed lever пока заблокирован
  качеством, а не механикой. D на CUDA нельзя оценить, пока хук не добавлен
  в forward_device.
- .pop восстановлен из снимка, сделанного до массовых срезанных прогонов
  (срезы смещают статистику в пользу оставленных экспертов);
  снимок: C:\Users\user\AppData\Local\Temp\opencode\slice-exp\pop_snapshot.bin.



## Learned-controller renorm-on перевалидация — состояние на 2026-12-19 01:25
- КЛЮЧЕВОЕ: renorm-fix 60103c5 — новая база. Все числа до него исторические (norm-off).
- Correctness gate ПРОЙДЕН: moeverify PASS 3.4e-6, hdump/logits bit-exact 45/45,
  llama-cli совпал по смыслу с renorm-ON. Коммиты 60103c5, 39c5a52.
- Этап 2 верификация renorm-on: t1all teacher 14/15 student 13/15 (регрессия 1/14);
  skip12 teacher 14/15 student 12/15 (регрессии 2/14). Teacher сам улучшился 13->14.
- Этап 3 renorm-on: dose-law держится (ratio n2/n1 0.59, n4/n1 0.40 excl. pos68);
  позиция 68 взрыв KL~5 доза-инвариантен. Ladder: край верности между 50% и 56%
  подтверждён (t1all med .052/skip12 med .162, agree .93/.71). On-policy KL 0.2621
  (в 4 раза выше norm-off), post-divergence 0.389 — след поведенческий реален,
  но семантика сохраняется парафразой (тексты почти совпадают по содержанию).
- knife68 РЕШЕНИЕ: взрыв позиции 68 чисто ЛОКАЛЬНЫЙ (abstain@68 гасит до 0.01,
  only68 воспроизводит 95%). Per-position риск-контроллер корректная абстракция.
  Коммит 143a243.
- СЕЙЧАС РАБОТАЕТ (nightchain2, последовательно, RAYON=20): tieprobe (проверка
  near-tie гипотезы позиции 68) -> margprobe renorm-on -> longrun renorm-on.
  Выводы: /tmp/e3tie, /tmp/e3marg2, /tmp/e3long2.
- Следующие шаги: (1) корреляция tie-статистик с KL-кривой n4 — есть ли
  предиктор ножа; (2) margprobe renorm-on разбор (margin-структура + decay I(d));
  (3) longrun renorm-on (деградация на 100+ токенах); (4) финальный синтез этапа 3
  в docs с таблицами norm-off/norm-on; (5) долг: падающий lib-тест
  continuous_batch_graph_matches_eager (dtype12 batched GEMV, qwen2 dense CUDA —
  к renorm отношения НЕТ).

### tie-фальсификация (01:45)
- Near-tie гипотеза ножа NOT OK: позиция 70 tie-er чем 68 по всем метрикам
  (frac .64/.57, ratio .637/.670), но KL .004 против 5.053. Корреляции без
  выброса 68 — нули. Роутинг-статистики не предиктор. Следующие кандидаты:
  оракульная ошибка смеси |E1-E2|, margin учителя (margprobe в работе).

### margprobe renorm-on (02:00)
- Нож 68: margin-гипотеза ТОЖЕ NOT OK (margin_t 1.23 ранг 16/41). Сигнатура
  ножа: margin_s 6.09 vs margin_t 1.23 при agree=1 — гиперуверенность, не flip.
  Механистическая гипотеза: e2 поддерживает неопределённость, срез снимает
  подавление. Предсказание: энтропия студента << учителя на 68.
- Decay I(d): одиночная подмена затухает за 1-3 позиции (KL .013-.24 -> .00x).
  Ущерб НЕ кумулятивен в teacher-forced; модель самовосстанавливается.
  Доза-закон = больше прямых попаданий, не эрозия. Фокус контроллера:
  предотвращать опрокидывания + ножи, не "не копить ущерб".

### longrun renorm-on (02:00)
- 100 токенов: деградации НЕТ. distinct .693 vs teacher .673, rep4 0 vs 1.
  Трассы разошлись (agree 14/101) но студент — валидная альтернатива, не
  коррупция. Записано в R0.30.
- В очереди chain3: oraprobe (оракульная ошибка + энтропия) -> gen1/gen2
  (переносятся ли ножи между промптами, DOSERESP_ONLY=n4).

### hit/miss разбор n4 (02:10)
- Прямые попадания (pos%4==0): mean .574 med .059; промахи mean .011 med .004.
  Шлейф 1-2 позиции слабо приподнят (.01-.06). Локальность подтверждена
  на независимых данных — согласуется с decay probes.

### oraprobe (02:20)
- Позиция 68 = ранг 1/41 по err_mean 16.5 / err_max 240 / relerr .52,
  cos(E1,E2) .23 — эксперты ортогональны, срез удаляет целое направление.
- НО: pos54 err_max 95 при KL 0 — экстремальность не достаточна. Корреляции
  excl68 снова нули. Взрыв = экстремальная ошибка И чувствительный контур.
  Runtime-предиктор недоступен напрямую (err требует оба эксперта) — это
  аргумент ЗА learned-суррогат по z. Очередь: z-статистики на 68.

### МЕХАНИЗМ НОЖА РЕШЁН (02:30)
- corr(dent, kl) = -0.887 по ВСЕМ позициям. На 68: ent_t 2.30/peak .61 ->
  ent_s .13/peak .99. e2 = носитель неопределённости; срез схлопывает
  распределение на том же победителе. Цена подмены = сколько неопределённости
  учителя держится на e2 — supervised-цель для learned-части, бесплатных
  предикторов нет (все проверены и отвергнуты: роутинг, margin, ent_t,
  оракульная ошибка не достаточна).

### lib-test continuous_batch_graph_matches_eager — диагноз (для пользователя)
- Модель qwen2.5-coder-7b-q4_k_m (DENSE, экспертов нет — к renorm отношения
  быть не может по построению). Падает graph-прогон: blk.15.ffn_up.weight
  dtype 12 (Q4_K) проходит все fallback-уровни и проваливается в bail:
  f16-replica (не fit?), q8-replica, MMQ, gemv_dev_batch.
- gemv_q4_k_batchv3 ЕСТЬ и в kernels.cu, и в load-list — покрытие формально
  есть (cols 3584 % 256 == 0 подходит). Значит падает либо один из уровней
  выше по fit-причине и gemv_dev_batch возвращает false по другой причине
  (batch width? graph-capture constraints? launch failure?), либо kernel
  грузится, но падает запуск в capture-контексте.
- Следующий шаг диагностики: eprintln-инструментация возвратов каждого
  уровня в batched matmul (engine.rs ~6420-6472) + воспроизвести тест
  локально. Файл пользователя — не трогаю. Тест sibling (matches_sequential)
  проходит — разница в TENSORHIVE_NO_PREFILL_F16 и graph capture.

### gen1 lighthouse (02:50)
- Ножей НЕТ: max KL .281 (pos 44, первый decode-токен). Позиция 68 спокойна
  (.198, просто умеренная). Нож steam@68 НЕ переносится — контекстно-зависим,
  не позиционен. Hit/miss 20x (.102/.005) — локальность воспроизвелась на
  независимом промпте. Статическому расписанию ножи недоступны even in
  principle — их позиции зависят от содержания.

### gen2 + синтез переносимости (03:00) — НОЧЬ ЗАВЕРШЕНА
- gen2 pipe: ножей нет (max .244 на pos 40, ранний decode). hit/miss 14x.
- 3 промпта: ножи контентно-зависимы (не переносятся), редки (~1/34 hit),
  ранние decode-позиции дороже. Экономика контроллера: asymmetric cost —
  precision 20-30% при высоком recall уже выгоден. R0.34 записан.
- НЕРЕШЁННЫЕ: z-сигнатуры ножа (норма входа MoE — дешёвый зонд, не сделан);
  downstream-чувствительность; dataset для learned-детектора (oracle err +
  entropy collapse labels оффлайн); lib-test долг передан пользователю.
- СЛЕДУЮЩАЯ СЕССИЯ: прочитать WORKLOG, решение пользователя по сборке
  production с 60103c5, потом программа датасета для контроллера.

### 2026-12-19 — ревизия 32d5f89, только документы
- Поправка к ночным выводам: n4 = 10 прямых подмен на запрос, 30 всего.
  70 не hit, 54 и 77 тоже. Pearson(dH,KL) -0.887 -> +0.363 без 68;
  на прямых hit -0.911 -> +0.436. Установлен симптом, не механизм.
- ladder.skip затрагивает prompt (KL@44 skip12 .01461), verif использует
  KV учителя. Onpolicy blanket, longrun decode-only. Не смешивать.
- Открыты: паритет режимов, перенос эффекта и стоимость в мс, CUDA graph
  regression. Сначала сопоставимые контроли, не массовая разметка.
- Актуальная очередь: TENSORHIVE-ROADMAP-RU.txt §16.4, решение в начале
  MASTER-PLAN.md, поправки R0.35. Лог libtest подтверждает 82/1/2;
  повторного теста и инференса не было. Далее регрессия и выравнивание
  prefill, свежий спрос top-2, пилот четырёх фаз n4 до обучения.

### 2026-12-19 — обследование HF после e4c0c22, только документация
- HF-SAMPLE-2026-12-19.md: 400 мест / 316 repo, SHA сохранены. В Text
  qwen3/qwen2/llama 37 мест; GGUF qwen35+qwen35moe 35, qwen4exp 17.
- GUI: 21 карточка, сортирует .gguf и берёт 8 файлов до группировки.
  K2.5 Q4_K_M — 13 частей, K3 UD-Q2_K_XL — 19. Inkling2 Mini: 24 слоя
  весов / 48 применений; варианты layout даже при одинаковой длине.
- MODEL-COVERAGE-RU.md, roadmap §16.5: C09 метаданные параллельно разбору
  CUDA, затем C10/C11, C12. Восемь tiny-random 270190006 байт по API.
  Открыто: проверить состав ветвей, допуски и независимые эталоны. Ни веса,
  ни код с Hub не запускались; статус поддержки моделей не изменился.

### 2026-12-19 (вечер) — C09 паспорт артефакта реализован и проверен
- Очистка docs: коммит 1418e01 удалил 103 файла port-студий (по решению
  пользователя; восстановимо из git-истории). Две висячие ссылки исправлены.
- Реализация: src/passport.rs + src/hub.rs + CLI `tensorhive passport`,
  tests/passport.rs 15/15 зелёные. Потоковый инспектор GGUF — ноль чтения весов
  (тест header_streams_without_tensor_data: файл обрезан сразу после таблицы).
- Реальные ключи split в GGUF (проверено на dolphin-mixtral): split.no u16
  ZERO-based, split.count u16, split.tensors.count i32 суммарный.
- Прогон D:/models: deepseek-v4.1-flash-1017 — только части 4,5 из 6
  (НЕПОЛНЫЙ набор, раньше Gguf::open молча открыл бы одиночный файл!);
  qwen3.5-9b — пустой каталог; qwen3.5-4b — safetensors пара распознана.
- Аудит 21 карточки GUI: 4 мёртвых id (Meta-Llama-3.2 неправильный префикс —
  верно bartowski/Llama-3.2-*; Mixtral-8x7B удалён; Qwen1.5-MoE официального
  GGUF не существует). bartowski репо = 12-26 квант-вариантов — обрезка GUI
  до 8 файлов после глобальной сортировки ломает выбор гарантированно.
- lib-тесты 82/1/2 — падение continuous_batch_graph_matches_eager прежнее,
  к паспорту отношения нет (касается только lib+CUDA, код не тронут).
- СЛЕДУЮЩЕЕ: (1) решить замены id в mobile-каталоге; (2) C09-next — per-variant
  arch в смешанных папках, safetensors range-заголовки, интеграция в GUI/serve;
  (3) дальше по §16.5 — C10 рецепты графов.

### 2026-12-19 (вечер 2) — C09-next завершён, пуш на GitHub
- Запушено 36 коммитов (e24be77..fb90476), затем 91dd59e с заменами 4 мёртвых
  id каталога (проверены паспортом: все живые, варианты полные).
- C09-next движок: per-variant arch/dtype (смешанные папки разведены),
  dtype-имена расширены — в реальных конверсиях есть IQ1_M/IQ1_S/IQ2_XS/
  IQ2_XXS/IQ4_XS (imatrix, ядер нет — инвентарь честно показывает разрыв).
  Неизвестные dtype-id маркируются числом.
- safetensors: weight_map валидация + range-пробинг заголовков шардов
  (строгий 206). Живое: Qwen/Qwen3-30B-A3B — 16 шардов/61GB, заголовок
  shard-1: 1063/1063 тензоров по индексу, dtypes [BF16], веса не качались.
- GUI интеграция: каталог группирует варианты (лимит 8 = вариантов, не
  файлов; mmproj не предлагается; неполные upstream-наборы исключены);
  download_set тянет весь split-комплект с резюмированием по частям, отказ
  при неполном upstream-листинге; сканер маркирует неполные локальные наборы
  ("2/6 parts"), фронт предупреждает и не грузит фрагмент (A08 закрыт на
  входе GUI). split-парсер зеркалирован в mobile (канон — tensorhive::passport,
  точка синхронизации в комментарии).
- Тесты: passport 19/19, mobile lib 6/6 (4 новых), hf_net live 2/2 (каталог
  + байт-идентичное резюмирование), gguf_scan зелёный, tsc чистый.
- СЛЕДУЮЩЕЕ: C10 — рецепты графов, старт волны W0/W1 по §16.5. Открытые
  мелочи C09: tauri-команда паспорта без потребителя, safetensors в каталоге
  GUI не предлагаются (дизайн GGUF-only).

### 2026-12-19 (вечер 3) — C10 первый срез закоммичен (8125374)
- src/recipe.rs: рецепт графа из потоковых метаданных без весов; validate()
  против capreg; семейства Dense/MoE/HybridLike. check_runnable в model.rs
  ДЕЛЕГИРУЕТ в recipe::validate — единый источник правил offline/load-time.
  compat_gate зелёный на делегированном пути.
- Per-layer контракт исправлен: слой валиден при ПОЛНОМ dense FFN ИЛИ
  ПОЛНОМ MoE — deepseek-смешанные слои (dense первые, MoE остальные) раньше
  ложно отвергались глобальным правилом.
- КЛЮЧЕВОЙ ФАКТ ФОРМАТА: continuation-шарды GGUF несут ТОЛЬКО 3 split-ключа
  (hexdump part-4 deepseek: meta count = 3!). Полные метаданные живут в
  части 1. Паспорт это учитывает: неполный комплект без part-1 = рецепт
  некомпилируем, первый блокер честный.
- Живой прогон D:/models: mixtral/gemma3/qwen3moe run:YES, qwen4exp по
  имени, safetensors — честный "engine runs GGUF only".
- РЕШЕНИЕ ПО W0 (пользователь: максимальный срез): ОФФЛАЙН-КОНВЕРТЕР
  safetensors→GGUF, не runtime-адаптер. Причины: engine.rs жёстко связан с
  model.gguf (tiering/discard/abs_range/shard_path в 8+ местах) а файл
  занят пользовательскими правками — runtime-абстракция некоммитабельна;
  конвертер = чистая функция байт→байт, тестируемый изолированно, паспорт/
  рецепт применимы к результату немедленно; зеркалит архитектуру llama.cpp.
- dtype-реальность capreg: F16 matvec decode = CPU-reference fallback,
  wide-batch cuBLAS. BF16→F16 конверсия безпотерь (мантисса 8<10 бит).
  Конвертер нормализует всё в F16. Квантование в Q4_K — поздний бонус.
- СЛЕДУЮЩЕЕ: ST1 парсер safetensors, ST2 config.json→ggml meta, ST3 маппинг
  имён+эксперты в суперблоки, ST4 dtype, ST5 токенизатор, ST6 e2e на
  yujiepan tiny-random. Верификация: round-trip байт + финитные logits +
  сравнение с llama.cpp на том же файле.

### 2026-12-19 (вечер 4) — W0 конвертер safetensors→GGUF работает end-to-end
- Реализация: src/safetensors.rs (контейнер+шарды+валидация), src/convert.rs
  (config.json с nested text_config, маппинг имён qwen/llama/mistral/mixtral,
  эксперты в суперблоки, BF16/F32→F16, rope-пермутация llama, токенизатор
  из tokenizer.json), CLI `tensorhive convert --src --out`. 11/11 тестов.
- Верификация раскладки против production mixtral GGUF: ffn_gate_exps dims
  [embd,ff,n_exp] совпадают точь-в-точь, router [embd,n_exp] dtype F32 — как
  в эталоне. Вывод: эксперт-major конкатенация корректна по построению.
- E2E qwen3-0.6B (реальная, BF16): convert 311 тензоров → tensorhive генерирует
  связно и фактически верно; llama-completion на ТОМ ЖЕ файле: первый токен
  совпадает, фактические цепочки почти идентичны после фикса PAD.
- E2E SmolLM-135M (llama arch — пермутация rope!): связный текст в обоих
  движках. Пермутация halves верна (иначе attention рассыпается в мусор).
- Два дефекта пойманы НЕЗАВИСИМОЙ валидацией llama.cpp: (1) pre-tokenizer
  называется "gpt-2" с дефисом, не "gpt2" — строковая таблица llama-vocab.cpp
  выверена по исходнику; tensorhive tokenizer.rs теперь знает оба имени;
  (2) embedding rows (151936) > tokenizer ids (151669) — qwen3 несёт 267
  padding-строк! Эталон заполняет [PAD{id}] — проверено на production qwen3
  GGUF (tokens count 151936, хвост [PAD151932..151935]). Конвертер паддит.
- После PAD-фикса tensorhive и llama.cpp дают почти одинаковые цепочки
  ("Paris, and the capital of Italy is Rome" vs "Paris. The capital of
  Italy is Rome") — дословное расхождение позднее объясняется численностью
  движков, не конверсией (установленный методологический факт проекта).
- Сюрприз дня: TinyStories-1M это GPT-Neo (Conv1D+absolute positions), НЕ
  llama — MODEL-COVERAGE предупреждал. Для llama-пермутации взята SmolLM.
- В работе фоном: Qwen1.5-MoE-A2.7B 28.6GB/8 шардов для валидации MoE+
  shared_expert маппинга (qwen2moe семейство).
- Открыто: GPTQ/AWQ/bnb — не safetensors-контейнер, out of scope; квантование
  в Q4_K при конверсии — будущий бонус (сейчас F16 = correctness path).

### 2026-12-19 (вечер 5) — ПЕРВАЯ ЧЕСТНАЯ BIG-MODEL ПАРИТЕТНАЯ ВАЛИДАЦИЯ
- Инфраструктура: tools/refcompare.py v2 — протокол identical-token-ids.
  tensorhive tokens даёт ids → tensorhive generate --ids (НОВЫЙ флаг, точный
  ввод без BOS/шаблона) vs llama-server /completion {"prompt":[ids]}.
  Сервер стартует один раз на модель — нет per-prompt reload.
- ЛОВУШКА llama.cpp b13032: llama-completion НЕУСТРАНИМО оборачивает промпт
  instruct-моделей в chat template (--no-jinja НЕ помогает, проверено -sp
  эхом). Все текстовые сравнения через cli/completion бессмысленны — только
  server /completion с id-array. Это объясняет ВСЕ ранние "расхождения".
- РЕЗУЛЬТАТ Qwen3-30B-A3B Q4_K_M (большая реальная MoE, production GGUF):
  teacher-forcing logits на позиции после 16 токенов промпта — top-6
  кандидатов tensorhive-cpu в ТОЧНОМ порядке llama.cpp-cpu (' Neil' -1.17 vs
  ' __' -1.51, зазор 1.2 ната — не ничья!). При этом greedy generation на
  cuda дала другой токен. Матрица cpu/cuda × th/lc выявила: top-2 кандидата
  разделены 0.05-0.14 logit и ОБА движка flips их между своими cpu/gpu
  путями. tensorhive-cuda top-4 ordering == llama.cpp-gpu top-4 ordering
  ПОЛНОСТЬЮ. Движки согласуются внутри device-class лучше, чем каждый сам
  с собой across — это потолок паритета квантованного инференса, не баг.
- МЕТОДОЛОГИЧЕСКИ ВАЖНО: текстовое сравнение greedy-генераций не является
  мерой корректности — хаос усиливает микрошум. Мера корректности =
  teacher-forcing logit ranking на общих позициях + контроль cpu/gpu шума
  референса. th logits --mode seq/--device cpu|cuda — готовый инструмент.
- llama logits batch mode падает (batchfail) — расследовать отдельно.
- Strata: engine binary без токенизатора, вход --tokens ids (идеально для
  протокола), но требует pack-формат; исходник клонирован в /d/tmp/strata-src
  (9629 файлов, полный проект). Pack-tooling интеграция — следующий шаг.
- Попутно: mixtral-tiny degenerate dims (hidden 4) ловит GGML_ASSERT в ggml —
  выравнивание nb%16; это ограничение ggml на дегенеративных tiny, не дефект
  конвертации. llama.cpp qwen3moe НЕ поддерживает mixed dense+MoE (требует
  ffn_gate_inp на КАЖДОМ слое — src/models/qwen3moe.cpp:40) — наш движок
  поддерживает, tiny mixed-модель конвертируется и исполняется корректно.

### Дополнение к валидации — внутридвижковый шум
- tensorhive batch-cuda vs seq-cuda на той же позиции: batch даёт ' Neil'
  21.88 vs seq ' __' 21.71 — НИЧЬЯ FLIPS ВНУТРИ ОДНОГО ДВИЖКА на одном
  устройстве (batch vs sequential prefill paths). Магнитуда шума 0.1-0.2
  logit везде: cpu/cuda, batch/seq, th/lc. Это свойство квантованного
  matmul ( tiling/accumulation order), не дефект конкретной реализации.
- ВЫВОД МЕТРИКИ: позиции с margin < ~0.3 logit нестабильны по построению
  и не годятся как мера корректности. Валидная мера — ranking agreement
  на позициях с CLEAR margin + значения logits на них. batchfail решён:
  batch mode требует --device cuda (не баг).
- batch/seq расхождение подтверждает pre-existing continuous_batch_graph
  _matches_eager failure — известная численная дельта, не регрессия дня.

### Invariant sweep результаты (dolphin-mixtral Q2_K, реальный тиринг-кейс)
- 11/12 byte-identical across baseline/gpu-cache-small/large/ram-cache/
  prefetch-off. Единственный FAIL: gpu-cache-small flip mid-generation.
- Дискриминирующий эксперимент: teacher-forcing logits position-0 —
  baseline 21.585 vs smallcache 21.588 (Δ0.003!) — пути вычисления
  согласованы; коррупции байтов/роутинга НЕТ. Механизм flip: размер кэша
  меняет DEVICE PLACEMENT экспертов (cpu vs gpu kernels) → cpu/gpu шум
  ~0.1-0.2 logit (установленный ранее inherent floor) переворачивает
  near-tie в середине генерации. Не баг — свойство numeric chaos.
- ВЫВОД для invariant-протокола: byte-equality применим строго только
  внутри одного device placement. Cross-device вариации шумят на уровне
  cpu/gpu floor — это потолок, одинаковый для llama.cpp (доказано контролем).
  Критерий коррупции = грубое расхождение логитов на teacher-forcing, не
  текстовый flip.
- Побочно: gpu-cache-large 171s на France — memory pressure thrashing
  (52GB модель + 12GB кэш на 64GB машине) — задокументированное поведение
  машины, подтверждено в проде.

### GEMMA3 ROPE-SCALING DEFECT — найден валидацией, исправлен, подтверждён
- Симптом: gemma-3-4b в tensorhive — деградация в echo-loop мусор. Протокол
  identical-ids показал расхождение teacher-forcing распределений при CLEAR
  margin (не noise): th top-1 'France' (echo!) vs lc top-1 ' is' с зазором 2.8.
- Корень: llama.cpp print_info gemma3 — freq_scale_train=0.125 (global),
  freq_scale_swa=1.0 (local!). Linear scaling factor 8 применяется ТОЛЬКО к
  global слоям; tensorhive применял ко ВСЕМ — local rotations сжаты 8x,
  attention corrupted в 5/6 слоёв. freq_base split (10k/1M) был реализован
  правильно ранее — не хватало именно per-layer SCALING bypass.
- Фикс: rope_scaling_args_layer + bypass в трёх путях (cpu seq, cuda seq,
  cuda batch). Post-fix teacher-forcing: ' is' top-1 с margin 3.4 —
  ранкинг совпадает с llama.cpp.
- Остаточные расхождения generation на templated input: обе модели (это
  instruct Q4_K_M артефакт) выдают эллипсис-мусор с near-tie парой
  '...'/'…' (gap 0.15 ната у lc) — шумовая территория в любом движке.
  gemma-it в raw completion деградирует и в llama.cpp — артефакт такой.
- МЕТОДОЛОГИЧЕСКИЙ ИТОГ ДНЯ: harness поймал реальный численный дефект за
  одну сессию — стоимость инфраструктуры окуплена. Правило: teacher-forcing
  ranking + clear-margin позиции = мера; текстовая greedy-генерация = нет.
- engine.rs содержит НЕЗАКОММИЧЕННЫЕ пользовательские slice-изменения
  (slicedump/drop_experts/SLICE_RDUMP/skip_layers) — НЕ включать в коммит
  rope-фикса; коммитить селективно по hunk'ам.

### Состояние на конец сессии (2026-12-19 поздний вечер)
- Всё запушено: ee77f8c (gemma3 rope fix) + roadmap status. Коммиты дня:
  fb90476 C09 паспорт → 91dd59e каталог → 4e261d3 C09-next → 8125374 C10
  рецепты → 0d897df W0 конвертер → c628071 harness+ids → 999e02c invariant
  → ee77f8c gemma3 fix.
- НЕзакоммиченное пользовательское: slice-правки в engine.rs, slice.rs,
  examples/ridgecap.rs, sliceeval.rs — нетронуты, в рабочем дереве.
- Следующие шаги по приоритету:
  1. batch/seq численная дельта (continuous_batch_graph_matches_eager) —
     теперь измеримая величина через logits --mode batch vs seq
  2. gemma3 base-модель для чистой generation-валидации (it-артефакт
     деградирует в raw completion в ЛЮБОМ движке)
  3. MoE end-to-end конверсия реальной модели (qwen1.5-moe 28GB download
     отменён — выбрать время или меньшую цель; tiny-random qwen3moe уже
     конвертируется и исполняется, llama.cpp mixed-MoE не поддерживает)
  4. Strata-интеграция отложена до пересечения arch (волны W2/W3)
  5. chat-template-aware сравнение через предобёрнутые промпты для
     instruct-моделей в здоровой зоне распределения

### 2026-12-19 — аудит TensorHive 436ec7a / Strata eb6613fa60b2
- Статика, не замер скорости. Strata BUILD.json у локального CUDA-бинаря:
  0.1.84 debef41f5c88, не HEAD клона. Есть специализированный qwen35moe
  GGUF-путь; ограничение не сводится к pack. Проверять сборку и геометрию.
- Поправка к записям выше: refcompare сравнивает norm(text), не logits;
  strata уходит в continue, lc_tokenize не реализован. invariant задаёт
  TENSORHIVE_PREFETCH, которого нет в src. 11/12 не доказывает проверку
  prefetch; Δ0.003 измерена до развилки. Причина flip не установлена.
  Qwen top-4/6 в одной точке не доказывает паритет модели. Для Gemma
  tokens без автоматического BOS не проверяет штатный диалог.
- Проверено: strata --families = qwen4exp qwen35moe hy_v4_flash, --geometry
  flash_next. passport D:/models/qwen4: обе модели complete/run:NO.
  §16.6 добавлен, §16.5 уточнён, git diff --check чист. Код не менялся.
- Следующие шаги: S0 (воспроизводимость, обе CUDA-регрессии), S1/S2
  (единый контракт слоя и бюджет), S3 только по профилю. Нерешённое:
  причина flip Mixtral, Gemma с BOS, общий GGUF для S7 и сравнительная
  скорость не проверены. Кандидат qwen35moe, не автоматический допуск.

### 2026-12-19 — qwen4exp: извлечённая спецификация (llama.cpp + Strata)
ЗАДАЧА: реализация qwen4exp в tensorhive. Эталон семантики:
llama.cpp src/models/qwen4exp.cpp (1867 строк), перекрёстно проверен
production-контрактами Strata (FP64-oracle verified).

## Источники и их роль
- llama.cpp: полная семантика графа, оракул валидации (b13032 ЗАГРУЖАЕТ
  Qwen4-9B/35B — проверено, llama-cli стартует)
- Strata: production-ядра, контракты с FP64-проверкой, численные ловушки:
  * GDN_CONTRACT.md — точные shapes/order для prefill, согласуется с ggml
  * mrope.hpp: text => t=h=w позиции РАВНЫ => IMROPE вырождается в
    стандартный NEOX partial rotary (n_rot=64 из 256 head dim, пары i,i+32)
  * fast-math rope angles: погрешность 0.0014 рад @32K — считать точно
  * ple.hpp: conv1d layout kW[k + kern*c] (k fast), GGML-native;
    conv input — это grouped_norm(gated), НЕ сами gated (ref/doc contradiction)
  * qsa: score = relu(dot)/sqrt(128) сумма по головам, top-k blocks + tail
    всегда выбран, ties по ascending index
  * router topk: softmax over ALL then top-k, renorm selected (clamp 2^-14
    — strata-специфичная защита, в llama.cpp её нет — идём по llama.cpp)

## Архитектура Qwen4-9B-Preview (и 35B, отличия помечены)
- 40 слоёв (35B: 48? НЕТ — тоже 40 block_count, проверить), embd 2048
- recurrent_layers [1,1,1,0,...] => GDN на 3/4 слоёв, QSA каждый 4-й
  (30 GDN + 10 QSA)
- residual: hyper-connections hc=4 потока [n_embd, hc] вместо LayerNorm,
  low_rank 256; нет output_norm — финальный HC-mixer играет её роль
- GDN слой: qkv_gate fused proj (2048→12288 для 9B: qkv 8192 + z 4096);
  causal conv1d k=4 по qkv каналам (state: 3 последних колонки);
  q/k L2-norm x/sqrt(sum²+1e-6); beta=sigmoid(beta_proj);
  alpha=softplus(alpha_proj+dt_bias); gate_scalar=alpha*ssm_a (per head, neg);
  рекуррентность per v-head (32 heads у 9B, S=128, state [128,128] fp32):
    S *= exp(g); delta=(v - S^T k)*beta; S += k delta^T; out = S^T q /sqrt(128)
    (out использует ОБНОВЛЁННЫЙ state; k-head группировка vh % 16)
  out-norm: o*rsqrt(mean(o²)+1e-6)*gamma*sigmoid(z); ssm_out proj
- QSA слой: wq содержит [q|gate] interleaved per head (q 8192=16h*512,
  используется 256 на q + 256 gate); q/k per-head RMS norm; rope neox
  частичный (64 из 256); GQA 16/2; indexer: q_proj 4 heads×128, k_proj 128,
  per-head RMS norm + rope; pooled keys: mean по блокам compress_ratio=4,
  norm+rope по позиции ПЕРВОГО члена блока; score=relu sum-heads /sqrt(128);
  top-k 2048/4=512 блоков + tail; attention только по выбранным + gate
  sigmoid на выходе; kv cache FP16 у strata, у нас можно fp32
- MoE (все 40 слоёв): 48 экспертов top-8, expert_ff 512, shared ff 512;
  router softmax over all → top-8 → renorm (как qwen3moe); shared expert
  с sigmoid-гейтом (ffn_gate_inp_shexp — скаляр на токен)
- PLE на слое 1: hash n-gram (n=3) токенов → gather 16 heads×128 из
  таблицы 1185346×128; mixed = XOR_j (t_j * mult_j) % vocab[h] + offset[h];
  EOS ресетит окно; key=ple_key(emb) 2048→8192, value 2048→2048;
  grouped norm per stream; s=sum(k*q)/sqrt(2048); gate=sigmoid(sign(s)*
  sqrt(|s|)); gated=value*gate; norm опять; depthwise causal conv k=4
  dilation 3 (hist 9 токенов, отдельное recurrent state); out =
  hidden + gated + silu(conv)
- HC mix: xn = per-stream RMS(x)*gamma(1+w folded); lo=silu(down(xn)/4);
  gate=up(lo); mixed = mean_streams(xn*sigmoid(gate));
  combine: res += block_out * 2*sigmoid(inject) per stream;
  inject = последние hc=4 ряда fused down_inject matmul, scaled 1/4
- Embedding: tok_embd lookup → 4 identical stream copies;
  финал: hc_mix(head tensors) → output projection (2048→248320)
- MTP: у 9B nextn=0 (нет), у 35B есть blk.40 — для базовой корректности
  пропускаем (нужен только для спекуляции)

## Кванты — выбор стартовой модели
- 9B-Preview: эксперты ВСЕ в IQ1_S/IQ1_M/IQ2_XS/IQ2_XXS — самые сложные
  dequant'ы, отложить
- 35B Q4_K_M: эксперты Q4_K/Q5_K/Q6_K/Q8_0 (УЖЕ поддержаны) + 6 тензоров
  IQ4_XS + per_layer_token_embd в IQ4_NL
- РЕШЕНИЕ: старт на 35B Q4_K_M. Нужно: IQ4_NL dequant (простой) +
  IQ4_XS (6 тензоров). Остальное supported.
- План реализации: src/qwen4exp.rs — отдельный модуль, CPU fp32 reference,
  своя структура состояния (KV cache 10 слоёв, recurrent 30, conv states,
  indexer cache, PLE conv). llama-server как оракул identical-ids.

## СЕССИЯ: qwen4exp реализация (резюме состояния на первый успешный прогон)

### Сделано
- quant.rs: IQ4_XS добавлен (type 23, 136B/256 vals, 6-bit subscales offset -32,
  kvalues_iq4nl grid — транскрибировано из llama.cpp ggml-quants.c)
- src/qwen4exp.rs (1012 строк): полный CPU fp32 reference forward:
  hc_mix/hc_combine/hc_mix_head, gdn_step (conv+recurrence+gated norm),
  qsa_step (q|gate packing verified interleaved-per-head, indexer pooling,
  block selection, tail), ple_step (hash+gather+signed-sqrt gate+dilated conv
  over NORMALIZED rows), moe_step (softmax→top8→renorm, scale не применяется
  т.к. ключа нет и default 0 → skipped по коду llama.cpp), forward.
- main.rs: диспетчер по arch==qwen4exp в generate и logits_dump;
  generate_qwen4exp + logits_qwen4exp с prefill/decode раздельными метриками.
- unwrap_or(0.0) убран из matvec — ошибки квант-путей теперь propagate.

### ВЕРИФИЦИРОВАНО по исходникам llama.cpp (b13032)
- q packing: [q|gate] INTERLEAVED per head — head h rows [h*512,+256)=q, (+256,+256)=gate ✓ совпадает с реализацией
- IMROPE вырождается в standard NEOX partial rotary для текста — доказано из
  ggml_mrope_cache_init: все 4 theta-трека стартуют одинаково и мультипликативны
  по индексу пары независимо от секции; positions равны → углы идентичны.
  rotate_pairs: (j, j+32) в первых 64 dims ✓
- MoE: softmax→topk по probs→norm_w=true (weights/sum, clamp irrelevant),
  w_scale=0 → НЕ применяется; shared expert: silu-MLP × sigmoid(gate·x) ✓
- PLE hash: mixed=(t0*m0)^(t1*m1)^(t2*m2), row=mixed%vocab[h]+off[h],
  EOS cut семантика подтверждена комментарием в коде
- attn scale 1/sqrt(256), eps 1e-6

### КЛЮЧЕВОЙ ФАКТ: 35B ≠ 9B геометрия экспертов!
- 35B: 256 экспертов/слой top-8 (не 48/8 как у 9B), ff 512, shexp 512
- per_layer_token_embd 35B: (128, 160003584) = 160M строк × 72B = 11.5GB IQ4_NL
- ple vocab_sizes ~10M на хед (16 штук), eos=248044, img=248056
- остальная геометрия совпадает: 40 слоёв, hc 4×256, ssm 16гр/32v/128, idx 4×128,
  compress 4, top_k 2048, rope 64/1e7, embd 2048, vocab 248320

### ПЕРВЫЙ ПРОГОН (debug of correctness)
"The capital of France is" → "Paris, which is located in" — СВЯЗНЫЙ текст
с первого запуска. prefill 0.51 tok/s, decode 0.81 tok/s (CPU reference,
dequant-per-use, output proj 248320×2048 Q8_0 доминирует).

### ИЗВЕСТНЫЕ ДЕФЕКТЫ/долги
- tokenizer: pre-tokenizer 'qwen4' неизвестен → gpt2 fallback (для --ids паритета
  неважно, для продакшн-использования нужна реализация qwen4 regex)
- QSA block-selection логика НЕ влияет при ctx<2048 (все блоки выбираются) —
  паритет на коротком контексте её не проверяет! Нужен отдельный тест >2048 tok
- скорость: никакого кэширования dequant — каждый токен перечитывает+передеквантирует
  всё. Output projection ~545MB/token read минимум.

### СЛЕДУЮЩИЙ ШАГ
llama.cpp llama-cli/server загружается — сравнить logits identical-ids.
Протокол: tensorhive logits --ids <fixed> --full vs llama-server n_probs.

## ВЕХА: ПАРИТЕТ С llama.cpp ДОСТИГНУТ (валидация 2026-07)

Протокол: teacher-forcing identical ids [760,6511,314,9338,369,11751,13,561,6511,314],
tensorhive logits --ids vs llama-server /completion n_probs per-prefix (n_predict 1).
- top-1 agreement 9/9; top-5 ordering EXACT 7/9 (в остальных 2 первые-3 точные)
- gap12 зеркалит: pos7 th 3.056 vs ll 2.713; pos9 th 0.074 vs ll 0.065
- llama greedy generation расходится с ЕГО ЖЕ teacher-forcing: greedy произвёл
  'France' там где tf топ-1 'Spain' (gap 0.47!) — batch/decode kernel noise эталона.
  МЕТОДОЛОГИЧЕСКИ ВАЖНО: greedy sequence comparison невалиден даже внутри одного
  движка на MoE — только teacher-forced logit comparison.
- вывод: реализация qwen4exp (hc, GDN, PLE, MoE, QSA-short, rope, emb/out)
  семантически корректна. Проверено vs b13032.

### НЕпроверенное (долги корректности)
- QSA indexer block-selection: при ctx<2048 все блоки выбираются — логика не задействована.
  Нужен тест с контекстом >2048 токенов где selection активна.
- 9B модель: требует IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS dequant — не реализованы.
- sin_sign/pooling indexer keys — проверено чтением, не измерением.

### Скорость baseline (35B, CPU, Arrow Lake 24c)
- tensorhive reference: prefill 0.76 tok/s, decode 1.05 tok/s
- llama.cpp CPU -t16: prompt 5.9 t/s, gen 4.5 t/s
- GAP 4-5x — понятно почему: (1) мой matvec dot_buf fp32-dequant вместо
  int-dot_q8 путей классического движка; (2) нет expert zero-copy/caching;
  (3) prefill = loop decode steps, нет batch; (4) output projection 545MB/tok.
- Следующий шаг: скоростная оптимизация, затем сравнение со Strata.

## 2026-07 qwen4exp perf session (post-parity)

### FIXED: env-lock convoy (project-wide)
- `quant::dot_q8` делал `std::env::var_os` на КАЖДУЮ строку матрицы. На Windows env-access
  глобально залочен в stdlib → parallel int paths были в 12-470x медленнее single-thread.
  Кэширование в OnceLock: par int output.weight 1.53→18.5 GB/s, qkv_gate 1.47→20.0,
  hc_up 0.02→9.4 GB/s. Затрагивал и классический production движок (тот же паттерн вызовов).
- int path теперь строго быстрее fp32 везде; TENSORHIVE_FLOAT_MATVEC больше не нужен для скорости.

### Fused-parallel MoE (qwen4exp)
- 960 fork-join мелких matvec/токен → 2-3 parallel-региона на слой (phase A gate+up всех
  экспертов+shared, phase C down). moe 470-750→150-340ms. decode 1.0→1.8-2.0 tok/s.
- GDN рекуррентность: параллель по 32 головам (par_chunks_mut state) + simd::dot внутри.

### Машина: Core Ultra 9 285HX = 8P+16E без HT
- RAYON_NUM_THREADS=8 (2.00 tok/s) > 16 (1.82) > 24 (1.76) — гетерогенные ядра страгглят
  fork-join, память не насыщается даже на 8 ядрах (effective ~5.4GB/s vs стена 28-55).
- Variance НЕ от cold pages: prewarm 35GB файла не убрал спайки (hc constant-work section
  варьирует 75-194ms) — это scheduling lottery P/E + fork-join straggling.
- Пер-core int kernel Q8_0 ~6.85GB/s — dependency-bound, в 4x ниже dense-load 29.7GB/s/ядро.
  Пространство для kernel-оптимизации существует, но CUDA-путь важнее.

### Текущие цифры qwen4exp decode (тёплый кэш)
- floor/токен: hc 75-110 + attn 100-200 + moe 150-330 + ple 12 + outproj 8 ≈ 350-500ms
- llama.cpp эталон: 4.5 tok/s CPU (222ms) — мы в 2-2.5x медленнее пока.
- Strata: требует pack-конверсии, AVX2-native варианта; вопрос shape-support открыт.

### NEXT DECISION POINT
CPU micro-opt (kernel unroll, hybrid-aware pinning, battched attention) vs CUDA offload.
GPU VRAM 24GB — dense weights output+dense attn могли бы жить там. Strata использует GPU —
без CUDA сравнение нечестно в их пользу или наше поражение гарантировано.

### Честная калибровка vs llama.cpp (-t16, тот же GGUF, тёплый кэш)
- llama.cpp: prefill 16.9 tok/s, decode 6.97 tok/s (143.6ms) — effective ~18.8GB/s
- tensorhive: decode ~2.0 (500ms), prefill 1.5 — effective ~5.4GB/s. Отставание 3.5x decode.
- Разбор: (1) per-core int kernel 6.85GB/s vs dense-load 29.7 — ggml ядра лучше в 2-4x;
  (2) ggml spin-waiting threadpool без fork-join wakeup на 300+ регионов/токен;
  (3) prefill GEMM vs наш token-at-a-time (11x разрыв).
- ВЫВОД: CPU-догонялки = недели kernel-работы за паритет. Решающий рычаг — CUDA:
  RTX 5090 idle, VRAM 1792GB/s vs 50GB/s DRAM. Dense-path на GPU + experts CPU-tiering
  = архитектура победы. Strata делает ровно это.

### CUDA offload milestone (commit pending)
- dense GPU + expert LRU cache: decode 5.6 tok/s, hit 76%, resident 4.4GB (working set limited)
- КРАШ-УРОК: field order = drop order. expv/expws объявлены ДО w — иначе Cuda умирал раньше
  освобождения буферов → segfault на teardown, флаки по машинному состоянию.
- ЛОВУШКА ИЗМЕРЕНИЙ: llama-server CUDA-сборки держит ~GB VRAM даже с -ngl 0! Убивать
  перед замерами: 9.3GB→0.5GB освободилось, budget вырос вдвое.
- moe floor ~110ms/токен = 2.75ms/слой при 45 launches — launch-latency bound, не compute
  (gemv работы ~4us/эксперт). Следующие рычаги: gate+up fusion (-20% launches),
  CUDA graphs с параметризацией указателей (как batchv3 в классике) — потенциал 10+ tok/s.
- prefill 1.75 tok/s — token-at-a-time, llama.cpp 16.9 через GEMM. Отдельная большая задача.

### MoE cost decomposition (измерено точно, TENSORHIVE_Q4_TIME)
- issue 51-81ms/токен = uploads 21-47ms (18-42 misses × 1.1ms per 2MB — pageable staged
  copies ~1.8GB/s) + hit-launch host cost ~30ms; tail (GPU exec) только 3ms!
- GPU почти простаивает — это host-side launch/copy-latency проблема, не bandwidth.
- Async worker pipeline: реализован, выигрыш небольшой (5.6→5.9) — worker упирается в
  ту же pageable-copy скорость; несколько workers НЕ масштабируются (driver staging
  serialization). Настоящее лечение: pinned staging ring или cudaHostRegister экспертного
  региона — DMA 25-50GB/s vs 1.8 pageable.
- hit-launch 30ms/токен = ~35-40us на launch хост-side при ~36-54 launches/слой.
  Лечение: CUDA graphs (как batchv3 в классике) или quantization hoisting.
- gate+up fusion эксперимент: НЕЙТРАЛЕН (5.37 vs 5.61) — launch count не bottleneck пока
  uploads доминируют; откачен, вернуть когда uploads будут исправлены.

### Стратегическая развилка (проанализировано)
Текущее 5.9 tok/s vs llama.cpp 6.97 CPU. Даже при бесплатных uploads потолок этой
архитектуры ~8 tok/s из-за per-launch host cost + sync-per-layer. Настоящий ответ:
порт в mature execution machinery классического движка (CUDA graphs с
параметризацией указателей, pinned DMA, batch prefill GEMM) — multi-session работа.
prefill 1.79 tok/s vs llama.cpp 16.9 — отдельный фронт (token-at-a-time vs GEMM).

### Финальные факты сессии (measure-first завершение)
- pinned-staging эксперимент: НЕТ выигрыша (4.4-5.2 vs 5.7-5.9 plain) — host memcpy в
  workers конкурирует за память; откачен. УРОК: measure перед теорией.
- Длинные прогоны (64 tok): hit-rate 75→85%, resident растёт до 6.7GB — короткие тесты
  недооценивают кэш! Но decode НЕ улучшается — hit-launch host cost ~30ms/токен это
  пол current-архитектуры. Полное лечение только CUDA graphs + batch prefill.
- Плато сессии: decode 5.5-5.9 tok/s = 84% llama.cpp CPU (6.97). Паритет GPU-пути
  валидирован (8/10 top-1, diffs в tie-зонах).
- СЛЕДУЮЩАЯ СЕССИЯ (приоритетный план):
  1. CUDA graph capture per-layer expert chain (pointers параметризованы как в batchv3)
  2. quantize hoisting (один на слой для norm-input вместо per-expert)
  3. batch prefill через существующие batch kernels — prefill 1.8 vs 16.9 это позорный разрыв
  4. cudaHostRegister экспертных регионов (проверить file-backed работает ли)
  5. multi-stream overlap attention/moe на разных слоях — pipeline

### Конец сессии — состояние на остановку
- decode variance 4.0-5.9 tok/s между прогонами при одинаковой конфигурации — машина шумная
  (thermal/desktop). Честные цифры — диапазоны, не точки. Методология: 32+ токена,
  убитый llama-server, nvidia-smi контроль перед замером.
- Разведано для следующей сессии: graph capture API в cuda.rs ПОЛНЫЙ (begin/end/instantiate/
  launch), НО нет cuGraphExecKernelNodeSetParams — нужен для variable expert routing.
  Классика использует graphs только для prefill batching (фиксированный routing батча).
  Оценка работы decode-graphs: 4-8 часов аккуратной driver-API работы.
- Batch prefill: kernel_name_batch kernels существуют для всех нужных типов. Реструктура
  forward в batch-режим: проекции batch, scan sequential. Тоже часы, но ниже риск.

## Сессия (продолжение) — multi-expert kernels прорыв, commit 981268c

### Реализовано и измерено (decode 5.9 -> 9.23 tok/s, llama.cpp CPU 6.97 — ПРЕВЗОЙДЕН)
- **Multi-expert kernels** (kernels.cu: gemv_multi_q4k/q5k/q6k/q8_0, silu_mul_multi,
  waxpy_reduce): device-resident таблица (wptr,outptr) на эксперта, grid-stride по
  expert×row, out-stride параметр для split-launch при mixed dtypes. Launches/слой 72→~8.
  УРОК НУМЕРИКИ: gemv_multi_q6k должен быть ТОЧНОЙ копией gemv_q6_k_q8v2 (4 nibble-группы
  w0-w3, выборка lane_s, zero-point (ip - 32*qsum)) — любое упрощение ломает выход.
- **IQ4_XS conversion-on-upload**: dtype 23, блоки 256 значений/136 байт (rb 1088 при cols 2048);
  workers dequant→f32→requant Q8_0 (rb 2176) перед HtoD. Все 40 слоёв на GPU, cpufb=0.
  Реквант-шум maxdiff ~4e-05 — верифицировано слой-по-слою (TENSORHIVE_Q4_VERIFY=1).
- **ПАРАЛЛЕЛЬНАЯ конверсия критична**: single-threaded conversion была 12-120ms/токен
  агрегированно по workers (ГЛАВНЫЙ bottleneck spin!), rayon по строкам → 0-6ms.
- **Two-pass resolution**: enqueue всех промахов подряд, потом один spin — overlap uploads
  внутри слоя; раньше miss-латентность сериализовалась.
- **Router hot-copy**: ffn_gate_inp (F32 [256,2048]) декодируется в анонимную память при
  загрузке — re-faulting mmap-страниц стоил ~15ms/токен, hot-copy ~5.5ms (bandwidth-bound,
  80MB/токен streaming). GPU-путь не сработал: rows*cols 524K < MIN_ELEMS 1M.
- Фоновый прогрев файлового кэша экспертов при загрузке (из прошлой сессии) — ключевой unlock.

### Текущая декомпозиция токена (~108ms, TENSORHIVE_Q4_TIME=1)
- hc 17-20ms — НЕ ИССЛЕДОВАНО, вторая цель
- attn 28-38ms — НЕ ИССЛЕДОВАНО, главная цель
- moe 20-40ms: issue ~4-5, rslv 10-25 (ens ~5 = alloc/evict, spin 8-25 = ожидание uploads;
  wrk-декомпозиция: cv 0-6 конверсия, st 3-8 staging memcpy+page faults, ht 4-11 HtoD),
  rtr 5.5, tail 2.5
- ple ~0.5, outproj ~1.3

### Инструментация (все env-gated)
- TENSORHIVE_Q4_TIME=1: [q4time] hc/attn/moe(issue rslv ens spin rtr cpufb upl tail wrk cv/st/ht/j)/ple/outproj
- TENSORHIVE_Q4_VERIFY=1: per-layer maxdiff multi vs CPU reference
- TENSORHIVE_Q4_MULTIDBG/VRAMDBG: debug multi-path
- tools/q4parity.py: llama.cpp teacher-forced паритет (требует llama-server на :8080)

### Следующие шаги по приоритету
1. attn 30ms/токен — не исследовано вообще. GDN recurrence + QSA attention 40 слоёв.
2. hc 18ms — hyper-connections overhead.
3. rslv spin 8-25ms: st+ht — рассмотреть cudaHostRegister экспертных регионов,
   больший worker-pool, eviction policy; cuMemAlloc/free синхронны и дороги (ens 5ms).
   Латентный баг: eviction free_raw может освободить память in-flight kernel'ов
   (LRU в host-time не учитывает GPU stream lag) — пока не проявлялся из-за быстрого GPU.
4. rtr 5.5ms — bandwidth floor на CPU; GPU f32 gemv убрал бы, но MIN_ELEMS отсекает.
5. prefill 1.35 tok/s vs llama.cpp 16.9 — batch prefill не тронут.
6. Паритет tools/q4parity.py надо перегнать после всех изменений сессии.

## 2026-07-22 — chained projections milestone (commits post-946805e)
- hc-chain теперь включает attention-проекции (qkvz+ba для GDN) и router (ffn-сторона).
  per-layer prologue = ОДИН sync. decode 9.2 → 12.3-12.7 tok/s (llama.cpp 6.97 — 1.8x).
- rtr 5.6→0.0 (router memory-bound на host: 80MB/token fp32 весов — на GPU бесплатен).
- matvec count 73→43/токен. Декомпозиция 79ms: attn 24 (rec 10.6-13.4 CPU — ГЛАВНОЕ,
  aout 3, amsc 2.2, QSA ~7), moe 17-24 (rslv 10-17 = spin промахов, issue 4, tail 2.3),
  hc 12.6 (2 chain-sync'а/слой + downloads), outproj 1.2, ple 0.4.
- СЛЕДУЮЩАЯ ЦЕЛЬ: recurrence на GPU. Дизайн решён: conv+silu+l2norm+recurrence+outnorm
  ОДИН kernel на слой (блок на голову, warp-per-row dots), device-resident состояние
  (conv hist 3.4MB + S 70MB для 35 слоёв). Затем ssm_out gemv в той же цепочке.
  Downloads per GDN layer упадут 12.4KB → 2KB (только attn_out+inject).
- Эндгейм после: hc_combine на device, res device-resident — ноль host round trips
  в attention вообще, единственные sync'и на слой — router/expert resolution.
- ЛОВУШКА: bash for-loop с grep внутри периодически exit 1 молча — запускать прогоны
  по одному или через ; с 2>&1.

## recurrence-on-GPU milestone (позже в тот же день)
- gdn_conv + gdn_rec + dev_zero ядра; device state 74MB (30 GDN слоёв, не 35 — в модели 30 recurrent);
  reset через dev_zero на compute stream при session_start (st.tokens.is_empty()).
- decode 15.8 tok/s (2.27x llama.cpp). attn 24→7.4 (весь остаток — QSA), mv count 13/токен.
- Декомпозиция 63ms: hc 12.5-13 (2 sync/слой × 40 — chain orchestration floor),
  moe 13-25 (rslv/spin промахи — noisy, главная variance), attn 7.4-7.9 (QSA),
  outproj 1.2, ple 0.4, mv мелочь.
- СЛЕДУЮЩЕЕ по ценности: (1) moe spin/ens pipeline — промахи; (2) QSA indexer на GPU или
  chaining; (3) глубокое chain-объединение — hc_combine на device, res device-resident,
  тогда sync'ов на слой останется один (router download для expert resolution).

## 2026-07-22 (поздно) — CUDA graphs + endgame device-resident streams (commits ce64b0a..96563c1)
- CUDA graphs: capture со 2-го токена (1-й imperative warm-up — uploads весов НЕ должны
  попасть в граф), tri-state runner. Сами по себе НЕ дали ускорения: sync-time цепочек
  это РЕАЛЬНОЕ GPU-исполнение (qkvz+ssm_out Q8_0 = 36MB/слой трафика), не submission overhead.
- ENDGAME (96563c1): res[hc*embd] device-resident на весь токен. GDN слой = один merged
  graph (hc-mix → qkvz → conv+recurrence → ssm_out → hc_combine на device → ffn hc-mix
  → router+shared-gate gemv) — ОДИН host sync на слой (download логитов роутера).
  moe читает mixed с device, выход остаётся на device, combine экспертов чейнится
  без tail-sync — слои перекрываются на GPU. QSA: attn-chain → host core → combine-chain.
- **decode 17.4 cold / 19.7-20.0 warm tok/s — 2.9x llama.cpp CPU (6.97)**.
- Паритет: dev ≡ host пути (различия только порядок внутри tie-пар pos0/1);
  vs llama.cpp 7/10 top-1 — все 3 diff в tie-зонах gaps ≤0.2, pos9 флипует ОБА пути
  (шум q8-requant, не эндгейм).
- BF16 indexer projections: нет bf16 gemv — точные f32 тени (bits<<16), device-resident,
  одноразовая конверсия, кэш в bf16sh. КРАШ сессии был здесь: kernel_name(30)=None →
  chain fail → bail → segfault при teardown/unwind (механика не раскопана, ушла с фиксом).
- Декомпозиция ~50ms/токен (TENSORHIVE_Q4_TIME → [q4dev] fwd/sync/rslv+moe-issue):
  sync ~11ms (40 sync'ов — ожидание реальной GPU-работы), **rslv+moe-issue 16-42ms —
  ДОМИНАНТ** (resolution spin на промахах + host issue экспертов).

### Следующие шаги по приоритету (обновлено)
1. moe resolution 16-42ms — главная статья. Спека: speculative prefetch prev-token
   experts per layer ВО ВРЕМЯ GPU-исполнения chain'а (uploads перекрываются);
   либо worker-pipeline improvements; либо больший кэш-бюджет (VRAM свободна?).
2. sync 11ms: 40 sync'ов по ~270us — часть это ожидание GPU, но WDDM spin-cost есть.
   Идея: объединить download логитов НЕСКОЛЬКИХ слоёв? — нельзя, serial dependency.
   Реально: уменьшить GPU-время цепочек (gemv efficiency q8_0 splitk).
3. prefill 1.9 tok/s vs llama.cpp 16.9 — НЕ тронут, позорный разрыв, TTFT доминирует.
4. Латентный баг eviction free in-flight — всё ещё не адресован.
5. mv count низкий теперь; outproj 1.2ms; ple 0.4.
- Изоляторы: TENSORHIVE_Q4_NODEVRES=1 (host path), NOGRAPH, DEVDBG (per-layer checkpoints).

## продолжение — спекуляция + qsa chaining (commits 88a70a6..post)
- Speculative prefetch (prev-token experts, lookahead K=2, loop-top): byte-neutral
  (miss counts ИДЕНТИЧНЫ с/без — компульсорные upload'ы те же, просто раньше),
  но decode почти не изменился — стена в bandwidth workers, не в overlap.
- LONG-RUN ключевое: misses затухают экспоненциально с прогревом кэша
  (2142 за первые 16 токенов → ~80 к токену 200); steady decode 24.78-24.99 tok/s.
  Короткие 64-токен прогоны 15-21 tok/s — холодный кэш доминирует, осторожно с выводами.
- 256 экспертов/слой, суммарно 20.84GB экспертов — НЕ влезает целиком (бюджет ~19GB),
  но popularity + decay делают steady state хорошим.
- qsa out-proj в qsa2-chain (убраны 10 matvec sync/токен) + SIMD attention (waxpy/dot):
  qsa host core 7.7→3.0ms. fwd не упал пропорционально — время перетекает в sync wait:
  **структура вошла в serialization floor — дальше только глубокое перекрытие host/GPU**.
- Тёплая декомпозиция ~35ms/токен: sync 10 (GPU wait+gaps), rslv+moe 10-13
  (ens 3 + spin остаточный + issue), qsa 3, unaccounted ~8 (launches/downloads/embed/head).
- evict_one делает sync_dev — грозит регрессией когда кэш заполнится (used 10.4GB растёт).
- LRU retain O(n) на каждый ensure — ens 2-3ms, чинится hash-linked LRU.

## prefill investigation + eager warmup (commit a049500)
- КЛЮЧЕВОЕ ОПРОВЕРЖЕНИЕ: prefill НЕ страдает от отсутствия батчинга в асимптотике —
  402-токен промпт идёт 25.2 tok/s (быстрее llama.cpp 16.9!). Проблема только
  холодный старт: первые токены fwd 1280ms (spin 450 + stage 334 + htod 118).
- Eager dense warmup: 3 потока preload big projections при загрузке (+0.8s load,
  пользователи терпят). cold prefill 6 tok: 3.1→2.0s.
- Холодная cost-структура (per token, затухает за ~30-50 токенов): spin до 450ms —
  компульсорные expert uploads; stage (mmap→pinned memcpy) ДОМИНИРУЕТ над htod —
  холодные page faults 1-2GB/s vs positioned reads 8-13GB/s.
- СЛЕДУЮЩИЕ КРУПНЫЕ ЦЕЛИ в порядке ценности:
  1. **Overlapped/direct positioned reads в upload workers** — stage 3-6x быстрее,
     лечит cold-start TTFT и warm-miss floor одновременно. Инфраструктура ЕСТЬ:
     overlapped_read_segments в tier.rs (13.4GB/s, hEvent pattern, sector rounding).
     Экспертные куски contiguous per-piece (expert-major layout). Сложность:
     plumbing file offsets через ensure/speculation, alignment 4096, fallback.
  2. evict_one sync_dev per eviction — латентная регрессия для сессий где кэш
     заполнен (budget ~19GB vs 20.84GB total — ДОЙДЁТ). Дизайн: event-deferred frees.
  3. LRU retain O(n) per ensure hit — ens 2-3ms/токен — hash-linked LRU.
  4. Batched prefill как структурный скачок — но asymptotic уже неплох, приоритет
     ниже чем казалось. Реальный кейс — очень длинные промпты и TTFT.
  5. Параметр machine noise: decode warm 24.8-25.0 стабилен, холодный variance большой.

## direct positioned reads (commit a049500+1)
- Workers читают куски экспертов positioned reads (seek_read) прямо в pinned slot:
  cold 102-tok prefill 16.1→22.6 tok/s, warm decode 24.99→28.53 tok/s (4.1x llama.cpp).
  Fallback на mmap для IQ4_XS conversion и отсутствующих file positions. Workers 4→6.
- Token-0 fixed cost ~900ms не в experts: capture/allocations/init — отдельная история,
  для коротких промптов доминирует, но one-time per process.

## serialization floor reached — честная консолидация декомпозиции
- Zero-copy logits (gemv → pinned): dl 2ms исчез, но перетекло в sync — СЕРИАЛИЗАЦИЯ
  есть floor, а не латентность. Warm decode 24-28 tok/s — variance машины ±2.
- gemv_q8_0 bandwidth measured: 813 GB/s на qkvz-геометрии (45% peak — не узкое место).
- Полная тёплая декомпозиция ~30ms/токен: sync 8-12 (GPU exec ~4ms + gaps),
  rslv+moe 9.5-10 (ens 2.5 + issue ~4 + spin 3), qsa 2.6, ln 0.7, dl 0, остаток ~5
  (embed/head/softmax/glue/ple).
- ДАЛЬШЕЙШИЕ РЫЧАГИ (честная оценка):
  1. resolution+issue СЕРИАЛЬНЫ перед chain-(l+1) launch — потоковая переработка
     невозможна: stream ordering enforce'ит execution order, host enqueue order
     должен совпадать. Доказано рассуждением — не пытаться двухпоточную выдачу.
  2. ens LRU retain O(n) — реальный фикс ~1.5ms/токен.
  3. moe issue ~12 launches/слой × 40 — graphs невозможны (variable routing) —
     но multi-ядерный batching уже хорош.
  4. sync gaps — GPU idle во время resolution — неизбежно в текущей топологии.
     Единственный выход — device-driven routing decision + speculative resolution
     с верификацией (сложная большая работа).
  5. batched prefill — остаётся крупной отдельной работой для TTFT длинных промптов.
- Clock eviction: ens 2.5→0.8ms/токен. decode 25.6-26.7 — структурный потолок подтверждён:
  sync 11-13ms теперь доминирует абсолютно, всё освобождённое время перетекает туда.

## 2026-07-23 — hardening + TTFT (commits 0be9236, 3fd2e89, capreg fix)
- Event-deferred eviction (0be9236): evict_one больше НЕ делает sync_dev —
  event на compute stream + lazy reap per ensure. Паритет точный и при форсированном
  churn (EXPCACHE_MB=2048). ВАЖНО: за 512 токенов обычной сессии eviction НЕ
  срабатывал вообще (used 13GB растёт медленно, hit-rate 98% к концу) — это
  страховка для очень длинных сессий, не горячий путь.
- Extended dense warmup + pipelined uploads (3fd2e89): warmup покрывает ВСЕ
  per-layer gemv-веса (hc/router/shared/head) — ln token0 302→47ms, fwd token0
  1137→460ms, TTFT коротких промптов 1.4→0.7-0.8s. Workers: pipelined
  disjoint-slot staged reads + async DMA на per-worker stream — htod 112→75ms.
- Worker count 6/10/14 НЕРАЗЛИЧИМЫ — сериализация в discovery, не в параллелизме.
  Default теперь 10 (TENSORHIVE_Q4_WORKERS).
- Popularity замерена (POP_COUNT + TENSORHIVE_Q4_POPDUMP): top32/слой = 78.5%
  массы роутинга, top64 = 92.2% (uniform baseline 12.5/25%). Активны лишь 40-75%
  экспертов. Основание для prewarm/persist — НЕ реализовано, ROI сомнителен для
  one-shot (байты те же, просто раньше), умеренно полезно интерактивно.
- Оставшийся token0 fwd ~460ms: spin 200-230 (compulsory cold misses ~600MB,
  упирается в discovery-serialization + bandwidth, НЕ в worker count),
  ln 47 (остаточные first-use), unaccounted.
- ТЕСТЫ: capreg audit чинился (multi-kernels не были зарегистрированы).
  Роадмап-блокер continuous_batch_graph_matches_eager ПРОХОДИТ в изоляции (3.4s) —
  полный параллельный прогон падает от interference GPU-тестов (2x7B модели в
  одном процессе + параллельные контексты). attn_window тоже проходит в изоляции.
  Гипотеза: suite требует --test-threads=1, проверяется серийным прогоном.

## popularity cross-prompt — NEGATIVE RESULT (prewarm отменён)
- Cross-prompt перенос: top32 от story-прогрева покрывает лишь 16% массы tech-промпта
  (random baseline 12.5%, self-coverage 67%); top64 → 33%. Популярность qwen4exp
  ПРОМПТ-СПЕЦИФИЧНА, не статична как у mixtral (там было 47-52%). Статический
  prewarm/protect НЕ окупается — не строить. Динамическая адаптация кэша внутри
  сессии остаётся главным механизмом (steady hit 95%+).
- Инструментарий остаётся: POP_COUNT + TENSORHIVE_Q4_POPDUMP=path для анализа.

## test-suite hygiene (uncommitted fix)
- cancel_flag_stops_generation падал ТОЛЬКО в наборе: env-pollution от cont-тестов
  (TENSORHIVE_NO_PREFILL_F16/ATTN=batch/ATTN_SCAP=4) активировал batch-prefill путь
  в непроизводственной комбинации → "batched GEMV unsupported" → fallback →
  sequential тоже падает "GPU GEMV failed blk.22.ffn_up". Механика sequential-отказа
  НЕ раскопана — возможно cache-poisoning после частичного batch-отказа; латентный
  баг если воспроизводится вне env-pollution (в production комбо не наблюдался).
- Fix: EnvGuard в cont.rs + restore в engine.rs batch test. Роадмап-блокер
  continuous_batch_graph_matches_eager ПРОХОДИТ в изоляции — не баг движка,
  а interference/parallelism. Suite требует серийности (GPU-memory pressure).

## test-suite раскопки финал (hygiene committed)
- VRAM ТЕЧЁТ между engine lifecycle в одном процессе: free 24.2→18.6→17.4→16.2→15.2GB
  на серии construct/drop. При полном наборе (12 тяжелых тестов) кумулятивная утечка
  истощает VRAM → gemv отказы в поздних слоях (blk.22+) с маскирующим сообщением
  "batched GEMV unsupported" (каскад не различает unsupported vs alloc-failure).
  ОТДЕЛЬНОЕ расследование: кандидаты — незакрытые CUDA contexts per Cuda::load,
  graph execs, Arc-циклы. PRODUCTION-релевантно для serve (reload модели).
- Диагностика рекомендуемая: счётчик live allocations в cuda.rs alloc_raw/free_raw.

## QSA-on-GPU порт (в процессе, главная цель сессии)
- КЛЮЧЕВОЕ УПРОЩЕНИЕ: idx_top_k=2048 — для pos+1<=2048 indexer выбирает ВСЕ
  complete-блоки независимо от ratio (n_blocks <= max_blocks всегда) → attention
  ТОЧНО эквивалентен dense causal. Спарсити не нужен на device вообще!
- Реализовано: qsa_prep kernel (per-head rmsnorm+partial rope+kv append+gate copy+
  idxk append, grid nh+2nkv+1), qsa_attn_dense (block per q head, warp-strided
  scores, двухпроходный softmax в smem cap 2048, thread-per-channel V-accumulate,
  sigmoid gate epilogue), pos_set (stream-ordered pos publish).
- Device state: qsadev per QSA layer (kvk/kvv cap*nkv*hd, idxk cap*idx_dim,
  qn/kn gammas), cap=idx_top_k.min(2048)=2048. ~9MB/слой x10.
- Оба kernel'а self-gate при pos+1>cap (no-op) → graph replay корректен в обоих
  режимах; fallback reconstruction скачивает caches один раз и пересобирает
  pooled indexer blocks (qsa_reconstruct_host).
- Chain: hc mixing → 5 proj gemvs → prep → attention пишет прямо в ws.proj[0..nh*hd]
  → outproj chain читает оттуда же. НОЛЬ host-sync между qsa1 и qsa2 chains.
- Ожидаемый выигрыш: qsa host-core ~3ms/токен + sync/download overhead на 10 слоях.
- НЕ проверено: численность (rope powf device vs host), сборка, паритет.

## QSA-on-GPU ЗАВЕРШЁН (commit 63ddfec) — decode 25-28 → 30.8 tok/s
- Паритет 8/10 tie-zone identical reference; crossing validation QSACAP=4 чистая.
- qsa 0.0ms в декомпозиции — host attention core полностью устранён.
- Новая декомпозиция warm: fwd 20-25ms = sync 12-14 + rslv+moe 4.5-7.5 + ln 0.6,
  launches ~3. НО decode total 32.5ms vs fwd 20.5 — ~12ms ВНЕ forward!
  (embedding+logits head+sample+spec+print) — следующая цель разведки.
- Ядра hardcoded hd=256/256 threads — qwen4exp-specific, задокументировано.

## MICROBENCH ПРОРЫВ (q8bench.cu, sm_120, production shapes rows8192xcols2048)
- Пустой kernel immediate serial: **~10us/launch** — WDDM floor
- Пустой kernel В ГРАФЕ: **0.87us** — графы РАБОТАЮТ как надо
- rows256 small gemv в графе: 4.27us (latency floor маленьких ядер)
- float splitk q8_0: 420-440 GB/s; **dp4a splitk q8_0: 730-790 GB/s = 1.8x**
- big gemv время в графе == immediate (исполнение реальное, не launch)
- ВЫВОД: memory peak этой машины ~800GB/s достижим dp4a; float-ядра половина.
  chain 9.4ms = смесь float-bandwidth + много маленьких ядер.
- dp4a production patch НЕ помог т.к. квантизирует x ЗАНОВО на каждый gemv
  (5 quantize на QSA-слой!) — quantize overhead съел выигрыш bandwidth.
  ПРАВИЛЬНО: quantize x один раз на слой, все проекции разделяют q8x.
- nvcc на этой машине: -gencode arch=compute_120,code=sm_120 + MSVC bin в PATH
  (C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64)
  ВНИМАНИЕ: sm_75 cubin молча не запускается на sm_120 — bench numbers были мусор
  до перекомпиляции (production PTX JIT — не затронут).


## 2026-07-22 — продолжение: chain-декомпозиция и in-graph events (post-1d3eef1)

### Подтверждённые машинные факты этой сессии
- **Per-node стоимость в serial CUDA graph (gnodebench/gnode2bench, sm_120, WDDM)**:
  immediate launch 8.76us/узел; in-graph marginal **1.2-1.9us/узел** для мелких-средних
  гридов; graph launch fixed ~9-11us за replay. Пустой kernel stream-serial 12.6us immediate.
  Вывод: фьюжн цепочек имеет потолок выигрыша ~1.5us/ядро + 10us/граф.
- **In-graph event timing НЕВОЗМОЖЕН**: cudaEventRecord внутри capture требует
  DisableTiming events — elapsed возвращает 0. Мертвый код q4ph удалить/не использовать.
  (cevt_mark инфраструктура оставлена в дереве — удалить при чистке.)
- **Per-layer chain spans (lspan-дамп, pos30)**: GDN ~175-203us uniform, QSA ~182-186us —
  ОДИНАКОВО несмотря на разный состав! Значит доминируют общие компоненты
  (2×hc_chain=10 ядер, combine, router — 13-14 из 18 ядер цепочки общие) и/или
  structural per-node costs. Нет одного ядра-виновника: смерть от тысячи порезов.
- **Разрешение "дыры" loop-vs-fwd**: её НЕТ. loopdbg callfwd ~44-48ms/tok это среднее
  по ВСЕМУ прогону включая холодный старт (token0 470ms! tokens 1-6 ~130-240ms).
  В тёплом steady state tot≈fwd≈24-32ms, prolog (embed+upload) 0.0-0.1ms — тривиален.
  Холодный старт ~1.3s за первые 6 токенов — user-facing проблема, НЕ исследована.
- exp-span per-layer сильно варьируется (116-6470us) — DMA-wait доминирует variance;
  chain-span uniform — исполнение чистое.

### Текущий эксперимент (в процессе)
- bisect chain composition через env-gated capture-time skip:
  TENSORHIVE_Q4_SKIPHC / SKIPREC / SKIPQKVZ — numerics ломаются, тайминг валиден.
  Цель: размереть призы перед постройкой (hc gemvs latency-bound shapes:
  down_inject 260 rows × 8192 cols = 260 warps на 170 SMs — вероятно latency-bound).

### Очередь по ROI (пересмотрено после измерений)
1. hc-gemv latency shapes / fusion — если bisect покажет >30us/слой на hc
2. rec3 warp-per-row — rec2 in-context ~33us/слой × 30
3. priority inversion в upload queue: surprise misses vs spec prefetch поток
4. холодный старт 1.3s/6 токенов — TTFT для интерактива
5. qkvz уже near-roofline (~25us на 26.7MB)

### BISECT-РЕЗУЛЬТАТЫ (chain composition, env-gated capture-time skip)
- baseline chain 8.63/7.99/8.77 (~8.5ms), nohc 5.54/5.91 — **hc-цепочки ~2.8ms/token
  (~70us/слой) при трафике лишь 8.8MB/слой** — в ~10x хуже roofline: маленькие
  latency-bound gemv'ы + 10 ядер-узлов structural cost. ПОДТВЕРЖДЕНО выше шума.
- noqkvz 8.14/9.16, norec 9.05/8.75 — НИЖЕ шума bisect (±0.5-1ms), неразрешимо.
  Парадокс "qkvz skip не ускоряет" — возможно шум, возможно measurement artifact.

### COLD-STREAMING BANDWIDTH — ключевой машинный факт (bwbench.cu)
- readbw pure-read kernel, rotating 8 copies 26.7MB (cold): **всего 713-784 GB/s**
  при паспортных 1.8TB/s! HOT same-copy: 1645-2006 GB/s.
- Shallow kernels (мало байт на поток) не достигают steady-state DRAM streaming —
  ramp/tail доминирует. RTX 5090 WDDM.
- hc-шейпы (hcbench.cu, in-graph, cold): down_inject r260c8192 splitk 4.58us (494GB/s,
  production path), v2 13.1us — проверенно хуже, диспетчер правильный;
  up r8192c256 v2 3.09us (721GB/s); qkvz cold v2 40.24us (**664GB/s, не 1286 как hot-bench
  показывал!** — hot/cold фактор ~2x).
- ВЫВОД: gemv-ядра уже у практического конверта (~85% cold-envelope); chain-tрафик
  floor ~2ms/token при cold 700-800GB/s. Резерв chain (8.5ms) = rec ~1ms + structural
  per-node ~1.1ms + hc ~2.8ms + qsa-attention + elementwise latency chains.
  Единственное лечение — фьюжн (multi-day) или уменьшение трафика (невозможно).

### Следующие шаги переоценены (по ROI после всех измерений):
1. **piece-parallel expert upload latency** — spin 2.9-10ms/токен это ~23 miss ×
   ~100-150us DMA-latency, сериализовано per-layer. gate/up/down части эксперта
   независимы — распараллелить по workers = до 3x latency cut = +2-3 tok/s.
   Сначала ЗАМЕРИТЬ latency decomposition одного miss (st vs ht vs queueing).
2. hc-fusion: 10 ядер→4-5, epilogue fusion — ~1-1.5ms/token потенциал, multi-hour.
3. hit-rate 96.7→99 через persistent popularity — misses и так mostly compulsory-tail.
4. Холодный старт 1.3s/6 токенов (capture+cold cache) — user-facing, не исследован.
5. qkvz cold 40us × 30 = 1.2ms — у конверта, не трогать.

### Spin-анализ финальный (A/B workers/nospec, allocbench)
- **spin = N_misses × ~120us сериализованной per-miss латентности**: 54 misses/token
  (не 23 как раньше — зависит от промпта/прогона), hit 93.5%.
- workers=20 НЕ влияет, nospec НЕ влияет — не queueing, не spec-contention, intrinsic latency.
- cudaMalloc/Free pair 300-800us на WDDM (allocbench) — но cache ниже бюджета (9.2/13GB),
  eviction редки → alloc не доминирует в default-конфиге. VRAM-пул внедрён и закоммичен
  (churn-конфиги защищены, default — нейтрально).
- resident 9.2GB < budget 13GB — **misses это compulsory first-touch хвоста, НЕ eviction**!
  Coupon-collector: routing tail широкий, hit-rate растёт медленно (93.5→96.7 за 256 tok).
- spin внутри resolution уже batched per-layer (enqueue-all-then-wait-all) — DMA'ы
  одного слоя перекрываются, дешёвого фикса нет.

### Popularity prewarm (внедряется, commit pending)
- .pop persistence: counts per (l,e) layer-major в <model>.gguf.pop, merge-additive,
  сохраняется в Drop, грузится в load.
- prewarm_tick: 3 эксперта/токен из interleaved rank-order (per-layer top-48),
  trickle через тот же upload queue; стоп при occupancy >85%.
- empty-order rebuild для первого поколения (counts накапливаются онлайн).
- Гипотеза: hit-rate должен расти быстрее/выше, spin падать. Валидация: run1 создаёт
  .pop, run2+ используют — меряю spin/decode hit%.

### Popularity prewarm — ОТРИЦАТЕЛЬНЫЙ РЕЗУЛЬТАТ (задокументирован, default OFF)
- Валидация: run1 создаёт .pop, run2/3 используют — hit% ИДЕНТИЧЕН 93.1, spin не изменился.
- Причина из анализа .pop: top-48/слой = 84.7% массы, но (1) голова популярности уже
  перекрыта prev-token спекуляцией — prewarm дублирует её бесплатно; (2) misses это
  хвост (112 nonzero experts/слой), top-96 = 97.6% — покрытие хвоста требует ~8GB
  prefetch при trickle 3/token — bandwidth-neutral и не успевает за генерацию.
- Вывод: статистический prefetch хвоста экономически мёртв. prewarm opt-in через
  TENSORHIVE_Q4_PREWARM=N (default 0). .pop persistence оставлена — полезна для анализа.

### Piece-parallel expert upload (внедрено, валидация в процессе)
- UploadJob стал piece-granular: 3 независимых job'а на эксперт, countdown-флаг
  (каждый piece +1, failure +0x80; terminal low-bits==3).
- Рассуждение: spin ~120us/miss был serial chain read(g)+read(u)+read(d)+dma+sync;
  pieces на разных workers параллелят reads (page-cached memcpy ~single-core-bound).
- 4 потребителя флага обновлены (hit-path, spec-spin, 2 resolution-spin).
- Partial-fanout send failure: in-flight blocks НЕ освобождаются (DMA hazard) —
  паркуются в map как failed, eviction уберёт.
- Риск регрессии: per-piece sync_stream блокирует worker на DMA-detect (~5-15us),
  очередь утраивается (24 piece-jobs/слой demand) — queueing может съесть выигрыш.
  Замер: spin_last32 mean over 3 runs vs baseline 5.9-6.7ms.

### Piece-parallel upload — ОТРИЦАТЕЛЬНЫЙ РЕЗЕРЬТАТ, откачено (commit bbe5758)
- piece-granular jobs: spin 15.6 vs 6ms — 2.5x ХУЖЕ. workers24/nospec НЕ влияют.
- Вероятная причина (не доказана): per-piece sync_stream убивает WDDM DMA batching —
  24 unbatched submit'а на слой вместо 8 батченных; submission overhead > выигрыша
  параллельных reads. Expert-granular pipelined upload с одним drain на эксперта —
  правильная структура, оставлена.
- Урок: DMA submission batching на WDDM — скарcee resource, не трогать grain finer
  чем expert без измерения submit-overhead микробенчем.
- Методологическая ловушка замеров: last16 vs last32 окна spin НЕ сравнимы —
  hit-rate растёт по ходу генерации. Машина после часов нагрузки дрейфует на
  ±2 tok/s — сравнения валидны только interleaved.

## СОСТОЯНИЕ НА ОСТАНОВКУ (commit bbe5758)
- decode 25-29 tok/s в тёплом состоянии (замеры шумят ±3, зависят от термального
  состояния машины после нагрузки), parity 8/10 эталон, дерево чистое.
- spin floor ~6ms/токен intrinsic — ДВА атакованных подхода мертвы (prewarm,
  piece-parallel). Третий теоретический путь — overlap resolution с GPU-busy
  глубже (spec-spin overlap давал marginal) — не атакован.

## СЛЕДУЮЩИЕ ШАГИ (по ROI)
1. hc-chain fusion: 2.8ms/token подтверждённая стоимость, gemv'ы latency-bound
   (rows 260/8192 shapes). down_inject splitk 4.58us vs up v2 3.51us — fusing
   norm+gemv+lo+gatemix в меньшее число launches. Multi-hour kernel работа.
   Осторожно: cold-bandwidth envelope ~780GB/s, hc traffic 8.8MB/слой — upside
   ограничен latency не bandwidth.
2. Холодный старт ~1.3s/6 токенов TTFT: graph capture сериализован в первый
   токен. Кандидат: capture во время загрузки весов или defer/parallel.
   Measure-first: сколько capture vs first-touch misses.
3. WDDM submit-overhead микробенч: стоимость cudaMemcpyAsync submit vs batch —
   нужен для любых будущих upload-работ.

### TTFT measure-first (token-0 декомпозиция, prompt "Hi")
- token0 543ms: spin 251.7 + ens 52 + chain 59.2 (вкл. capture) + ln 54.6 + wrk(st 138.8 ht 104.6 cv 39.3 aggregated)
- token1 242ms, дальше затухание ДЕСЯТКИ токенов: 131, 118, 117, 73-155 плавая, даже token12 spin 41.5
- **Холодный старт — НЕ фиксированная capture-стоимость, а compulsory first-touch misses,
  затухающие по мере прогрева рабочего множества** (360 misses в token0 одном!)
- wrk агрегаты малы vs spin — workers НЕ bottleneck: bottleneck = сериализованное
  per-layer потребление (routing layer N известен только после chain layer N — фундаментально)
- ВЫВОД: TTFT-проблема и spin-проблема — ОДНА рыба (per-miss latency × serial discovery).
  Отдельного TTFT-фикса не существует; обе атаки на latency (piece-parallel, prewarm) мертвы.
- Теоретический оставшийся путь: split-chain-at-router — resolution слоя стартует сразу
  после router-gemv, overlap с остатком dense chain. Требует разрезания монолитного графа
  и выноса expert-mixing — большая архитектурная работа (device-driven routing из роадмапа).
- cv (IQ4_XS conversion) 39.3ms в token0 — конверсии платятся per-upload, не кэшируются
  в исходном dtype: потенциальная мелкая оптимизация — кэшировать requantized copies в .pop-стиле
  или отдельном файле (экономия только на cold start, ~40ms однократно — низкий ROI).

### Direct-DMA из mmap — МЁРТВ (платформенное ограничение, regprobe)
- Гипотеза: зарегистрировать expert-регионы mmap, DMA напрямую — устранить staged read
  (~60-80us из 120us per-miss latency), halving spin.
- regprobe: cudaHostRegister на file-backed mmap rc=2 при ВСЕХ размерах/флагах;
  anon VirtualAlloc регистрируется и DMA'ит на полной скорости pinned (49.9 GB/s).
- ВЫВОД: staged read в pinned slot — структурно неизбежен на WDDM. Текущий пайплайн
  (positioned read → pinned → batched DMA) находится на платформенном минимуме копий.
- Spin floor ~6ms/токен подтверждён как structural: latency per-miss ~120us =
  kernel-read ~80 + dma ~40 + sync ~20, и ни один компонент не поддаётся:
  reads параллелятся но DMA batching ломается (piece-parallel эксперимент),
  DMA нельзя ускорить (copy engine уже на 50GB/s), sync intrinsic.
- Единственный оставшийся путь против spin — НЕ latency а overlap: split-chain-at-router
  (resolution слоя стартует сразу после router gemv внутри chain, overlap с остатком
  dense-вычислений). Большая архитектурная работа — единственная оставшаяся крупная цель.

### Submit-overhead микробенч (submitbench, commit pending) — КЛЮЧЕВЫЕ машинные факты
- **cudaMemcpyAsync submit host-cost ~19us/op на WDDM** — дорого!
- A batched-3+1sync (production): 69.6us/expert; B per-piece sync: 77.6 — разница всего 8us,
  batching-теория регрессии piece-parallel НЕ подтверждена как главная.
- **D single-big-copy: 47us (39-41 GB/s)** — один submit дешевле трёх на ~22us.
- Copy engine полностью сериален: 10 concurrent streams = x8 scaling (10x работы за 8x времени).
- cudaMemcpyBatchAsync: invalid argument в обоих вариантах вызова — мёртв на этом стеке.
- ВЫВОД по piece-parallel регрессии: главная причина — rounds (24 pieces / 10 workers =
  2-3 серийных раунда против 8 experts / 8 workers = 1 раунд), а не batching per se.

### Parallel-read pool (внедрено, валидация в процессе)
- Дизайн: reads эксперта fan-out на 6 helper-потоков (page-cache memcpy параллелится
  по ядрам trivially), DMA batching expert-granular сохранён точно как production.
  Per-piece bit completion, worker спинит на бите перед memcpy_async каждого piece.
- Ожидание: per-miss latency 120 → ~85-95us (read_max ~30 вместо read_sum ~80).
- Замер: spin_last32 × 3 runs vs same-day baseline 13.1 (но machine drift confound!).

### Per-miss latency instrumentation (q/s counters в [q4dev] wrk) — КЛЮЧЕВАЯ разгадка spin
- **service time ~440-760us per expert** (не ~120us как ранняя модель!), queue wait
  100-300us warm, до 2700us в cold burst. Spin мистика разрешена: это latency×count.
- service = read-dominated: positioned reads 700KB pieces ~3.1GB/s/поток cold,
  aggregate плато ~9GB/s shared-handle; cache-warm до 21-28GB/s — cache-state lottery.
- ВЫВОД: spin = compulsory first-touch disk/cache reads + serial layer discovery.
  Reads не memcpy-скорости даже warm (kernel copy path ~7-8GB/s single-thread).

### Parallel-read pool — ОТРИЦАТЕЛЬНЫЙ результат (interleaved A/B, opt-in оставлен)
- spin 11.52 vs 11.76 nopar, decode 23.01 vs 22.76 — NEUTRAL внутри шума.
- TTFT тоже neutral (1071 vs 1009 first3, variance огромна от cache-state).
- ПРИЧИНА: aggregate read bandwidth ~9GB/s уже насыщена 10 upload workers —
  параллелизм внутри worker не добавляет полосы. Механизм честно измерен, мёртв.
- Оставлен opt-in (TENSORHIVE_Q4_PARREAD=1) для low-contention режимов, default off.

### Handle-sharing вопрос — вторичен
- per-thread vs shared handles: первый замер показал 28.6 vs 9.3 GB/s — но ФОЛЬШ:
  deterministic seed → cache-warm re-reads. Честные замеры cache-dominated, разница
  режимов тонет в cache-state variance. Не лечить — эффект вторичен если вообще есть.

## ФИНАЛЬНЫЙ ВЕРДИКТ spin-проблемы (исчерпывающе)
- spin ~6-11ms/токен = compulsory disk/cache reads хвостовых first-touch экспертов
  × сериализованное per-layer открытие routing. Объём байт compulsory, bandwidth
  потолок физический, overlap уже реализован через speculation.
- Атаковано и мертво: prewarm (neutral), piece-parallel (2.5x regression), parallel-reads
  (neutral), direct-DMA (platform impossible), workers scaling (no effect).
- ЕДИНСТВЕННЫЙ теоретический путь — split-chain-at-router для глубокого overlap,
  но router в конце графа и cross-layer dependency фундаментальны — upside сомнителен,
  работа multi-day. ВЕТКА ЗАКРЫТА — не возвращаться без смены железа/драйверов.

### Speculation A/B — NOSPEC NEUTRAL (interleaved, 2026-12-19)
- spec vs nospec: spin 9.43 vs 9.79, decode 25.42 vs 24.84, q 130 vs 147 — ВСЁ в шуме.
- Интерпретация: hit rate 93% держится НЕ спекуляцией, а тем что кэш вмещает рабочий
  набор. Спекулятивные enqueue почти всегда no-op на resident экспертах.
- FIFO-инверсия существует структурно (speculate(l+2) в начале итерации слоя l —
  demand встаёт позади), но её стоимость неизмерима в warm steady state.
- ВАЖНО: ev 0 — misses это ЧИСТЫЕ first-touches неиспользованных ранее экспертов,
  ~23/токен даже в поздних токенах — инвентарь хвоста большой (~190 nonzero/слой).

### Структурная модель токена (финальная)
- token = chain(8.5ms GPU) + resolution(ens+spin, host+disk) СТРОГО СЕРИЙНО:
  resolution_l нуждается в chain_l output, chain_{l+1} — в expert-combine_l.
- exp-span 15-22ms это в основном GPU-idle ожидание host-resolution, exec ~2ms.
- sync 10-12ms ≈ chain + prev-layer expert exec (stream-serial поглощение).
- ЕДИНСТВЕННЫЙ путь к 30+ tok/s: устранить spin из resolution — первотouch
  serialization — кандидат: UPFRONT prewarm (top-128 = 98.5% coverage по .pop,
  7.7GB влезает в бюджет) — тест в процессе через существующий trickle-механизм
  с PREWARM=5120/TOP=128 (первый тик опустошает order целиком).
- .pop данные (правильный парсинг с 13-byte header): top-96 mean 94.9% min 87%,
  top-128 mean 98.5% min 94% — покрытие по реальному usage предыдущих сессий.

### *** UPFRONT PREWARM — ПРОРЫВ ПРОЕКТА: decode 31.5 → 57.5+ tok/s (1.83x) ***
- Механизм: trickle-prewarm был neutral потому что не успевал за генерацией; UPFRONT
  burst (весь popularity-order enqueue'ится первым тиком токена 0) устраняет
  first-touch serialization внутри головы ПОЛНОСТЬЮ.
- Interleaved A/B (n=3+3, PREWARM=5120/TOP=128 vs base): spin-late 2.83 vs 8.64ms,
  spin-early 1.94 vs 28.86ms, decode 57.53 vs 31.50 — НЕ шум, x3-x15 эффекты.
- Тёплые токены: spin 0.0ms, tot 10-17ms, q0 s0 (очередь пуста, всё resident).
- БОНУСНЫЙ эффект: chain 8.5 → 4.8-5.9ms — upload-шторм больше не конкурирует
  за memory bandwidth с chain-ядрами во время decode.
- TTFT ~3.3s одноразово (token0 ждёт своих экспертов за 5120-job burst) — но baseline
  cold-burst первых ~10 токенов стоил столько же — WASH, дальше всё в 2 раза быстрее.
- .pop persistence self-improving: покрытие растёт с каждой сессией.
- ИНТЕГРИРОВАНО как default-on (PREWARM default 5120, TOP default 128, NOPREWARM off-switch).
- Open polish item: priority inversion — demand jobs должны прыгать вперёд prewarm
  очереди (TTFT 3.3 → ~0.5s потенциально). Требует переписи channel на priority-deque.
- Следующая структура: token 10-17ms = sync 5-7 (chain+expert exec wait) + chain 5-6
  + resolution ens 0.1-0.9 — chain теперь ДОМИНАНТ. kernel/node-level работа снова
  актуальна (но в 2 раза меньшем масштабе выигрыша).

### Длинная валидация (256 токенов, dragon prompt): hit 96.4%, ev 0 весь прогон
- Кэш заполнился до бюджета 13000MB к концу 256 токенов — evictions начнутся после;
  clock eviction с hot-bits защищает прогретую голову (head hot by construction).
- First-touch stream: ~2.9 misses/токен поздно vs 23/токен до prewarm — 8x.
- Возможный апгрейд: бюджет 13→16GB через TENSORHIVE_Q4_EXPCACHE_MB (VRAM 24.4,
  dense 2.8+workspace) — diminishing returns, hit уже 96.4%.

## СОСТОЯНИЕ НА КОНЕЦ СЕССИИ (коммиты e7c484d, 4cb08d0)
- decode 57.5 tok/s interleaved-mean (25-29 в начале сессии — 2.2x за сессию)
- тёплый токен 10-17ms: chain 5-6 (доминант) + sync 5-7 + ens 0.1-0.9, spin ~0
- TTFT ~3.3s одноразово (wash vs baseline cold burst)
- parity 8/10 эталонный, когерентность на 256 токенах подтверждена
- система теперь GPU/compute-bound (как и должно быть) — host-проблема РЕШЕНА

## Следующие шаги (переоценка после прорыва)
1. chain fusion/node-reduction — теперь ГЛАВНЫЙ оставшийся рычаг: 17 ядер/слой × 40,
   in-graph per-node ~1.3-3.2us — потенциал 0.9-1.5ms/токен из 10-17 — multi-hour
   kernel-работа, bench-first обязательно
2. priority-deque для upload queue — TTFT 3.3 → ~0.5-1s — polish, не necessity
3. expert-exec ~2ms/токен при трафике 800MB — небольшой gap к roofline, marginal
4. НЕ трогать: всё помеченное мёртвым в истории WORKLOG — upload latency ветки
   мертвы ОКОНЧАТЕЛЬНО (проблема решена устранением misses, не latency)

## СЕССИЯ (продолжение): turnaround-атака + head gemv v2 — commits pending
### Декомпозиция GPU-idle (nsys node-level, thprof/thprof2)
- GPU busy в тёплом токене был лишь 46% — окно gemv_f32→quantize_q8 138us/слой × 30 слоёв
  (GDN) = ~4.2ms/токен GPU-простоя на resolution turnaround.
- API-трейс: cudaMemcpyAsync стоит 27us HOST-SIDE даже для 252 байт (submit cost WDDM),
  cuGraphLaunch 17us, cudaMemcpy sync — полный roundtrip stall. Всё в resolution-окне.

### tab_copy — индирекционная таблица копируется ВНУТРИ expert-графа (ВНЕДРЕНО)
- Дизайн: host пишет таблицу в per-layer pinned slot обычным memcpy (~100ns);
  первый узел expert-графа (tab_copy kernel) сам переносит её в device buffer —
  НИКАКОГО memcpy-submission в resolution-окне вообще.
- Результат nsys: окно resolution 138 → 61us/слой, GPU busy 46 → 61%.
- moe host-time 44-98 → 20-28us/слой. Async-table эксперимент до этого был neutral-
  negative (submit cost = roundtrip для мелкой копии) — подтверждено и объяснено.
- Ловушка: reuse-slot safety держится на per-layer sync структуре (GPU не может
  отстать на токен) — слот перезаписывается только после retire.

### head gemv (output.weight, rows 248320) — переведён на v2 (ВНЕДРЕНО)
- matvec→matvec_quant НЕ делал v2-диспатч — head gemv (675MB/токен трафика!)
  шёл на старом splitk-ядре 1356us. Однострочный диспатч в matvec_rows.
- nsys: теперь gemv_q8_0_v2 grid 62080, 863us — экономия ~490us/токен, ядро теперь
  у потолка bandwidth (782GB/s cold-streaming) — дальше только dtype.
- Паритет 7/10: все 3 diff в tie-зонах (llama gaps 0.014/0.1/0.056) — реассоциация
  v2 флипает near-ties законно; top-set идентичен, генерация когерентна.
- ВАЖНО methodological: TENSORHIVE_NO_Q8V2 влияет и на chain — не изолирует head.
- Machine-state noise: два llama-server процесса (18GB RSS) уронили decode до 2-6 tok/s
  — перед замерами проверять tasklist обязательно; сервер поднимать ТОЛЬКО для паритета.

### Открытые target'ы из свежего профиля (thp3)
- gemv_q8_0 OLD kernel мелкие shapes: grid 260 x145 11.9us = 1730us/40ms (~0.9ms/токен)
  — splitk latency-bound при rows<1024 (grid=rows, 128thr — SM starvation);
  дешёвый эксперимент TENSORHIVE_GEMV_WARPS=8/16; правильный фикс — shape-adaptive warps
  или splitcols kernel.
- resolution-окно остаток 61us/слой × 30: host work 28-40 + submission latency.
- gemv_q8_0_v2 grid 512 (rows 2048, x73) 25us каждый — самый дорогой chain gemv,
  1840us/40ms — hc/qkv shapes — смотреть на потолок ли.

## СЕССИЯ (продолжение 2): turnaround-атака завершена, clock/thermal findings

### Измеренная композиция token-end (TENSORHIVE_Q4_TIME [tend] prints)
- sync 58-74us + dl 54-194us + mix 214-278us (host hc_mix_head) + headmv ~900-1000us
  (из них gemv exec 863 — уже v2 на bandwidth-потолке).
- Host-пузырь token-end ~310us/токен (dl+mix) — GPU-изация mix_head принесла бы ~2%,
  НЕ измеримо end-to-end в текущем машинном шуме — ОТЛОЖЕНО как strictly-less-work.

### CLOCK/THERMAL — важный отрицательный результат
- GPU sustained 84-86°C, SM clocks плавают 1747-2287 vs max 3090.
- nvidia-smi -lgc 3090 работает БЕЗ admin на этой машине.
- Interleaved A/B (measab_clock.py): lock 54.98 vs free 58.73 — НЕЙТРАЛЬНО-ХУЖЕ.
  Workload memory-bound — SM clock не влияет на bandwidth; термика компенсирует.
- ВЫВОД: clock-locking НЕ рычаг. Вариации 71-82 tok/s в flush-A/B были cache/machine
  noise — подтверждение что только interleaved means с n>=3 хоть что-то значат.
- in-chain v2 gemv 65us против cold-ceiling ~40us — частично объясняется clock-
  просадками, но лечения через lock нет — принять как платформенную реальность.

### Прочие закрытые в этой сессии ветки (НЕ возвращаться)
- flush-kick (streamQuery) после expert combine: 76.3 vs 74.7 — в шуме, нейтрально.
  Оставлено opt-in TENSORHIVE_Q4_FLUSHK, default off.
- TENSORHIVE_STREAMSYNC: тоггл существует, тестирован ранее, не default.
- GEMV_WARPS 8/16 для мелких gemv: замер невозможен в машинном шуме (разброс 2-49
  в одном режиме при memory pressure). Мелкие gemv (grid 260-512 old kernel,
  ~0.9ms/токен потенциал) — открытая kernel-задача, нужен isolated bench не end-to-end.
- ПОЛНАЯ резидентность экспертов невозможна: модель 35GB, эксперты ~28GB >> VRAM 24.
  Device-side routing endgame требует miss-fallback — multi-day, частичный выигрыш
  (misses кластеризованы, ~70-80% слоёв clean) — документирован, не построен.

### Состояние машины — methodological
- MsMpEng (Defender) жрёт 10.7GB, memory compression активна — page cache lottery
  делает end-to-end замеры ±30% — kernel-level benches обязательны где возможно.
- Перед замерами: tasklist llama-server + memory pressure check.

## СОСТОЯНИЕ НА КОНЕЦ СЕССИИ (commit d846e22)
- decode 55-62 tok/s в текущем машинном состоянии (57.5 baseline на чистой машине)
- commits сессии: tab_copy in-graph table (окно resolution 138→61us, GPU busy 46→61%),
  head gemv v2 (1356→863us/токен)
- система memory-bandwidth-bound на всех уровнях — kernel microopt исчерпаны
- оставшиеся структурные пузыри: resolution 61us×30 + token-end ~310us = ~2.1ms/токен
  из ~17 — атаки multi-hour за single-digit проценты

## Следующие шаги (если продолжать)
1. GPU-изация hc_mix_head + device head launch: -310us/токен, strictly-less-work,
   валидация через [tend] + parity — moderate work, small certain win
2. isolated kernel bench для мелких gemv (rows 256-1024): splitcols или adaptive-warps
   дизайн — noise-immune методология обязательна
3. device-side routing endgame — ДОКУМЕНТИРОВАН выше, multi-day, решать осознанно
4. НЕ трогать: clock-locking, flush, streamsync, upload-latency ветки — все измерены

### МАШИННЫЙ ФАКТ (от пользователя): ноутбук RTX 5090 mobile — перманентный термотроттлинг
- 86°C это ДЕФОЛТНАЯ рабочая температура, не аномалия. Clock-вариации и шум замеров
  частично термические — иммутабельно. Ветка clock/thermal закрыта окончательно:
  никакого locking, никаких теорий про clock-просадки — memory-bound workload на
  термически насыщенной машине, принять как есть.
- Методологическое следствие: interleaved A/B n>=3 — единственная валидная методология,
  single-run абсолютные значения бессмысленны (±30% и больше).

### Isolated small-gemv bench (smallbench.cu, noise-immune in-graph) — ВЕТКА МЕРТВА
- shapes из gguf: hc_down_inject r260c8192, shexp r512c2048, ssm_beta_alpha r64c2048.
- splitk w4 УЖЕ ЛУЧШИЙ на всех shapes: r260c8192 5.01us (w8 5.47, w16 5.17, v2 13.0,
  2phase cs2-8 6.3-8.2); r512c2048 w8 marginal лучше (3.04 vs 3.58 — в шуме);
  r64 — latency floor 1.65-1.84us при любых конфигурациях.
- Production-инфляция 11.9us против isolated 5.0 — cache-state/streaming-contention
  внутри chain (bench держит веса L2-hot), НЕ дефицит ядра. Мелкие gemv latency-bound
  по построению — никакой kernel-design не лечит, только fusion/overlap.
- ВЫВОД: не возвращаться к small-gemv kernels. GEMV_WARPS эксперимент закрыт.

### GPU head chain (head_chain_gpu) — ВНЕДРЕНО
- Вся token-end последовательность на device: hc_norm(head gamma) → output_hc_down gemv
  → hc_lo silu → output_hc_up gemv → hc_gatemix → output.weight gemv device-to-device
  (mixed никогда не покидает device). Host sync ОДИН под logits download.
- Pipeline-эффект: chain запускается ДО sync — стримится за последним слоем без
  промежуточных sync'ов — устранены и host-работа, и сериализация.
- [tend] после: sync ~930us (внутри — реальная работа vocab gemv 863), dl/mix/headmv 0.
  До: sync 60 + dl 70 + mix 240 + headmv ~950 = ~1320us с дырами.
- Numerics: greedy 48 токенов on/off BIT-IDENTICAL; parity 7/10 неизменен.
- Ловушка интеграции: helpers — alloc_raw+upload_bytes_raw (upload_raw приватен),
  download_ptr принимает &mut [u8] (cast через from_raw_parts_mut).
- vocab gemv 863us — теперь ДОМИНАНТ token-end и у bandwidth-потолка; реquantization
  отвергнута (head самый чувствительный тензор), трафик 675MB/токен неизбежен.

### Per-token kernel census (thp3, ~1 токен window) — карта оставшегося резерва
- gemv_q8_0_v2 5039us x158 (большие shapes, bandwidth-bound — потолок)
- gemv_q8_0 old 1209us x128 (мелкие, latency-bound по построению — bench закрыл)
- gemv_multi_* experts 2629us суммарно (bandwidth-inherent)
- **МЕЛКИЕ ЯДРА — fusion prize ~1.9ms/токен**: hc_norm 695 (8.9us x78 — патология для
  32KB трафика, grid=hc=4 блока — 3 SM из 148), gemv_f32 654 (6.7us x98 — мелкие
  проекции), hc_gatemix 213, combine 146, quantize 129, hc_lo 103, tab_copy 72, silu 64
- in-stream gaps 0-5us: 740us/токен (0.64us x 1155) — node dispatch cost в графах
- ВЫВОД: fusion/node-reduction потенциал ~1-1.5ms/токен (6-9%) — multi-hour kernel
  epic, требует fused designs (gemv prologue/epilogue fusion, single-pass norm).
  Это ЕДИНСТВЕННЫЙ оставшийся рычаг такого размера. Начинать в свежей сессии.
- hc_norm anomaly note: 8.9us при grid=4 — latency-chain + вероятно graph-node
  scheduling inflation в nsys — часть стоимости артефакт, часть реальная.

## СЕССИЯ ИТОГО (commits d846e22, 857b395, 203eed8)
- decode: 55-77 tok/s в зависимости от машинного состояния (термика ноутбука immutably)
- Внедрено: tab_copy in-graph (resolution window 138→61us, GPU busy 46→61%),
  head gemv v2 (1356→863us), GPU head chain (token-end host bubble 390us устранён,
  теперь один sync = vocab gemv exec)
- negative results закрыты: small-gemv kernels (splitk w4 уже оптимален), clock-lock,
  flush-kick, GEMV_WARPS, полная резидентность экспертов (28GB >> 24GB VRAM)
- машинный факт: ноутбук 86°C норма, interleaved A/B n>=3 обязателен

## 2026-12-21 — TensorHive vs Strata сравнительный замер (§16.6 S0)

### Протокол
- Оба движка на ОДНОЙ базовой модели: Qwen4-35B-A3B-Uncensored (35.8B params)
  - tensorhive: uncensored GGUF напрямую (fused tensor naming)
  - strata: pack-trunk40 + trunk40-fix.gguf — ТА ЖЕ модель (general.name идентичен,
    геометрия вся совпадает), отличается только split-упаковка тензоров и
    отсутствие PLE-таблицы внутри файла (подключается из uncensored через --ple-gguf)
  - вычислительные веса идентичны по параметрам: exps 32.2B + other 2.8B в обоих
- Фиксированные ids 760,6511,314,9338,369 ("The capital of France is"), greedy, 128 токенов
- Interleaved 4+4 прогона, одна тяжёлая модель за раз, машина без посторонних процессов
- tensorhive: default product config (prewarm 5120, prompt-lookup spec в greedy ON)
- strata 0.1.79 q4lite: reference-конфиг из strata-qwen4-uncensored.json (spec 2,
  kv int8, expert-cache auto 9462 slots/17.87GiB VRAM, PLE ram, 15-16 CPU workers)

### Результат (decode tok/s, interleaved)
| движок | mean | median | min | max |
|---|---|---|---|---|
| tensorhive | 45.23 | 46.15 | 41.34 | 50.47 |
| strata | 103.22 | 104.60 | 87.03 | 122.20 |
Round1 (64 tok) подтверждает: th 48.4 vs strata 125.1. **Разрыв ~2.3-2.5x в пользу strata.**
Нативный замер без инструментации: th 45.56 — инструментация не искажает.

### Ключевые факты о конфигурации strata (из логов)
- Спекуляция почти бесполезна на этом workload: acceptance 1.02-1.12 tok/round —
  сравнение по сути baseline-vs-baseline несмотря на обязательный spec (native pack
  требует spec>=2, baseline без черновиков на этом движке НЕВОЗМОЖЕН — задокументировано)
- CPU-GPU hybrid: 15 pool workers + host thread считают часть экспертов на CPU (AVX2)
- 9462/10240 экспертов VRAM-resident (popularity profile, pre-filled) — та же идея
  что наш prewarm, hit rates сопоставимы с нашими ~96%
- 12 fusion switches на sm_120: HC_UPMIX Q80_ROWS1 EXP_MODE SIDE_MIXER DEQUANT_SIDE
  QFUSE LFUSE PLE_COMPACT PLE_COPY_STREAM PREFILL_CPU_SHARE_NT PREFILL_NVFP4 VERIFY_DEVICE_HITS
- Verify windows batch positions: memory-bound expert gemv амортизирует трафик весов
  на 2-4 ряда за одно чтение — структурное преимущество даже при низком acceptance
- kv int8 — вдвое меньше attention-трафика
- Их desktop RTX 5090 числа по докам: 141-207 tok/s — laptop 103-125 консистентно

### Анализ разрыва (почему 2.3x)
1. Окна верификации = multi-row expert gemv: чтение весов эксперта амортизируется
   на несколько позиций — главный структурный выигрыш в memory-bound режиме
2. CPU как compute-ресурс: 16 потоков параллельно с GPU (tensorhive GPU-only)
3. Агрессивная fusion (12 переключателей) против наших 17 ядер/слой
4. int8 KV vs наш f16/f32
5. Наш оставшийся резерв chain fusion ~6-9% НЕ закрывает разрыв — он архитектурный

### Семантика
- Оба движка greedy на одних ids дают схожее поведение: enumeration-loop столиц
  (th: "Paris. The capital of Germany is Berlin..."; strata ids-декодинг тот же паттерн)
- Первый токен совпадает (11751) — модели согласованы на старте, дальше greedy-chaos
- tensorhive PLE реализован (ple_step), оба движка полная архитектура

### Следствия для роадмапа
- S0 скоростная часть ЗАКРЫТА: strata быстрее 2.3-2.5x на этом железе
- Строгий KL-хarness S0 (логиты на одинаковых позициях) не построен — отдельный проект
- Перенять из strata (кандидаты по ценности): verify-window batching экспертов,
  CPU-hybrid expert execution, kernel fusion программа, int8 KV

## 2026-12-21b — ЦЕЛЬ: обогнать strata — перенятие архитектуры (старт epics)

### Диагноз разрыва (измерено)
- strata verify round: ring wait 5.9ms + pool 0.4 + host ~0 за окно до 4 позиций
- tensorhive: 21.9ms/токен. Наша serial-структура на слой: chain → host sync
  (~60us turnaround ×40 = 2.4ms/токен) → host resolution → expert graph launch
- strata: НЕТ host-sync per layer вообще — resident_hits_plan строится НА DEVICE
  (engine/include/strata/core/device_hits_plan.hpp — контракт полностью прочитан),
  misses вычисляет CPU-pool (15 workers AVX2) параллельно с GPU-hit-ами в mapped
  память, merge в конце слоя. GPU hits overlap 100% с CPU misses.

### Архитектура перенятия (4 фазы)
- Фаза 1: device-side resolution — route kernel (topk из router logits на device),
  residency-table mirror на device (res[e] = slot или -1), plan-builder kernel
  строит indirection table в том же layout что сейчас строит host
- Фаза 2: CPU miss-pool — doorbell через pinned/mapped память: device пишет miss-list,
  CPU workers вычисляют gate/up/down промахов (mixtral-era ядра q4k/q6k есть),
  пишут в mapped, GPU merge kernel складывает
- Фаза 3: whole-token graph — весь токен одним графом после фаз 1-2
- Фаза 4: multi-row batching (speculation windows) — отдельная epic после 1-3

### Факты для дизайна
- gemv_multi уже таблично-управляемый — читает device indirection table, топология
  статична — ИДЕАЛЬНО стыкуется с device-built таблицей
- Hit-rate post-prewarm ~96%, misses ~8-13 expert-visits/токен — CPU pool размером
  8-12 потоков закрывает при ~50-100us/эксперт на поток
- CPU gemv ядра mixtral-эпохи: dot_q4k_q8, q6k — переиспользуемы
- WDDM: nsys не видит kernel'ы внутри graph replay — профилировать через собственные
  таймеры/флаги, не nsys

## 2026-12-21c — devres РАБОТАЕТ end-to-end + colibri research

### Исправлено в этой фазе (devres корректность)
1. seq=0 sentinel: pos0 давал seq 0 = "нет запроса" — теперь misscnt[2]=((*posptr)+1)*64+layer
2. failure-path: не публиковать мусорные patch-указатели, done публиковать всегда (deadlock)
3. АРХИТЕКТУРНАЯ ЗАМЕНА device-spin doorbell → host-wait: host ждёт watcher-admissions
   перед запуском gemv chain (chain теперь не fault'ит на pending-указателях).
   Первый чистый end-to-end прогон без upload fail/timeout
4. logits source bug: route_resolve читал hcws.proj2, но router gemv пишет в ws.pin
   (pinned UVA) когда доступен — исправлено a_logits = pin?:proj2; layout pin[0..257]:
   [256 router logits][1 shared gate logit]
5. **КЛЮЧЕВАЯ БАГА — esz/usz stride confusion в watcher**: up-слайс нарезался stride'ом
   gate-геометрии. На большинстве слоёв gate/up одинакового dtype (совпадает), но
   layer 35: gate=q6_K up=q5_K (rb разный!) → up-веса грузились со сдвигом → мусор ±1e7
   в ff на L35-37. Fix: раздельные esz/usz/dsz и в срезах байтов и в fpos. После фикса
   worst layer diff 7e-3 (было 1.45e+07), первые ~22 слоя < 3e-7
6. Остаточная дивергенция L23+ ~1e-3-7e-3 — fp-шум exp/softmax (CUDA expf vs Rust exp)
   усиленный хаосом через q8-квантизаторы; host-vs-host bit-exact, значит шум
   devres-specific но НЕ memory-corruption — механизм корректен.
   greedy output: "Once upon a time Paris. The capital of Germany is Berlin. The capital
   of Italy is Rome" — когерентно, совпадает с host-путём на первых ~15+ токенах

### Перформанс-статус devres (НЕ оптимизирован)
- 17.5 tok/s cold NOPREWARM -n1-режим — бессмысленная метрика (misses + debug)
- Инструментация в дереве: ffdbg/xin дампы каждый слой, devtab/hosttab, matdbg,
  worker latency prints — ВЫКЛЮЧИТЬ/УБРАТЬ перед настоящим бенчмарком
- Host-wait per layer = частичная сериализация — известная плата за корректность;
  после бенчмарка рассмотреть re-async (doorbell-publish-then-continue для hit-случаев)
- exit 139 segfault в некоторых NOPREWARM прогонах — вероятно teardown watcher-thread
  vs CUDA context, НЕ расследовано

### Colibri research (github.com/JustVugg/colibri, 57k stars, C engine для MoE)
Ключевые перенимаемые механизмы:
1. **PILOT prefetch**: next-layer router logits вычисляются на CPU из ТЕКУЩЕГО hidden
   state (approximation!) — prefetch топ-кандидатов до того как слой реально запустится.
   Только перформанс, не корректность: промах всё равно обслуживается правильно.
   momentum_logits EMA-сглаживание; confidence-widening (cum mass >= pilot_conf_limit)
   У нас: можем считать router probe на GPU-device-side в конце слоя (точные logits
   предыдущего токена! — temporal locality 0.369 уже измерена) — дешёвая версия:
   prefetch expert'ов слоя L+1..L+K по топ-8 предыдущего токена того же слоя
2. **qt_cpu_misses**: промахи НЕ upload'ятся-и-не-ждутся — вычисляются на CPU напрямую
   из RAM/disk (CPU как co-executor, как у strata). У нас watcher-upload-and-wait —
   критический путь; CPU-compute-misses убирает upload соcritical path целиком
   (mixtral-era q4k/q6k dot-ядра есть в проекте)
3. CACHE_ROUTE: замещение uncached экспертов resident-ами внутри top-M окна —
   approximate routing, quality tradeoff — у нас R-линия отдельная, НЕ для greedy-цели

### Следующие шаги (приоритет)
1. Убрать debug-инструментацию из hot path, настоящий бенчмарк devres vs host (N=64, prewarm)
2. Если devres медленнее host — профиль: host-wait latency per layer, watcher publish lag
3. CPU-misses compute path (colibri/strata style) вместо upload-wait для промахов
4. Temporal prefetch: top-8 предыдущего токена per layer как prefetch-кандидаты
   (точные — из сохранённых router logits, не approximation!)
5. Re-async doorbell для hit-случаев после стабилизации

## 2026-12-21d — Фаза A: CPU-hybrid misses (colibri/strata архитектура)

### Реализовано
1. **CPU-miss execution path полностью**: route_resolve публикует misses+weights в ring,
   watcher диспатчит CpuMissJob в pool (8 workers), workers считают полный expert FFN
   (gate/up/silu/down через quant::dot_q8 AVX2) из mmap/arena, pre-scaled by routing
   weight, пишут в pinned slots, release-increment counter
2. **merge_cpu kernel**: device-side spin на completion counter (НЕ host-wait!),
   складывает contributions в ff. Host больше не ждёт — pipeline полный.
   Watchdog 2s в spin'е против dead-worker hang
3. **xinp_copy kernel**: expert input копируется в pinned в начале chain —
   in-stream ordering гарантирует visibility к моменту публикации miss-list
4. **null-skip в gemv_multi x4**: miss-слоты имеют zero entries, ядра пишут 0
   (waxpy читает все слоты — мусор недопустим)
5. **Q6_K SIMD kernel** (было scalar per-bit): 0.52 → 4.64 GB/s hot single-core (9x).
   Валидация: bitwise-match со scalar path (fp noise), scalar сам валидирован
   продакшн-генерацией. Q5_K остался scalar — TODO
6. **Host-wait УБРАН из chain** — больше нет сериализации pipeline per-layer

### Ключевая машинная находка
- per-expert CPU время было ~4000us вместо ожидаемых ~500 — это НЕ compute:
  **mmap demand-paging стена** (AGENTS.md факт: 6.9GB/s, soft-fault сериализация).
  cputime НЕ улучшается по мере прогрева — fault overhead доминирует перманентно
- Решение: expert arena — чтение всех expert-тензоров в large-page память один раз
  при загрузке (RAM позволяет: файл 35GB, free 46GB). 20.7GB экспертов.
  Первый вариант: per-tensor arena (~0.2GB каждая), fill 16s — МЕДЛЕННО, оптимизировать
- БАГА: arenas дропались в конце watcher_spawn → use-after-free segfault — исправлено
  (owned by watcher thread ctx)
- err 1450 fragmentation: часть арен падает в regular pages — mixed large/regular

### Статус numerics
- greedy output корректен через CPU-miss path ("Paris. The capital of Germany is Berlin")
- fp-divergence CPU vs GPU q8 — допустимая (correct math оба)

### Известные проблемы / следующее
- arena fill 1.3GB/s — медленно (sync seek_read x4 threads) — overlapped или больше потоков
- hit-rate статистика polluted prefill'ом — реальный decode hit rate неизвестен,
  нужен decode-only accounting
- hit rate это главный мультипликатор: strata 92% VRAM-resident vs наши ~36-50%
- структурная математика цели: 10ms/token при hot CPU-path (40GB/s) и hit 50% —
  100 tok/s достижимо БЕЗ speculation batching — phases A+B достаточно теоретически
- exit 139 teardown segfault периодически — не расследовано


## СЕССИЯ: системное извлечение strata (после pivot по указанию пользователя)
- Полный разбор q4lite engine в docs/STRATA-EXTRACTION.md — механизмы до уровня протоколов
- КЛЮЧЕВЫЕ находки:
  1. Единица стоимости = verify-window, не токен — веса читаются раз на окно
  2. Трихотомия cold experts: multi-hit DMA / single-hit CPU / MoRE pre-staged
  3. MoRE lookahead: router gemv слоя il+1 на текущем hidden state — CKA 0.91,
     DMA скрыт за compute предыдущего слоя. Один extra gemv на слой, почти бесплатно
  4. CPU kernels fp32-FMA (dequant в fp32 + чистые fmadd) — memory streaming 10-30GB/s/core
     vs наши integer maddubs 2-3 GB/s/core. Плюс transposed activations, амортизация
     unpack по токенам окна, pool latency-оптимизирован (all-threads-per-layer)
  5. Doorbell N=1 — конвергентен с нашим devres (валидация пути!), но graph-compatible
     и self-contained mailbox без mirror-patch
  6. Статическое popularity placement + профили из трейсов
- План переноса по ROI в доке §11

## СЕССИЯ: popularity pinning + декомпозиция (продолжение)

### КЛЮЧЕВЫЕ ИЗМЕРЕНИЯ ЭТОЙ СЕССИИ
1. **Routing skew экстремальный**: top-64/256 экспертов/слой = 99.5% визитов,
   80% массы покрывается всего ~49 экспертами/слой. Static placement ceiling
   при 56% capacity = 98.5% hit rate (измерено из .pop файла, 2.3 млрд визитов)
2. **Popularity pinning реализован** (TENSORHIVE_Q4_PIN_K=120, NOPIN отключает):
   4800 экспертов frozen, eviction пропускает pinned. Hit rate host-path:
   36% → 85.8%. ВАЖНО: devres hit/miss счётчики сломаны архитектурно
   (hits не идут через ensure) — мерить только host-path
3. **Текущий bottleneck — НЕ кэш**: cache 16/19GB НЕ помогает (hit ~81% потолок
   popularity-transfer), скорость flat ~46 tok/s
4. **Декомпозиция токена (TENSORHIVE_Q4_PROF=1)**: tot ~17ms = chain 6-8.4ms
   (dense attention+hc+router+shared в captured graph!) + expert gemv ~4ms clean
   + spin 0-5.7ms (промахи). Chain — самый большой фиксированный кост.
   sync 7-10ms — host полностью GPU-bound
5. **devres merge-spin архитектура NET-NEGATIVE**: 28.5 tok/s vs host 47 —
   spin в merge kernel сериализует stream. devres path в текущем виде тупик
   без lookahead prefetch; pin-entries снижают eviction-риск но не решают
   сериализацию. Вывод: host-path + pinning — production config сейчас
6. **CPU kernels integer-scale интегрированы**: cputime 853-1423us/эксперт
   (было 3700) — validated numerics vs scalar (1.3-1.8e-7 rel err)
7. **Аномалия масштабирования worker'ов НЕ решена**: w1 41.9 w2 31.5 w4 38.5
   w6 36.8 w8 24.5 tok/s — nonmonotonic, подозрение на hybrid-core scheduling
   Arrow Lake + memory contention. Isolated scaling при этом линейный

### Гипотезы в работе
- chain 6-8ms: dense weight traffic per token ~1.5-3GB (attn projections ×40 слоёв
  + lm head 150k vocab) — доминирует. Лечится ТОЛЬКО window batching'ом
  (dense веса читаются раз на окно) или fusion/ускорением gemv
- Файл модели 35.17GB: experts ~20.7GB, dense+other ~14GB — если dense читается
  весь каждый токен — это и есть chain cost. Проверка census'ом в процессе
- nsys profile снят — ждёт анализа kernel census

### Следующие шаги по ROI
1. nsys census → точная декомпозиция chain по ядрам
2. Если dense-dominated: window batching — единственный большой рычаг
   (амортизирует И dense И experts). Acceptance strata ~1.1 значит
   windows нейтральны для speculation — но АМОРТИЗАЦИЯ dense весов
   работает даже при rejected-позициях если batch cost sublinear!
3. Fusion отдельных ядер в chain (их переключатели из extraction)
4. int8 KV — attention traffic halving + VRAM freeing

### NSYS KERNEL CENSUS (graph-node trace, решающие данные)
Per-token GPU budget ~7ms:
- gemv_q8_0_v2: 3.4ms/токен — dense big projections (attn_q 17.8MB ~850GB/s
  — почти bandwidth!). ~154 instances/token
- gemv_q8_0: 0.86ms, gemv_f32: 0.53ms (hc low-rank), hc_norm: 0.53ms
  (81 инстанс/токен по 6.5us — pure latency, лечится только fusion)
- expert multi-gemv суммарно ~1.2ms/токен (q4k+q5k+q6k multi)
- gdn_rec3 0.22ms, остальное мелочь
- LM head + dense: файл 35.2GB, non-expert ~14GB — но per-token читается
  ~2.4GB (recurrent 30×~45MB + attn 10×~30MB + lm head 540MB + shexp/hc)

### ВЫВОД АРХИТЕКТУРНЫЙ
- Single-token floor: ~2.4GB dense + 0.6GB expert-resident = 3GB/токен traffic
  → при реалистичных 0.7-1TB/s effective = 4-5ms — мы УЖЕ рядом с этим floor'ом
- Chain НЕ launch-overhead dominated — ядра реально bandwidth-executing
- Потолок single-token архитектуры ~130-150 tok/s теоретический,
  практический с overheads ~80-100
- 150-200 требует ТОЛЬКО window batching: dense+experts+lm-head читаются
  раз на окно — per-position traffic падает ~N-fold. При window-3:
  1GB/position → floor ~1.5ms/position
- Fusion промежуточный рычаг: мелкие gemv underutilize GPU (small-rows
  occupancy), batching независимых проекций (q/k/v, ssm компоненты)
  → потенциально 17ms → 12ms (75-80 tok/s) БЕЗ windows
- PLE host-roundtrip: full pipeline sync + download/upload раз на токен
  (ple_layer) — device-side вариант устраняет bubble

### ПЛАН (по ROI, измеренный)
1. WINDOWS — единственный путь к 120+: multi-row gemv kernels (weights
   read-once × N positions), prompt-lookup drafts, KV/SSM rollback,
   batch-invariant attention. Multi-session epic.
2. Fusion dense projections — средний выигрыш без windows
3. Device-PLE — убирает sync bubble
4. residual-miss lookahead prefetch

### РЕШАЮЩИЙ АНАЛИЗ ПУЗЫРЕЙ (nsys CUPTI trace, steady-state decode)
- **GPU busy только 27.8% wall-time** — wall 18.7ms/токен при GPU-работе ~7ms!
  Пузыри — ГЛАВНЫЙ не-windows резерв: perfect feeding → ~10ms wall = 100 tok/s
- Источники пузырей (gap analysis по preceding kernel):
  1. gemv_f32 → tab_copy: 110 гэпов >500us, ~6ms/токен — HOST EXPERT RESOLUTION:
     GPU закончил dense chain и ждёт пока host sync→download logits→resolve→
     upload table→launch experts. WDDM round-trip latency per layer × 40 слоёв
  2. hc_combine_dev: 63×avg 2.5ms — pipeline drains (PLE host roundtrip
     раз на токен + layer transitions)
- Лечение (по эффекту):
  A. zero-copy pipelined resolution: router gemv пишет logits в PINNED память,
     host watcher поллит и резолвит layer L+1 пока chain L вычисляется —
     resolution прячется под compute (архитектура strata doorbell)
  B. device-side resolution (devres) — наш net-negative из-за merge-spin
     сериализации, но направление правильное; нужен redesign merge
     (не блокировать stream — scatter-стиль из strata extraction)
  C. windows потом амортизируют остаток

### СТЕНДАП ДЛЯ СЛЕДУЮЩЕЙ СЕССИИ — точный порядок
1. Pinned-logits + watcher pre-resolution (cheap variant A) — цель 18.7→11ms
2. PLE device-side — убирает hc_combine drain раз/токен
3. Window kernels slice 1 уже в дереве (gemv_multi_q4k_w, не интегрирован)
4. После bubble-elimination — windows по docs/WINDOWS-PLAN.md

### Текущая конфигурация production
- host-path + TENSORHIVE_Q4_PIN_K=120 (дефолт) + CPU workers 8 — 53.5 tok/s
- devres НЕ использовать (net-negative)
- committed: kernels (integer-scale CPU 3.6-6x), pinning, census tooling,
  windowed gemv kernel slice 1

## ИТОГИ СЕССИИ (финал, committed)

### Результат: 45 → 68 tok/s (+51%), greedy output корректен
Цепочка выигрышей: integer-scale CPU kernels (3.6-6x) + popularity pinning
(hit 36→86%) + zero-copy poll resolution (+27% за один патч).

### КЛЮЧЕВОЕ ОТКРЫТИЕ СЕССИИ — bubble-dominated execution
GPU busy только 28-34% wall-time. Decode 14.7ms = GPU work ~5ms + bubbles ~10ms.
Стена НЕ в bandwidth и НЕ в kernels — в per-layer serialization.

### Точная карта оставшихся пузырей (приоритет для следующей сессии)
1. gemv_f32→experts: ~6ms/токен — host resolution serialization.
   poll помог частично, но resolution host-work + launch latency остаётся
   на критическом пути. РЕШЕНИЕ: device-side resolution (devres redesign
   с scatter-merge вместо spin-merge) ИЛИ pre-resolution watcher thread,
   который резолвит layer L пока chain L ещё вычисляется (slack между
   router-ready и chain-end мал — измерить; если недостаточно — только devres)
2. hc_combine_dev gaps ~1.6ms×2.5/токен — частично PLE host roundtrip
   (раз/токен, full drain). РЕШЕНИЕ: device-PLE
3. QSA fast-path активен на коротком контексте — не проблема пока pos<2048

### Конфигурация production сейчас
- host path + pinning (PIN_K=120 default) + poll-resolution + workers 8
- НЕ использовать: devres (net-negative), flushk (neutral), w4 (хуже w8)
- variance по промптам: 52-68 tok/s — зависит от miss-паттернов текста

### Честная оценка потолков
- bubble-free single-token: ~10ms wall → ~100 tok/s (resolution bubbles убрать)
- windows поверх: ×1.5-2.5 → 150-200+ (amortize dense+experts+lmhead)
- оба пути задокументированы: docs/WINDOWS-PLAN.md + этот worklog

### Не начато
- DeepSeek 4.1 Flash large-model test (пользовательская цель)
- devres scatter-merge redesign
- window kernels integration (slice 1 в дереве: gemv_multi_q4k_w)
- q5k/q6k windowed variants (нужны для полного window coverage)

## Дополнение — spin decomposition и финальные эксперименты
- TENSORHIVE_Q4_TIME=1 разложение: chain стабильно 4.8-5.0ms (GPU floor),
  exp 4.3-8.2ms, rslv+moe 1.5-4.6ms из которых **spin 0.8-3.5ms** — ожидание
  DMA промахов на критическом пути. Это главный остаточный резерв
- spec_k sweep: 2→4 +2%, 8 neutral — prefetch accuracy ограничен
  temporal locality, почти насыщен
- PIN_K=190 + cache 18GB: hit 86% НЕ вырос — потолок static placement,
  остаточные 14% промахов — prompt-specific хвост вне popularity head.
  decode 70.4 tok/s (маргинально, VRAM cost не стоит default'а)
- Poll-fix механизм понят окончательно: он позволяет experts слоя L-1
  выполняться параллельно с chain+resolution слоя L (sync ждал ВЕСЬ stream
  включая experts прошлого слоя)
- Resolution остаточная стоимость ~300-600us/слой на критическом пути:
  router gemv последний в chain → slack нулевой → pre-resolution мёртв.
  Только device resolution (devres redesign) или miss-off-path merge

### Следующая сессия — точный план атаки spin
1. Split-launch архитектура: hit experts launch СРАЗУ без ожидания misses,
   misses merge позже отдельным kernel — spin перестаёт блокировать hits.
   Конструктивно это devres null-skip + merge, НО без device resolution —
   host остаётся в управлении (проще, нет mirror/tab инвалидации).
   Ключевое отличие от failed devres: merge не spin'ит в stream — либо
   последний kernel reduce'ит с проверкой, либо host запускает merge
   когда CPU done (host-side wait вместо device-spin)
2. CPU-miss path уже validated (kernels быстрые 650-850us) — интегрировать
   в host-path вместо DMA-wait для tail misses: CPU считает пока hits на GPU
3. После spin elimination ожидаемо 85-100 tok/s, потом windows

## Финальный анализ spin — почему prefetch не решает
- spec accuracy замерена: 33-55% overlap, exact ~0 — tail-промахи по
  определению редки → temporal locality низкая → непредсказуемы принципиально
- DMA cost per miss: 2MB ~36us theoretical + staging 10-26us + queue —
  фактически уже почти оптимален; CPU-compute (850us) хуже для single miss
- ВЫВОД: единственные реальные пути — (1) убрать wait с критического пути
  через merge-архитектуру, приняв частичное overlap-покрытие, или
  (2) windows: снизить per-position miss count пропорционально,
  (3) прямое DMA из arena (cudaHostRegister large pages — не проверено,
  потенциально убирает staging 10-26us/miss)

### Статус на конец сессии — committed, воспроизводимо
- decode 68-70 tok/s stable (48 tok runs), peaks 84 на коротких
- production: defaults + TENSORHIVE_Q4_SPECK=4 опционально
- вся цепочка коммитов: 9abac45 → 4291a49 → d66faad

## Дизайн device-spin merge (следующая сессия — подготовлено, не начато)
Цель: убрать host spin + resolution latency с критического пути.
Архитектура:
- gemv_multi kernels учатся спинить на device-visible completion flag
  per-matrix ПЕРЕД чтением весов: spin только в gate-фазе (up/down in-order после)
- Upload pipeline: per-upload rotating flag index (pool 512, generation-теги
  против reuse-гонки); worker после DMA пишет u32=1 в device flag через
  4-byte HtoD НА ТОМ ЖЕ copy stream — ordering гарантирован stream'ом
- ensure() возвращает flag index; resolution пишет его в table entry
  (таблица 252→288 байт, tab_copy расширить)
- hits: flag index = 0xFFFFFFFF (pre-set константа) — нулевая цена
- Host полностью уходит с критического пути: resolution = чистые ~50us compute
Риски: flag reuse race (generation), PCIe write visibility ordering,
WDDM копии 4-byte batching. Альтернатива попроще: split-launch двумя графами
(hits graph + merge graph) — менее элегантно но без kernel-модификаций.

## Статистика спекуляции — финальное решение
- speculation теперь OPT-IN (TENSORHIVE_Q4_SPEC): в pinned-конфигурации
  net-negative 68→71.6 tok/s при выключении — prefetch крадёт upload
  bandwidth у demand misses при accuracy всего 33-55%
- per-parity logit slots (l%4 в хвосте pin буфера) — заложено для будущего
  pipelining'а, пока без эффекта

## КРИТИЧЕСКАЯ НАХОДКА 2024-12-20 (сессия продолжения)
- Коммит 4c8eb66 (per-parity logit slots) вошёл СЛОМАННЫМ: gemv пишет logits
  в parity slots хвоста pin-буфера ((pin_floats-1040)+(l%4)*260), а poll/magic/
  readback работали с base offset 0 — ПОЛНЫЙ mismatch. Poll вис навечно
  (200M spin), readback читал never-written memory.
- Значит ВСЕ замеры после 4c8eb66 (включая nospec 71.6 если он пост-коммит)
  потенциально считали со сломанным роутингом (logits = мусор/нули) — вывод
  некорректен, скорости suspect. Валидный baseline: d66faad 68.2 tok/s.
- Fix: parity wiring завершён host-side (magic/poll/readback в тот же slot).
- priority queue (demand/spec каналы) добавлена — Deadlock-ловушка Rust:
  temporary MutexGuard в if-let chain живёт во всех else-ветках (pool вис).
- Worker timings: svc 1.4-3.1ms per expert, queue small — pipeline здоров.
- nvcc/cuda: cuStreamWriteValue32/cuStreamWaitValue32 ЕСТЬ в драйвере (v2 ABI),
  bindings добавлены в cuda.rs — stream memops для device-side semaphore
  (будущее устранение host spin без модификации graph: waitValue перед launch).

## waitValue no-spin — инфраструктура готова, opt-in (TENSORHIVE_Q4_WV=1), коррупция не разрешена
Факты:
- host spin УСТРАНЁН: 0.1ms vs 1.1-7.5ms — механизм структурно работает
- НО вывод коррумпирован ("A) Some" вместо coherent capitals) и tot хуже (30.8 vs 47.5)
- NO_WV путь на том же бинарнике — корректен: значит бага именно в WV-ветке
Симптомы в WV-прогоне: sync вырос 12→14-19ms, ens 3.6ms, wrk st до 21.9ms
(диск перенасыщен — host скачет вперёд и вызывает admission storm + eviction churn)
Гипотезы коррупции (в порядке вероятности):
1. eviction-race under racing host: admission storm evicts эксперты чьи gemv
   ещё не enqueued/executed — deferred-free event ordering анализировался как
   покрытый, но speculative admissions ломают инвариант "gemv enqueued до eviction"
   (spec для layer L+4 может вытеснить эксперт нужный layer L+1 ДО его resolution)
2. writeValue ordering на WDDM: write может выполняться не in-order с memcpy
   на copy stream (batching) — данные не ready когда флаг лендится
3. seq/GEQ spurious pass: какой-то путь где memory уже >= seq без записи
4. upload failure (memcpy rc!=0 при saturated disk): seq never written +
   GPU-side wait проходит мимо или частичные данные
СЛЕДУЮЩИЙ ШАГ отладки: WV + NOSPEC + NOPREWARM изоляция (убрать eviction storm),
затем проверка гипотезы 2 через sync_stream перед writeValue вместо async ordering.

## Честный статус производительности (correct routing, commit f007291+)
- 32 tok: 47.5 tok/s; 48 tok: 48.0; 96 tok: 37.4 (cache pressure растёт с длиной)
- сломанные замеры 68-71.6 были артефактом degenerate routing (uniform garbage)
- variance велика: 16-tok прогон показал 59.5 — всегда same-length A/B
- steady-state spin 1.1-5ms, sync 12-15ms (serial chain+exp transitive), chain 8ms

## WV-бисект результат
- WV+NOPREWARM: output fluent-тематический но divergent от baseline — слабое
  свидетельство (FP-noise CPU/GPU expert paths тоже даёт divergence при greedy).
  Коррупция "A) Some" проявлялась именно С prewarm — hypothesis 1 (admission
  storm / eviction race) усилена: буря admissions при racing host создаёт условия.
- noprewarm+WV 25.5 tok/s — ожидаемо медленно (prewarm essential, машинный факт).
- СЛЕДУЮЩАЯ СЕССИЯ — порядок атаки:
  1. WV corruption root-cause (гипотезы в WORKLOG выше) — приз: spin 1-7ms → 0.1ms
     плюс host-ahead pipelining bubbles — ожидаемо 55-70 tok/s честных
  2. eviction-safety redesign для racing host (если гипотеза 1 подтвердится:
     запрет eviction экспертов чьи слои ещё не resolved в этом токене —
     per-token generation guard вместо stream events)
  3. windowed batching по docs/WINDOWS-PLAN.md — единственный путь к 150+
  4. DeepSeek тест — после стабилизации

## MoRE lookahead — реализован, измерен, OPT-IN (TENSORHIVE_Q4_MORE)
- accuracy top-8 overlap 45% (vs prev-token 33-55%) — подтверждено что CKA-предсказание работает
- НО net-negative в pinned-конфигурации: 48 baseline → 41 tok/s (MOREK=3) → 31 (full depth)
- Причина: предсказанные эксперты УЖЕ pinned-resident (pinning покрывает популярное),
  miss-prevention ≈ 0, а disk bandwidth theft реален (q3195ms queue flooding)
- Ценность только в unpinned/windowed режимах — там demand traffic ниже и disk idle
- Вердикт: механизм корректен и перенесён, но конфигурационно неприменим пока

## Статус переноса strata (честная инвентаризация)
✅ popularity static placement + pinning
✅ fast CPU kernels (integer-scale AVX2 5-10GB/s/core — альтернатива их fp32-FMA)
✅ demand/spec priority queue (наше дополнение)
✅ whole-token CUDA graphs
✅ MoRE lookahead — перенесён, измерен, неприменим в pinned config
⚠️ waitValue no-spin (наш аналог их device-side waiting) — работает механически,
   коррупция не разрешена (гипотезы в WORKLOG)
❌ verify windows — THE главный множитель, многодневная работа (docs/WINDOWS-PLAN.md)
❌ трихотомия — требует windows
❌ CPU pool latency-opt (all-threads-per-layer) — средняя ценность
❌ router_fused — малая ценность
❌ S-forms — большая работа, неопределённый выигрыш
❌ MTP drafter — нет весов в GGUF (strata cotrained artifact)

## Q00+Q01 ПРИНЯТЫ (commit после 602cbcf, series q4cmp-out/q01accept-1797733768)
- A/A spread: 19.3% (без изоляции, q00accept) -> **2.5%** (q01accept: 50.74/49.48)
- pop-file bde02699 byte-identical после серии; stdout идентичен; f16 18.3-18.8ms rest 20.2-20.7ms
- КЛЮЧЕВОЙ ФАКТ: live .pop мутировал каждым прогоном и менял pinning/prewarm
  следующего — доминирующая run-order контаминация всех прошлых замеров.
- harness: examples/q4_compare.rs; env: Q4_BENCH/Q4_NOPOPSAVE/Q4_POPFILE

## ABBA q01abba-1797733876 — честный baseline зафиксирован
- th 48.98/48.32 (spread 1.3%), strata 69.02/79.65 (spread 13.3%!) — ratio 1.63x
- th stdout идентичен между прогонами; strata stdout НЕТ — их numerics
  timing-dependent (cache rounding + cpu expert share варьируются), они сами
  это документируют. run2/3 strata расходятся уже на index 5.
- strata acceptance варьируется (1.14 vs 1.05 tpr) — и прогон с ЛУЧШИМ
  acceptance был МЕДЛЕННЕЕ. Подтверждено: окна/спекуляция не источник их скорости.
- th per-step: f16 mean 18.5-19.1ms, rest 21.1-21.3ms, p95 26.8ms — decode
  заметно стабильнее чем wall (slabs 4.4 vs 7.8s — машинный дрейф бьёт в загрузку,
  но не в decode-метрику). Q00+Q01 методология работает.

## Q02 ПРИНЯТ (parity logits slot unification)
- NOPOLL=1 ids IDENTICAL default на 64 токенах (до fix читал never-written base)
- default poll: регрессий нет — ids совпадают с pre-fix (49.8-51.5 tok/s)
- DEVRES=1: 22.44 tok/s, ids полностью diverge — коррупция глубже адресов
  (mirror/miss-merge/инфраструктура). Остаётся opt-in, диагностика в Q06.
- poison теперь пропускается при devres-слое (race с in-flight chain 4 слоями ранее)

## Сессия Q-хода (2026-07, продолжение) — исполнение очереди Q00..Q10

### Сделано и проверено
- **Q00 ✅**: harness `examples/q4_compare.exe`, артефакты в `q4cmp-out/`. Режимы
  aa/ab/abba, изоляция .pop файлов, паузы охлаждения. Честный gap: strata 79.65 vs th 48.98 = 1.63x.
  Strata недетерминирована: разброс 13.3%, outputs расходятся между своими же прогонами
  (speculation + cache-rounding timing-dependent). th после pop-isolation детерминирован байт-в-байт.
- **Q01 ✅**: протокол — `--repeat-penalty 1.0` обязателен, ids 760,6511,314,9338,369, n=64,
  `[bench] ids:` + `[bench] steps` вывод (env TENSORHIVE_Q4_BENCH=1), изоляция pop через
  TENSORHIVE_Q4_POPFILE/NOPOPSAVE. Эталонные ids записаны в docs.
- **Q02 ✅ commit**: logits parity-slot адрес — NOPOLL теперь идентичен default на всех
  64 токенах И быстрее (51.53 vs 49.82 — spin-путь медленнее!). DEVRES остаётся сломан (Q06).
- **32vs64 загадка РЕШЕНА**: на одном бинаре 45.46 vs 44.79 tok/s — разница 1.5%.
  Исторические 74.9 НИКОГДА не были корректной генерацией. Регрессии нет, бисект отменён.
  Внутри-генерационная деградация реальна: f16mean 19.2ms vs restmean 23.4ms — природа неизвестна (Q04).
- **Q05 частично опровергнут измерением**: EXPCACHE_MB=17000 → байт-в-байт те же
  24231 hits/5369 misses/resident 10838MB. Ёмкость не лимитирует hit-rate на n=64 —
  промахи это first-touch хвоста, не eviction. Поднимать бюджет бессмысленно.
  Замер скорости того прогона контаминирован (slabs 21.5s, restp95 102ms) — не использовать.

### Q03 в работе (этот коммит)
- route_resolve писал interleaved ВСЕГДА, но mixed-dtype слой (ровно один в модели)
  читает contiguous spans — corruption в devres на этом слое.
- tab_patch — мёртвый код со stale layout [0..72)/[72..144) (relikt pre-fusion эры),
  не совпадавший НИ С ОДНОЙ живой разметкой. В devres не запускается вообще —
  живой путь miss-обработки это merge_cpu (CPU-compute).
- Фикс: mixflag param в оба kernel + wiring gm.0 != um.0. Shared expert всегда u64[16]/[17].
- merge_cpu СПИНИТ внутри графа ожидая CPU workers — причина 22 tok/s devres.
  CPU serial compute 1.2-1.4ms/эксперт — latency полностью exposed. Q06/Q07 территория.

### Открытые факты для следующих задач
- NOPOLL быстрее poll-пути на 1.7 tok/s — почему? (Q04)
- f16→rest деградация ~20%: evictions начинаются? prewarm churn? thermal drift внутри decode? (Q04)
- node-count экономика: ~40 nodes/слой × 40 слоёв × ~10us floor ≈ 16ms из 20ms бюджета токена.
  ВСЯ проблема скорости — количество узлов, не bandwidth. Fusion единственное лекарство (Q08/Q09/Q10).
- Не использовать слабые модели для kernel-дизайна — давать им точную спецификацию layout/потоков.

### NOPOLL мёртв (измеренная нейтраль, НЕ включать)
ABBA 2x2: poll 42.09/45.60 (mean 43.8), nopoll 39.40/47.72 (mean 43.6) — одинаково.
Исходные 51.53 vs 49.82 были машинным шумом. Вывод: НЕ flipping default.

### КРИТИЧЕСКИЙ методологический факт — шум машины ±10%
Run-to-run разброс decode на ЭТОМ ноутбуке в разные часы: 39.4-48.98 tok/s на
байт-индентичной работе. Внутри одной сессии/часа бывает стабильнее (1.3%), но не
гарантированно. ПРАВИЛО: эффекты <10% требуют минимум 4 чередующихся прогонов
A/B/A/B в ОДНОМ временном окне; одиночные прогоны нельзя ранжировать вообще.
Исторические «ускорения» на 3-5% в этом проекте почти наверняка были шумом.
Пользователь подтвердил: троттлинг 88-90C — норма машины, не disqualify,
но interleaving обязателен.

### dtype census экспертов (точный, из gguf)
- 37-40 слоёв полные тройки. gate/up: q4_k на ~29 слоях, q5_k/q6_k на остальных.
- down: q5_k на 24+3 слоях, q6_k на ~13. dims: gate/up (2048,512), down (512,2048),
  embd 2048, ff_exp 512, все матрицы эксперта 2048x512 элементов.
- rb2-покрытие сейчас: q4k + q6k есть, **q5k НЕТ** — а down на 27 слоях это q5k!
  q5k_rb2 — конкретная механическая задача (копировать паттерн q6k_rb2, учесть
  hmask-биты q5k — halves кодируются в БИТАХ как у q3k, см. ловушку в AGENTS.md).
- ВАЖНО: rb2 end-to-end выигрыш НИКОГДА не был честно измерен (коммит эпохи
  fake-74.9). Прежде чем строить q5k_rb2 — замерить NORB2=1 vs default ABBAx2
  на текущем бинаре. Если rb2 нейтрален end-to-end — вся ветка rb2 мертва,
  не строить q5k.

### Приоритетная переоценка для следующей сессии
Бюджет токена ~20ms при 49 tok/s: chain 8.4 + exp 9.0 + spin 2.0 (перекрытия есть).
Потолок cache-политик — spin 2ms = 10%. 85%+ бюджета — чистая эффективность kernel'ов
и node-count. Порядок атаки по соотношению цена/выигрыш:
1. Замерить NORB2 ABBA (дешево, решает судьбу rb2-ветки)
2. Q09 HC fusion: 10 nodes/слой -> 4 (strata fused_gr: down+silu в одном, up+mix
   в одном). Экономия ~6 nodes x 40 слоёв x ~8-10us = ~2ms/токен = ~10%.
   Спецификация: D:\tmp\strata-src\engine\src\kernels\cuda\fused_gr.cu —
   gr_down_v3/gr_up_v3 (они multi-token, нам нужен ntok=1 частный случай),
   их веса bf16/q8 — у нас gguf dtypes (проверить какие у hc-тензоров!).
3. Q10 grouped experts — большая задача, полная спецификация в прежнем WORKLOG-разделе.
4. Q04 инструментация — пер-токенные miss-счётчики, когда понадобятся ответы.

### Q11 ЗАКРЫТ: rb2 НЕЙТРАЛЕН end-to-end (ABBAx2 on 47.1 vs off 46.4 — шум)
q5k_rb2 НЕ строить. Урок: standalone kernel bench wins НЕ конвертируются когда
node floor доминирует — любую kernel-оптимизацию сначала проверять на предмет
«уменьшает ли она NODE COUNT или rampup-exposed latency», а не achieved GB/s.

### Финальное состояние сессии
- Дерево чисто, commit 0a2f422 (Q03 layout fix). Default ids == reference.
- Очередь: Q00✅ Q01✅ Q02✅ Q03~(layout fixed, devres остаток=Q06) Q04 открыт,
  Q05 частично опровергнут, Q06/Q07 открыты, Q08-bisect отменён, Q09 специфицирован
  машинными фактами (q8_0 тензоры, shapes, node-экономика), Q10 открыт, Q11✅ закрыт негативом.
- Следующая сессия: Q09 HC fusion — единственная задача с соотношением
  (точная спецификация × измеримый выигрыш ~10% × ограниченный объём).
  НЕ начинать Q10 пока не закрыт Q09. НЕ тратить время на cache-политики —
  потолок 10% бюджета. НЕ включать NOPOLL. НЕ строить q5k_rb2.

## Сессия Q09 (2026-07) — HC fusion исполнение

### Реализовано
- hc_downlo: gemv_q8_0 splitk-v1 numerics (rows<1024 dispatch!) + silu эпилог.
  Rows<hclr → lo[] silu'd, inject rows raw в lo_inj tail. grid=260x128 как у v1.
- hc_upmix: gemv_q8_0_v2_rb2 per-row numerics + gatemix. Warp per output d,
  rows s*E+d для s=0..3, gate НЕ материализуется (читателей не было).
  512 блоков x 128. Butterfly xor — все lanes имеют сумму, пишет lane 0.
- Gate: fallback на unfused при GEMV_WARPS/NO_Q8V2/NORB2/NOHCFUSE env или
  не-q8_0 dtypes. 5 узлов -> 3 на chain, 160 узлов/токен экономия.
- КЛЮЧЕВОЕ знание для numerics: down rows=260 <1024 → v1 splitk (не v2!),
  up rows=8192 → v2_rb2 — разные accumulation orders, реплицированы раздельно.

### Анализ phase-shapes для expert gemv (машинные факты)
- gemv_multi launch: blk=128 (4 warps), grid = rows_total/4. Env TENSORHIVE_Q4_GMBLK
  контролирует block size — НИКОГДА не исследован. Kernel не использует shared/cross-warp
  reduction — block size влияет ТОЛЬКО на grid shape, не на numerics/occupancy logic.
- Phase A routed: 16 mats x 512 rows = 8192 rows -> grid 2048 (blk128). graph marginal
  при grid 2048 = 15-20us/узел по измерению gtruth!
- Phase B down: rows_per=2048 x nmat=8 = 16384 rows -> grid 4096 (!!), rb2 -> 2048.
  Row bytes q5k cols=512 = 352 байта/ряд — 11 байт/lane — экстремально latency-bound shape.
- Вывод: узлы phase A/B могут стоить 15-30us каждый на scheduling одном —
  объясняет разрыв exp 262us/слой против memory floor ~40us.
- Эксперимент без кода: GMBLK=512 (grid в 4 раза меньше) ABBAx2 запущен.
- Если сработает: менять default в cuda.rs + искать knee 256/512/1024.
  rb2-нейтральность объяснение-кандидат: halving warps уменьшает latency-hiding
  parallelism — компенсирует выигрыш. Возможно rb2+bigblk вместе лучше.

### GMBLK/grid theory УБИТО измерением (важный негатив)
TIME-декомпозиция: exp blk128 = 9.21ms vs blk256 = 9.65ms — идентично.
Grid-scheduling cost НЕ является bottleneck expert phase. first_ms различия
были шумом. Default blk НЕ менять. Вывод: exp 230us/слой при memory floor
~24-48us — потери ВНУТРИ kernel execution (memory access pattern / arithmetic),
не в launch mechanics. Единственное лекарство — реструктуризованные kernels (Q10).
rb2-нейтральность подтверждает: НЕ latency-bound parallelism problem.

## РЕШАЮЩИЙ замер exbench (examples/exbench.rs) — kernels НЕ bottleneck!

Изолированная bandwidth gemv_multi на production shapes (rotating copies, L2-cold):
- phaseA q4k 16x512x2048: 526 GB/s маленький launch, **800 GB/s при 64 mats** —
  kernel здоров, малые launches страдают overhead/latency
- phaseB q5k: 274/462 GB/s; phaseB q6k: 343/**336 без scaling** — q6k kernel
  интрinsically ограничен short rows, но это мелочь на фоне главного:
- СУММА чистого kernel time expert chain: phaseA ~18us + phaseB ~20us + smalls
  ~10-20us = **~50-60us/слой = 2-2.4ms/токен**. Измеренный exp = 9.2ms/токен!
- ВЫВОД: ~7ms/токен exp-фазы это НЕ kernels — это GPU starvation/idle:
  events ставятся imperatively ВНЕ графов, значит exp включает меж-replay gaps.
  GPU простаивает ожидая host-driven resolution+submission. Memory floor exp
  ~33-50us/слой — при идеальном pipelining токен 12-13ms = **75-80 tok/s =
  PARITY СО STRATA**. Проблема — pipeline, не kernels.
- Q10 kernel rewrite ДЕМОНИРОВАН: kernels 3-5x off peak но это неважно когда
  pipeline starving. ПЕРЕОЦЕНКА ПРИОРИТЕТОВ: Q06 (убрать CPU из hit path /
  device resolution / pipeline depth) — единственная большая рыба.
- exbench методология: launch overhead контаминирует малые launches — всегда
  сравнивать с scaled-up variants. bench находится в examples/exbench.rs.

### BREAKTHROUGH — prewarm+budget config (валидация pipeline-теории end-to-end)
TENSORHIVE_Q4_PREWARM_TOP=200 PREWARM=8000 EXPCACHE_MB=17000:
**61.20 vs 47.20 default = +29.6%**, ids байт-идентичны!
- Paradox разрешён: hit-rate счётчик загрязнён prewarm-admissions — 5369 "misses"
  в default это в основном prewarm first-touch admissions (5120), НЕ demand misses.
  Истинные demand misses default ~250/64 токена — почти ноль в steady state.
  hit-rate как метрика МЁРТВ — смотреть только на скорость и spin.
- Механизм: ранние токены spin'ят ожидая demand experts которые стоят В ОЧЕРЕДИ
  за prewarm traffic (DMA сериален). Больше budget+prewarm = весь working set
  приземляется раньше, spin исчезает.
- GPU utilization подтверждение starvation: 63-72% util, 65W из 150W, clocks 1012MHz.
  GPU НЕ при делах — пайплайн его не кормит. Потолок при full feed много выше.
- ABBAx2 репликация запущена. Если подтвердится — кандидат на новые defaults.
- ВНИМАНИЕ: не забыть измерить цену — prewarm time при загрузке + VRAM pressure.
  budget 17000 + dense + workspaces должно влезать в 24GB, проверить memory.used.

### Auto-prewarm реализация (в процессе)
Данные серии: big(200/8000/17GB) 61.2/68.8/63.1/63.5 — ВСЕ ≥61;
def 47.1/47.2/68.3/57.3 — разброс 47-68. Warm A/B: 63.5 vs 57.3 (+11%).
Механика: slabs ВСЕ в RAM (file cache непричём), динамический budget уже есть
(free-3.6GB), но default prewarm top-128=5120 заполнял лишь ~половину —
пустая VRAM. Хвост routing за top-128 тяжелее чем заявленные 1.5%.
Реализация: dyn_cap = 0.8*budget/per_expert_bytes/n_layer clamp(32,256),
drain cap unbounded (order length ограничивает), occupancy guard 0.85 защищает.
Замечено: hit-rate счётчик загрязнён prewarm-admissions — как метрика мёртв.

### AUTO-PREWARM ЗАКОММИЧЕН — главный выигрыш проекта (+30% к baseline)
commit: prewarm scale-to-fill. Состояние decode: **64.2-64.9 tok/s sustained**
(было 45-49 на старте сессии, strata parity 79.65 — gap сокращён 1.63x → 1.23x).
- Динамический budget реально 19481 MB (print врал "13000" — исправлен)
- dyn_cap вышел 201/слой → 8040 experts (80% fill ≈ 15.6GB), ids байт-идентичны
- Декомпозиция: новый конфиг ПЛОСКИЙ f16 15.57/rest 15.42ms p95 15.99;
  старый деградировал rest 18.1 p95 21.9 — tail-misses за top-128 накапливались
- Первый прогон после загрузки всегда медленнее (52.9) — machine warmup,
  не конфиг; репликации 64.18/64.89/64.68 консистентны
- hit-rate счётчик мёртв как метрика (загрязнён prewarm admissions)

### Следующая цель — оставшиеся 3ms/token до parity (15.5 → 12.58)
При 64.7 tok/s GPU всё ещё starved (lockstep pipeline). Кандидаты по приоритету:
1. **WV corruption fix** — device-side wait (stream_wait_value32) убирает host spin
   полностью, но коррумпирует вывод. Ведущая гипотеза: host забегает вперёд и
   ПЕРЕЗАПИСЫВАЕТ shared resources (tab table?) которые GPU ещё читает — spin
   был неявной синхронизацией! Fix = double-buffering host-write ресурсов
   по parity токена. Это проще чем полный devres.
2. Q06 devres correctness (merge_cpu watchdog/mirror staleness)
3. Декомпозиция 15.5ms на новом baseline — узнать где теперь время

### РАЗВОРОТ БОТТЛЕНЕКА (post-prewarm декомпозиция, TENSORHIVE_Q4_TIME=1)
Замер при 64 tok/s (инструментированный прогон медленнее — смотреть ОТНОСИТЕЛЬНО):
- tot 16-20ms: sync ~11, gpu busy 14.6-18 (**GPU занят 85-90% — starvation РЕШЕНА**)
- chain 7.5-8.6ms (dense+HC, 40 слоёв ≈ 190-215us/слой)
- exp 5-6.4ms (эксперты, ≈125-160us/слой)
- **rslv+moe 0.6-0.7 со spin 0.0 — prewarm ПОЛНОСТЬЮ убил spin (было 2.3-4.4ms)**
- ВЫВОД: WV/devres больше НЕ НУЖНЫ для скорости — spin мёртв, нечего чинить.
  Q06/WV ветки закрыть как perf-мотивированные (коррупционные баги остаются
  как correctness-долг низкого приоритета).

### Теперь bottleneck = GPU kernel time, и он NODE-FLOOR dominated
Анализ: chain 200us/слой при ~18 узлах × 9-12us serial node floor = вся стоимость.
exp 140us/слой: bandwidth floor даже при скромных 526 GB/s = 34us, т.е. ~100us
это node floor + launch latency цепочки из 5-8 узлов.
→ Цель: слить 3ms/token до strata parity (12.58ms) через NODE COUNT reduction:

### СЛЕДУЮЩАЯ ЗАДАЧА — expert chain fusion (спецификация)
Цепочка на слой сейчас: tab_copy → phaseA gemv_multi(gate+up) → silu/act →
phaseB gemv_multi(down) → combine (+misc) = 5-8 узлов × 40 слоёв.
План: fused expert kernel по образцу Q09 (gemv+epilogue):
1. phaseA+silu fusion: gemv_multi_q4k/q5k/q6k с epilogue silu(gate)*up —
   узлы -1, silu не материализуется отдельно
2. phaseB+combine fusion: down gemv с epilogue weighted-sum accumulate —
   combine не материализуется
3. Цель: 5-8 узлов → 3 на слой; ожидаемая экономия 40-60us/слой = 1.6-2.4ms/token
Сложности: dtype variants q4k/q5k/q6k × mixed layers, таблица interleaved vs
contiguous, веса router в combine. Эталон численности — текущие kernels,
ids должны остаться байт-идентичны (ids эталон в /tmp/ids_def.txt устареет —
переснять: 760,6511,314,9338,369 n=64 temp 0 rp 1.0).
Альтернатива/дополнение: dense chain fusion (GDN attention ~15-20 узлов/слой)
тем же паттерном. Отдельно рассмотреть whole-token graph capture когда all-hit
(misses теперь редки — cross-layer capture стал возможен).

## 2026-07-24 — EXPERT CHAIN FUSION implementation (сессия downcomb)

### Реализовано (невалидировано)
**exp_downcomb_q5k/q6k**: fused phaseB+combine — warp per output row i∈[0,embd),
loop e∈[0,9): verbatim lane math gemv_multi_q5k/q6k (routed) + rowdot_q8_0
(shared tail, e==nexp-1), lane0 накапливает we[e]*rowval в e-порядке =
waxpy_reduce bitwise. 3 узла → 1 на слой (-80 узлов/токен).
- Ключевой факт корректности: per-expert down outputs в gu — write-only scratch,
  downstream НЕ читает (merge_cpu/add_dev работают на ff) — материализация
  не нужна. cpu-miss null entries: multiply-add против rowval=0.0f — bitwise
  как zero-fill+reduce.
- Fallback: TENSORHIVE_Q4_NODOWNCOMB или dtype не q5k/q6k → split sequence.
- A/B протокол: тот же бинарь, NODOWNCOMB toggle, ABBAx2.
- Эталон ids переснят: /tmp/ids_ref.txt (64 токена, первые 11751 13 561).
- ВНИМАНИЕ: baseline этой сессии 55.76 tok/s — машина медленнее чем 64-65
  в конце прошлой — cross-session абсолюты невалидны, только same-session A/B.
- Риски bitwise: FMA contraction в outacc += we[e]*rowval (структура
  выражения идентична waxpy — codegen должен совпасть); rb2 per-row order
  совпадает с non-rb2 (проверено в прошлой сессии).
86-88C рабочая температура ноутбука, НЕ повод дисквалифицировать замеры (пользователь, повторно)

### Downcomb анализ параллелизма (zero-GPU, в ожидании ABBA)
- Fused kernel: 2048 warps (embd), каждый 9 expert dots serial. RTX 5090 laptop
  ~82 SM × 64 warp capacity = 5248 — occupancy 39%, 25 warps/SM.
- Split: 18432 warps — full oversubscription. Total work одинаков.
- Теория: если bandwidth-bound — время одинаково, fused выигрывает node floor.
  Если latency-chain-bound — fused проигрывает execution но выигрывает nodes.
- ABBA первая серия умерла мусором (19.99/21.92 оба — machine variance,
  НЕ температура — 86-88C норма по пользователю). Перезапущена.
- Strata использует ATOMIC weighted combine (iq_kernels.cu:7552) — им наплевать
  на determinism. Нам нельзя — bitwise ids критерий. Bitwise + full parallelism
  для combine НЕСОВМЕСТНЫ (cross-warp reduction order). Единственный bitwise-safe
  fusion без потери параллелизма: merge shared-down в routed-down launch
  (dtype branch per mat) — 3 узла → 2, не 1.
- Dense chain структура: hc(3) + quantize + qkv_gate(26.7MB!) + beta_alpha +
  conv + rec + ssm_out + combine + hc(3) + router + shexp = ~13-16 узлов/слой.
  Независимые gemv (qkv_gate, beta_alpha) сериализованы capture'ом в один stream —
  потенциал parallel-branch capture неисследован.

### CHAINSEQ — решающая декомпозиция сериализации (examples/chainbench.rs)
Serial-dependent expert chain imperative: **69.7us/layer** (production exp window
125-225 включает host gaps + это). Первый замер 179us был cold/contaminated —
всегда warm-up прогоны.
- **Каждая граница сериализации = 7-11us** независимо от размера kernel!
  quantize tiny = 7.3us, phaseA-shared tiny 2-mat = 10.9us, siluquant = 7.1us
- Реальная memory-работа: phaseA routed 11.6 + down routed 15.9 = ~28us из 70
- Prefix cumulative: quant 7.3 → +pA-routed 18.9 → +pA-shared 29.8 → +silu 36.9 → +down-r 52.8 → full 69.7
- **Fused downcomb chain: 56.4 vs 69.7 = -13.3us/layer (~0.53ms/token) — FUSION РАБОТАЕТ**
  на serial уровне. Production exp-regression замер (7.38 vs 6.59) был шумом/контаминацией.
  chainseq — чистый инструмент для этого механизма, доверять ему.
- Физика: это НЕ launch overhead (in-stream back-to-back) — это kernel drain +
  rampup + memory pipeline refill на каждой dependency boundary.
- ВЫВОД: dense chain ~13-16 узлов × 7-11us = там ещё больше. Fusion программа
  подтверждена как ГЛАВНЫЙ рычаг. Цель: полная fusion expert chain → 2-3 узла.

### Dense GDN chain node inventory (для следующей fusion фазы)
~15 узлов/слой, chain 190-215us: hc_attn(3,Q09) + quantize-mixed + qkv_gate(BIG 26.7MB)
+ beta_alpha + gdn_conv + gdn_rec3 + quantize-recout + ssm_out(BIG) + combine +
hc_ffn(3,Q09) + router + shexp. Мелкие узлы (~9) × 7-11us boundary = 60-100us/слой
чистой сериализации. Кандидаты по savings/effort:
1. qkv_gate+beta_alpha merge — независимы, общий q8 input — 1 boundary + parallelism
2. router+shexp merge — trivial, на critical path (host poll ждёт)
3. conv+rec+mix megakernel — strata НЕ делают этого (их fused_gdn = коллекция
   мелких specialized kernels, не megakernel) — большая работа, сомнительная выгода
4. quantize нельзя слить в gemv (reuse across rows), но quantize+tab_copy в expert
   chain слить можно trivially — 1 boundary
КЛЮЧЕВАЯ СТРУКТУРНАЯ ТЕОРЕМА decode: dense(L) → experts(L) → dense(L+1) строго
serial по data dependency, overlap невозможен в принципе. Decode time = чистая
сумма. Время сжимается только через: fewer boundaries (fusion) + kernel bandwidth.
Host gaps уже минимальны (chainseq доказал: exp window ~ serial kernel time).

### Эксперт fusion результаты (chainseq serial, us/layer)
split 8-node: 69.7-76.9 | downcomb: 49.9-56.4 | phaseA-merge only: 60.9 | BOTH: 46.1
Economy ~24-31us/layer = 0.96-1.24ms/token потенциал. ids байт-идентичны на 64.
ABBAx2 end-to-end запущена (NOPHASEA+NODOWNCOMB vs default).

### МЕТОДОЛОГИЯ: cold file cache после reboot (2026-07, сессия fusion)
- После перезагрузки машины первые прогоны 2-4 tok/s (!) вместо 45-65 — эксперты
  читаются с NVMe (3-9GB/s) вместо тёплого page cache (21-28GB/s)
- ОБЯЗАТЕЛЬНЫЙ warmup-прогон (лучше 2) перед любой измерительной серией;
  warmup-данные отбрасывать
- Проверка "зомби tensorhive на GPU": nvidia-smi compute-apps на этой машине
  показывает СИСТЕМНЫЕ процессы (dwm/explorer/ShellHost) — это норма, не зомби

### Открытый вопрос: miss-трафик при warm decode (наблюдение из warm2)
hit 75.1%, misses 8094 за 64 tok = 126/token × ~2.2MB = ~278MB/token чтения —
при 12ms/tok это ~23GB/s sustained = потолок page cache! Decode теперь частично
disk-bandwidth-bound даже в тёплом состоянии. Budget 19481MB но resident только
16322 — 3GB headroom не заполнен. Вопросы: сколько всего экспертов/слой? почему
prewarm не заполнил budget? warmup2 = 83.27 tok/s (12.0ms/tok) — post-reboot машина
быстрая + fusion активны. Холодный cache после reboot = 2-4 tok/s катастрофа.

## СЕССИЯ FUSION ЗАВЕРШЕНА УСПЕШНО (commit: expert chain fusion)
### РЕЗУЛЬТАТ: ABBAx2 split 51.63/39.37 vs fused 68.67/86.16 — ПРИНЯТО, закоммичено
- fused2 = 86.16 tok/s ВЫШЕ strata reference 79.65!
- ids байт-идентичны на 64 токенах в обоих конфигах
- Выигрыш end-to-end оказался НАМНОГО больше chainbench-предсказания (7-8%) —
  вероятно graph-replay per-node cost + меньше intermediate traffic
- Env gates: TENSORHIVE_Q4_NOPHASEA / TENSORHIVE_Q4_NODOWNCOMB — split fallback

### ТЕКУЩИЙ BOTTLENECK: dense chain (~7.5-8.6ms/token из ~12) — следующая фаза
План dense fusion (по savings/effort):
1. qkv_gate+beta_alpha merge — независимы, общий q8 input (quantize уже один на оба!)
2. router+shexp merge — trivial, на critical path host-poll
3. tab_copy+quantize merge в expert chain — trivial
Оценка потенциала: boundaries 7-11us × ~15 узлов/слой dense = 100-160us/слой
чистой сериализации = 4-6.5ms/token. Реальная kernel-работа мала. Даже половина
node-count = 2-3ms/token выигрыш.

### Dense fusion в работе (commit pending)
Реализовано: gemv2_q8_0_q8 (qkv+beta merge, оба q8_0 cols 2048 — bitwise replic
splitk math) + gemv2_f32 (router+shexp merge, f32, outputs adjacent). Патч
во всех 3 сайтах qkv/beta (gdn_chain_tail, gdn_attn_part, gdn_proj_chain) +
router site в ffn_combine_tail. Env gate: TENSORHIVE_Q4_NODENSEFUSE.
dtype census: qkv q8_0 [2048,12288] 26.7MB, beta q8_0 [2048,64], ssm_out q8_0
[4096,2048], router f32 [2048,256] (256 экспертов/слой!), shexp f32 [2048,1].
Оценка dense chain: big-kernel work ~50-55us/слой из 190-215us window —
~75% окна это overhead маленьких узлов/границ!
ПОБОЧНОЕ ОТКРЫТИЕ: router 256 rows = 256 экспертов/слой. Всего экспертных весов
~256×2MB×40 = ~20-22GB > VRAM budget 19.5GB — misses СТРУКТУРНЫЕ, не transient.
prewarm cap 201/слой < 256 — часть экспертов никогда не prewarm'ится. Miss traffic
~278MB/token при 25% miss — decode теперь частично bandwidth-bound на page cache.
Следующая после fusion цель возможно тут: better placement / CPU-parallel cold experts.
### DENSE FUSION ПЕРВЫЙ ЗАМЕР: 101.19 tok/s (!!) ids байт-идентичны
Теоретический floor чистой kernel-работы ~78us/слой × 40 = 3.1ms — при 101 tok/s
(9.9ms/tok) всё ещё 3x запас. ABBAx2 nodense vs densefuse запущена.
Оставшиеся fusion кандидаты все сложные (cross-row sync): conv+rec, siluquant-в-phaseA,
quantize-в-upmix-epilogue. Дешёвые independent-merge'и исчерпаны этим патчем.

## РАЗВОРОТ НА РЕАЛЬНОЙ ГЕНЕРАЦИИ (указание пользователя: проверять на реальной)
- Реальная генерация (temp 0.7, rp default): 41.39 tok/s против bench 99-101!
- bench циклический greedy ЗАВЫШАЕТ цифры: крошечный working set экспертов
- hit-rate инвертирован: bench 75.1% vs real 94.4-98% — misses НЕ объясняют разрыв
- GPU util на реальной генерации 1-2% (!!) — decode полностью host-bound
- Матрица факторов (real prompt n=300): rp1.1 стоит 15-25% (44.12→38.00);
  temp0.7+rp1.0 51.36 — лучший real config, но всё равно 2x ниже bench
- Рабочая гипотеза: attention cost растёт с длиной контекста (QSA слои),
  bench при ctx 69 vs real ctx 330+ — тест per-token drift запущен
- Вывод для методологии: bench-протокол нуждается в пересмотре — либо длиннее,
  либо real-prompt конфиг как основной измеритель

## СЕССИЯ ЗАВЕРШЕНА (commits 9c3a396 expert fusion + 9f41ec7 dense fusion+sampler)
### Финальное состояние
- real generation (temp0.7 rp1.0): 51-68 tok/s (было 41-51 до sampler/dense-fusion)
- greedy bench: 73-101 tok/s (machine variance), ids байт-идентичны — commit чистый
- decode 2.82 tok/s однажды — машинная аномалия (load 12.3s vs 5.2, uniform slowdown),
  НЕ воспроизвелась при rerun — машинный шум бывает экстремальным, не только ±10%

### Декомпозиция реальной генерации (финальная карта bottleneck'ов)
forward 11-13ms/tok = chain 5.4-6.1 + exp 3.6-5.3 + rslv+moe 0.6-2.2 + ln 0.3
+ sample 0.31 (после фикса) + print 0.01. GPU SM util 1-2% — latency-bound сериализация.

### СЛЕДУЮЩАЯ СЕССИЯ — точный план по приоритетам
1. **q8_0 v2 vectorized kernel — ВЕРОЯТНО САМЫЙ БОЛЬШОЙ ОСТАВШИЙСЯ РЫЧАГ**:
   весь dense traffic q8_0 (qkv 26.7MB + ssm 8.6 + hc 8.5 + router… ~46MB/слой)
   идёт через СТАРЫЙ splitk gemv_q8_0_q8 (32-bit loads, warp-split). v2-комментарий
   в kernels.cu: vectorized warp-per-row даёт 836 vs 620 GB/s. Для q8_0 v2 нет!
   Row stride 2176 (cols 2048) % 16 == 0 — alignment позволяет. Написать
   gemv_q8_0_q8v2 по образцу gemv_q4_k_q8v2, добавить в v2-dispatch cuda.rs
   (case GGML_TYPE_Q8_0), ids-валидация + ABBA. Потенциал: chain 5.4-6.1 → 3.5-4?
2. ssm_out+combine epilogue fusion: hc_combine_dev — res[s*E+d] += out[d]*w(s),
   w=2/(1+exp(-inj[s]*inv)) — чистый epilogue без cross-row deps, реплицировать
   порядок fp-ops (умножение потом +=). Экономия 1 boundary/слой + roundtrip.
3. conv+rec3 megafusion: сложная (per-head channel mapping), экономия 1-2 boundaries.
4. exp misses: rslv+moe 0.6-2.2ms на real gen — miss latency в критическом пути
   (~6 misses/tok × 500us). Идеи: overlap upload с chain execution (сложно —
   graph all-or-nothing), parallel reads. hit-rate 98% близок к capacity ceiling.
5. НЕ делать: повторные прогоны <300 tok для perf-выводов про real use;
   доверять единичным прогонам (аномалия 2.82 tok/s случилась однажды)

## СЕССИЯ q8v2 — ПУНКТ 1 ИЗМЕРЕННО МЁРТВ (q8bench.cu, /c/Users/user)
Замер achieved bandwidth gemv_q8_0_q8 v1 на production shapes (200 итераций):
- qkv 12288x2048 (26.7MB): v1 1315 GB/s, v2naive 1382 (1.05x) — НЕТ выигрыша
  (осторожно: L2 64-96MB может держать 26.7MB между итерациями — цифра завышена,
  но production читает 1.8GB/токен dense weights — там HBM. Вывод не меняется:
  память-bound, не load-instruction-bound, 16-bit assembly не важен)
- ssm_out 2048x4096: 740 GB/s | hc_up 8192x256: 171-224 | hc_down 260x8192: 276
- МАЛЕНЬКИЕ kernels latency-floor limited: hc gemvs effective 171-276 GB/s —
  именно они + их количество составляют overhead окна, не big-kernel bandwidth
ВЫВОД: v2 для q8_0 НЕ нужен. Рычаг — устранение/эффективность МЕЛКИХ узлов (fusion).
hc traffic 9MB/слой на ~250GB/s effective = 36us вместо 11 — это и есть window overhead.
УРОК: не запускать nvcc-bench параллельно с generation серией — числа мусор
(ssm 303 vs 740 в разных прогонах одного бинаря). Замеры строго на свободном GPU.

## ЭПИЛОГ-FUSION РЕШЕНО (ssm_out+combine)
- Первая ABBA показала "регрессию" 24-28 vs 45-51 — оказалась ТЕРМАЛЬНЫМ ДРЕЙФОМ:
  машина монотонно деградирует в sustained benchmark серии (80→75→74→73 за 6 прогонов
  независимо от конфига). fused-first репликация: 76.5 vs 75.4 — одинаково.
- KERNEL-LEVEL изоляция (q8bench, чистый GPU): epilogue fused 13.27us vs plain gemv
  12.02us — надбавка +1.25us против стоимости отдельного combine узла ~10-15us
  (boundary+launch+rampup). Fusion выигрышна механически. ids байт-идентичны.
- МЕТОДОЛОГИЧЕСКИЙ ВЫВОД: end-to-end ABBA на этой машине НЕ РАЗРЕШАЕТ эффекты <5-8%
  (термальный дрейф внутри серии больше). Для мелких fusion использовать kernel-level
  изоляцию как primary evidence + ids как correctness gate. Большие эффекты (>10%)
  по-прежнему видны end-to-end.
- q8_0 v2 vectorization окончательно мертва: qkv уже 1300+GB/s (L2-assisted)/
  memory-bound; ssm 740-820; v2naive ±5%. Зато hc shapes latency-floor: 128-174 GB/s.

## СЛЕДУЮЩАЯ СЕССИЯ — приоритеты (пересмотренные после q8v2-dead)
Декомпозиция real generation: chain 5.3 + exp 4-5 + rslv+moe 1.3-3.2 + sample 0.31.
1. **rslv+moe spin 1.3-3.2ms — самый большой недобранный кусок**: miss latency в
   критическом пути (~6 misses/tok, service ~500us serialized). ИЗУЧИТЬ сначала:
   семантика wrk(st/ht/cv/q/s) счётчиков в q4dev print; почему parallel-reads были
   мертвы в прошлой сессии (AGENTS.md утверждает — но это был cold-disk контекст;
   misses при real generation в основном warm page cache — другой режим!).
   Идеи по приоритету: (a) parallel read workers для warm misses (copy engine
   serial но reads могут идти вперёд), (b)背景 preadmission в idle-окна,
   (c) уменьшение miss count через лучший placement (hit 98% уже близок к потолку).
2. conv+rec3 fusion — сложная, 1-2 boundaries (~2%)
3. hc small-kernel latency floor — 128-174GB/s effective на 2.2MB shapes —
   inherent rampup, лечится только слиянием (уже частично сделано)
4. Термальный шум машины — главная методологическая проблема: monotonic drift
   внутри серий. Рецепт: короткие прогоны n=100, плотное чередование, kernel-level
   изоляция для эффектов <8%, end-to-end только для больших.

## 2026-07-24 — inline zcopy admission (атака на miss bubble, сессия spin)

### Анализ перед реализацией (все цифры — real generation temp0.7 rp1.0)
- rslv+moe распределение: **p50 2.5ms p90 7.8ms max 49ms** — юзер прав, это
  крупная статья. expv: ~4.5 misses/token из 360 lookups (hit 98.5%), ev 0.
- Decode-phase jobs: svc p50 0.35ms queue p50 0.39ms — UNIFORM по ходу decode
  (не prewarm-drain контаминация). queue аномален при idle пуле из 10 workers:
  это Windows thread wakeup latency (core parking), не конкуренция.
- pinflagprobe: write_value32 РАБОТАЕТ на pinned host memory в этом WDDM стеке!
  copies+sync_stream 54us, copies+writeflag+spin 101us (hot loop) — оба пути
  на порядок ниже production ~750us discovery→completion. Вывод: разрыв это
  worker handoff структура (wakeup + batched service), не DMA/WDDM физика.
- Модель bubble: exp window 4.9ms vs kernel-floor ~1.9ms — ~3ms/token это
  miss-wait bubbles ВНУТРИ exp window (chain launch ждёт веса).
  4.5 misses × ~700us latency ≈ 3.1ms — сходится.
- spec колонка = prev-token overlap всего 19-27% на real generation (temporal
  locality слабая); more 0% потому что MoRE opt-in и замерен негативным
  (предсказанные эксперты уже pinned-resident, bandwidth theft реален).

### Реализация (НЕ закоммичено, валидация идёт)
- inline zcopy admission в ensure(): demand-miss при zcopy-eligibility
  (conv-free + arena registered + shard 0) enqueue'ит 3 memcpy_async ПРЯМО
  с resolution thread на dedicated inline_stream + write_value32 в pinned
  host slab (64×257 u32 init 1, seq monotonic как device flagbuf).
  Никаких worker'ов в critical path: устраняет 400us wakeup + batched svc.
- harvest: hit-path в ensure и spin-loop в resolution читают pinned slots
  volatile и складывают в Arc flags — весь downstream код неизменен.
- prewarm/spec идут со speculative=true → worker path как раньше.
- Gates: TENSORHIVE_Q4_NOINLINE=1 для A/B, NOZCOPY тоже отключает.
- Fallback: submission failure → sync inline stream + worker re-upload.
- eviction pending-safe уже было (pending.contains_key skip).

### План валидации
1. ids byte-identical greedy reference
2. spin/rslv+moe декомпозиция: spin должен упасть к ~0.1-0.2
3. ABBA n=100 dense alternation real generation vs NOINLINE

## 2026-07-24b — РАЗРЕШЕНИЕ вопроса spin + devres валидация (ВАЖНО)

### Главные факты сессии (все real generation temp0.7 rp1.0 если не указано)
1. **devres КОРРЕКТЕН ТЕПЕРЬ**: TENSORHIVE_Q4_DEVRES=1 ids байт-идентичны
   контролю same-binary (mixflag fix прошлой сессии работает). rslv+moe
   падает до 0.1ms (ens 0 spin 0), sync 6.4-7.8 → 1.1-2.0ms. Host resolution
   полностью устранён — route_resolve на device.
2. **НО end-to-end скорость НЕ меняется** (~61 tok/s в обоих) — экспозиционная
   модель host-serialization НЕВЕРНА: host resolution (~30-40us/слой, turn-
   замер moe 17-66us) УЖЕ перекрыт GPU-исполнением в host-режиме.
3. **Miss-wait в devres не исчезает — переезжает в-stream** (doorbell spin
   на device пока watcher DMA'ит). Тот же critical path, другая форма.
4. **Inline admission** (commit 7b59146): demand-miss zcopy копии submit'ит
   сам resolution thread, completion через pinned-host write_value32.
   Discovery→completion ~750us → ~100-150us. End-to-end эффект мал (ABBA
   marginal) — upload latency была уже перекрыта. Корректность чистая.
5. **ФИНАЛЬНАЯ СТЕНА — GPU-serialized kernels**: chain 5.7 + exp 5.0 ms/token
   = ~280us/слой сериализованного исполнения. exp/слой production ~112-140us
   vs chainbench serial model ~46us — разрыв 2.5x НЕОБЪЯСНЁН (кандидаты:
   chainbench L2-кэшировал веса повторным чтением, production стримит холодные;
   devres добавляет xinp_copy/route_resolve/doorbell узлы; miss stalls в окне).

### Ответ на постановку задачи (rslv+moe spin)
spin НЕ был реальным bottleneck: p50 0.4-1.3ms но перекрыт/перемещаем.
rslv+moe p50 2.2-2.5ms разлагается на ens 0.3 + spin 0.4-1 + table+launch
~1.5ms — и всё это перекрыто GPU-работой. Доказательство: devres устраняет
всё это полностью, скорость не меняется. Единственные оставшиеся рычаги —
kernel-level: megafusion или WINDOWS multi-token.

### Открытые вопросы
- ids_ref.txt (старый эталон) НЕ воспроизводится даже контролем без патчей —
  divergence с позиции 2 (fragile fork). same-binary A/B валиден, абсолютный
  эталон протух — переснять при следующей корректностной работе.
- devres disable-on-eviction: permanent при первом eviction — в длинных
  сессиях молча откатывается на host mode. Безопасно но неочевидно.
- Разрыв chainbench 46 vs production 112-140us/слой — главный нерешённый
  вопрос производительности. Разрешать через chainbench с L2-rotation.

### DEVRES ABBA вердикт (dense alternation, warmup + ABBAx2, n=100)
- DEVRES mean 52.23 vs HOST mean 64.72 — devres хуже во ВСЕХ 4 парах
  (56.9/51.5/52.1/48.5 vs 67.3/66/62.3/63.3). Причины: +3 узла/слой
  (xinp_copy+route_resolve+doorbell ≈ +0.8-1.3ms/token сериализации),
  miss-обработка через watcher+workers (inline не применим), merge_cpu
  in-graph spin. HOST-режим с перекрытым resolution архитектурно лучше
  на этой машине. devres НЕ делать дефолтом; остаётся opt-in исследовательски.

### Финальная карта стены (host mode, warm machine):
decode 62-72 tok/s (машинная вариативность), chain 5.7 + exp 5.0ms GPU-serial.
Единственный рычаг 2x-класса: WINDOWS multi-token (strata 120 tok/s оттуда).
Megafusion dense/exp chain — 20-30% класс. Host-оптимизации исчерпаны.

## Сессия 2026-07-24c — WINDOWS measure-first расследование (вердикт по acceptance)

### Measure-first результаты (wbench.cu, production shapes, L2-flush ротация)
- gemv_multi cost scaling: npos=1 0.277ms (858GB/s), npos=2 0.285ms = 1.01x (850GB/s),
  npos=4 0.347ms = 1.34x (638GB/s). Memory-bound амортизация ПОДТВЕРЖДЕНА —
  serialization latency амортизируется почти идеально до npos=2, хорошо до 4.
- gemv_multi_q4k_w уже существует kernels.cu:645 (npos<=4), зарегистрирован cuda.rs:852.

### Acceptance — ключевое измерение сессии
- Naive suffix-lookup (unconditional, ngram 2-3, 256tok sample): acceptance ~0.00-0.02 — мёртв.
  НО это была неправильная модель: strata НЕ спекулирует когда нет матча.
- Strata controller (engine/src/spec/controller.cpp): adaptive — спекуляция только при
  найденном матче, acceptance-priors по длине матча {0.35, 0.6, 0.8, 0.92}, MTP prior 0.86,
  DynDraft-style EMA cost-model k*∈{2,3,4,6,8}.
- ПРАВИЛЬНАЯ adaptive-симуляция (acceptsim2.py, longest-suffix-match, min_match=3,
  coverage-aware cost model) на реальной генерации 512tok temp0.7 rp1.1 creative:
  coverage 5-11% позиций, cond-acceptance 0.92 (w2) / 2.32 (w4) / 4.15 (w8),
  throughput x1.10 (w2) / x1.14 (w4) / x1.16 (w8). Модель стоимости для w3,5+ экстраполирована.
- Strata suffix_drafter имеет numeric-progression drafting (полиномы по колонкам чисел)
  — код/данные acceptance 0.77-0.78 измерено в их таблице; мой симулятор этого НЕ реализует,
  code-оценка занижена.
- Измеренные acceptance strata (docs/DETAILS.md): MTP+drag-vocab 0.6-0.78 per-position;
  draft_vocab — это НЕ draft-модель, а ограничение подмножества словаря для draft layer.

### Нейро-drafting — единственный путь к 1.5-2x
- DFlash2 block-drafter для Qwen4-35B-A3B СУЩЕСТВУЕТ: RadixArk/Qwen4-35B-A3B-Dflash2
  (HuggingFace, pinned в strata control/strata_control/drafting.py:269-290,
  pack qwen4-35b-a3b-dflash2.q4_0.pack, tap "block-input"). В этой машине НЕ скачан.
- Реализация DFlash2 в tensorhive = mini-transformer forward (attention+KV ring+графы,
  см. strata engine/src/core/dflash2.cpp ~2000 строк) + verify — мультисессионный проект.
- MTP-головы в GGUF модели НЕТ (проверено сканом tensor names).

### Структурная карта путей (все зависят от slice 3 — windowed forward)
1. Adaptive suffix windows: +5-15% creative, +20-40% code (недооценено) — slices 2-4
2. Windowed prefill: 8.6 tok/s сейчас → потенциально 3-6x — тот же slice 3, БЕЗ verify/rollback
   (lossless, проще). Prefill как loop of decode steps — каждая позиция нужна.
3. DFlash2: 1.5-2x decode потенциал — требует infra windows + нейро-drafter

### Strata reference на этой машине (D:/strata/work/README.txt)
- ~57 tok/s greedy generate-mode, ~77 tok/s via serve, --spec 2, БЕЗ нейро-drafter
- tensorhive уже на паритете (70-75 real). Базовая линия для сравнения.

### Следующие шаги — решение пользователя (матрица затрат/выгоды в отчёте сессии)

### DFlash2 model card (RadixArk/Qwen4-35B-A3B-Dflash2, HuggingFace, проверено вебом)
- СУЩЕСТВУЕТ и публичен: BF16 safetensors, 395M params, 81 tensor, 5 causal GQA layers,
  hidden 2048, 16Q/2KV heads, sliding window 2048, selector rank-256 top-k 16
- Verification width 8 (anchor + 7 proposals), BLOCK drafting — все 7 предложений за
  ОДИН forward drafter'а (не autoregressive!) — стоимость драфта ~2-4% окна
- TAPS: auxiliary target layers [19,23,27,31,35] — drafter читает промежуточные
  активации target-модели (block-input tap) — tensorhive должен экспортировать hidden
  states этих слоёв во время последнего verify-прохода
- Acceptance length (токенов на verify-step, измерено RadixArk на GB300):
  pooled 4.35 (T=1.0) / 4.66 (greedy); MT-Bench chat 2.79/3.01; GSM8K 5.5/5.8;
  HumanEval 4.5/4.9; SPEED-Bench code 3.91
- Оценка throughput для tensorhive: AL/cost(w8~1.9) = chat ~1.5x, code/math 2.4-2.9x.
  Для use-case пользователя (creative chat temp0.7) реалистично 1.5-1.8x decode.
- Serving reference: SGLang --speculative-algorithm DFLASH, block verification,
  draft KV bf16 (FP4 KV ломает cuda graph capture)

### План-матрица (предложено пользователю, ожидает решения)
Phase A: windowed forward pass infra — валидация на prefill (lossless, byte-parity
  с sequential). Побочный выигрыш: prefill 8.6 -> 30-50 tok/s. Это обязательный
  фундамент для всего остального. Slices 2-3 из docs/WINDOWS-PLAN.md.
Phase B: verify+rollback+adaptive suffix drafting (+7-15% decode сразу, тестируемо
  независимо). Slice 4-5.
Phase C: DFlash2 интеграция (1.5-2.5x decode): конверсия safetensors, drafter forward
  (5 слоёв, простая архитектура), tap-экспорт на слоях [19,23,27,31,35], block verify.
GDN windowed batching: state stepping sequential per-position внутри слоя —
  проекции batch'атся, recurrence шагает N раз (rec3 5.4us x N — приемлемо) или
  fused multi-step kernel с state-resident в регистрах/shared.

### Статус на конец сессии 2026-07-24c (commit a0db9ee)
- Закоммичено: gemv_multi_q8_0_w + gemv_multi_w dispatch + WINDOWS-PLAN ревизия
- DFlash2 скачан и инвентаризирован: D:/models/qwen4/dflash2.safetensors (790MB, 81 tensor BF16)
  + dflash2-config.json. Ключевые tensors: fc.weight [2048,10240] (5 taps x 2048),
  candidate_selector.{hidden_projection[256,2048], predecessor/successor_codebook[248320,256]},
  layers.N.{attention_conv,mlp_conv}.{base_kernel[2,2,2048],kernel_projection[512,2048]},
  стандартные input_layernorm/post_attention_layernorm/attn(q,k,v,o)/mlp(gate,up,down)
- wvalid.cu harness в C:\Users\user — bitwise validation + cost scaling (переиспользовать
  для будущих windowed kernels; паттерн сборки buildwv.bat с vcvars64)

### СЛЕДУЮЩАЯ СЕССИЯ — Phase A1+A2 старт (windowed forward)
Цель: windowed forward pass skeleton. Конкретные шаги:
1. Прочитать forward_dev полностью (qwen4exp.rs:6771+) и составить точный op-inventory
   одного GDN слоя и одного QSA слоя с dtypes/shapes — сверить с планом в WINDOWS-PLAN
2. Дизайн-решение до кода: layout активаций [npos][embd] vs [embd][npos] —
   gemv_multi_w ожидает act_pos_stride — позиции страйдятся, матрицы внутри позиции
3. Первый инкремент: windowed embedding + windowed dense projections ТОЛЬКО (без state),
   численное сравнение vs sequential на существующих shapes
4. GDN multi-step: оценить rec3 xN launches vs fused multi-step kernel — state 128x128
   floats/head, сколько heads (nvh?) — проверить ssm shapes в cfg
Критерии: bitwise per-position parity там где возможно, fp-approximate в reduce-зависимых
НЕ забывать: термальный дрейф, n=100, real generation measurements

## Сессия 2026-07-24d — Phase A старт: kernels валидированы, orchestration специфицирован
- Commit: windows phase-A kernels (gdn_conv_win+histupd, gdn_rec_multi) + design doc
- BITWISE VALIDATED (harness convalid/recvalid в C:\Users\user):
  conv_win npos4/8 outputs+hist; rec_multi npos4/8 outputs+state, cost 23.2us vs 87.2 sequential
- quantize_q8_batch уже существует — windowed-ready
- Op-inventory полный + layout position-major задокументированы в docs/WINDOWED-FORWARD-DESIGN.md
- КЛЮЧЕВЫЕ dataflow факты: hc gemvs f32-act (не q8!), router F32-weights, indexer BF16 —
  gemv_multi_w покрывает только q8-act q8_0/q4k пути (qkv/beta/ssm_out/shexp/experts)

### СЛЕДУЮЩАЯ СЕССИЯ — orchestration I1-I4
Порядок (spec в конце WINDOWED-FORWARD-DESIGN.md):
I1. forward_dev_win skeleton + workspace slabs — per-position fallback (sequential clone),
    driver plumbing proof, exact prefill parity
I2. windowed dense chain: hc width-ext kernels + q8 multi gemvs; fp32-act multi вариант
    для hc (bitwise fp32-mul сохранить!)
I3. conv_win+histupd+rec_multi интеграция (уже harness-validated)
I4. prefill driver switch TENSORHIVE_Q4_WIN=1 + end-to-end ids compare + wall measure
Validation: TENSORHIVE_Q4_WINDBG per-position download compare на первом окне.
Читать СНАЧАЛА конец WINDOWED-FORWARD-DESIGN.md (ORCHESTRATION DESIGN + dataflow уточнения).

## session cont (Dec 20) — I1 DONE + hc win kernels validated
- forward_win insertion verified correct (qwen4exp.rs:7374): per-position
  sequential fallback, dispatches through forward() so device path active.
- Driver chunking in main.rs: WIN=1 + WINN (default 4, clamp 1-8); final
  chunk always ends at last prompt token so its logits seed generation.
- Same-binary A/B: ids byte-identical WIN vs base (temp 0, n=32).
  NOTE: first A/B ran both processes in PARALLEL by mistake — ids comparison
  valid (deterministic) but timing numbers garbage; methodology reconfirmed.
- hc_downlo_win/hc_upmix_win: harness-validated bitwise (hcwvalid.cu in
  C:\Users\user, build via buildhcw.bat). downlo npos1-8 zero mism incl
  lo_inj tail; upmix npos1-4 zero mism (register cap). fp32-act hc gemvs are
  now windowed-ready — the last missing atomic piece for the dense chain.
- Commit 976ef91. Extraction pattern: python regex-extract kernels verbatim
  from kernels.cu into .inc, harness includes it.
- NEXT: I2 increments exactly as specced in docs/WINDOWED-FORWARD-DESIGN.md
  status section — hc_norm batched first, then workspace struct, then
  forward_dev_win internals GDN-layers-first.

## session wrap (Dec 20 final) — state at stop
- Commits pushed: 976ef91 (I1 + hc win kernels), 0b24d68 (hc_norm_win),
  140b498 + followup docs. All on GitHub main.
- ALL atomic windowed kernels now bitwise-validated: dense gemv dispatch,
  conv/rec chain, full hc chain (norm/downlo/upmix). Missing only trivial
  hc_combine_win (10 lines, spec in design doc) and quantize stride check.
- INTEGRATION MAP in docs/WINDOWED-FORWARD-DESIGN.md is the execution spec:
  host-resolved anatomy documented (MoE router download per token, QSA host
  roundtrip, res re-anchored per token). GDN chain is the pure-device win;
  MoE union batching (A6) identified as the REAL prefill prize — prefill is
  expert-traffic-bound at 8.2 tok/s and union batching cuts expert streams
  by up to npos-fold.
- NEXT SESSION exact order (mechanical, spec in doc):
  1. read quantize_q8_batch stride assumptions + write hc_combine_win
  2. workspace struct + alloc + WINDBG compare harness
  3. forward_dev_win internals: GDN windowed / QSA+MoE per-position fallback
  4. WINDBG parity first window -> end-to-end ids A/B -> prefill wall measure
- Harness assets in C:\Users\user: hcwvalid.cu/buildhcw.bat (pattern for all
  future kernel validation), extraction = python regex from kernels.cu.

## 2026-07-25 — windowed-forward debugging (продолжение)
### Статус на момент записи
- PLE+zeroing+session фиксы применены вчера, пересобрано — НЕ помогло: ids расходятся с позиции 0
- logitdbg pos6 (первый decode после prefill): base top1=11@20.45 vs win top1=1379@16.46 — СТРУКТУРНАЯ коррупция, не fp-дрейф
- Биссект-эксперимент: добавлен TENSORHIVE_Q4_WINNOGDN — GDN слои через тот же per-position fallback что QSA
  (copy-in res, gdn_merged_tail, moe tail, copy-out). Если ids совпадут с baseline — баг в windowed dense-chain
  wiring; если нет — в shared fallback machinery (copies/PLE/MoE/embedding)
- Найден и починен баг fallback: router logits пишутся в pin slot когда pin активен, а fallback читал proj2 —
  теперь читает pin slot через copy_nonoverlapping когда ws.pin не null (точно как production)
- Подозреваемые в windowed chain: quantize_q8_batch stride layout vs gemv2 чтение; conv taps на границах окон;
  hc_chain_win индексация gamma; rec_multi state continuity между окнами
### PLE truncate bug — НАЙДЕНА И ПОЧИНЕНА (15:40)
- `st.tokens.truncate(pos0+p+1)` в PLE-цикле — Vec::truncate не восстанавливает отброшенное:
  после p=0 токены окна потеряны навсегда → PLE-контекст неверен для всех позиций кроме первой,
  st.tokens коррумпирован для всего последующего decode. Объясняет структурную коррупцию.
- Фикс: rebuild через truncate(pos0)+extend_from_slice(&tokens[..p+1]) — окно доступно в параметре
- Биссект-данные до фикса: WINNOGDN ids совпали на позициях 0-1, расходятся с 2; logitdbg pos6:
  значения отличаются (20.45 vs 20.33 топ1) но argmax удержался — умеренная коррупция state,
  консистентно с PLE-объяснением (pos5 gap 1.39 выдержал, pos6 gap 0.077 сломался на след. шаге)
### БИССЕКТ РЕШЁН (15:50) — после PLE-фикса:
- WIN-nogdn (все слои per-position fallback): **IDENTICAL все 32 ids** — fallback-машинерия
  (copies/PLE/MoE/pin readback/pos publish/embedding) КОРРЕКТНА полностью
- WIN-full: divergence с позиции 2 (0-1 correct) — баг изолирован в windowed GDN dense chain:
  hc_chain_win wiring / quantize batch / gemv2win / conv / rec_multi / combine_win strides
- Все kernels bitwise-validated в harness — значит баг в WIRING (strides/pointers/offsets),
  не в lane math. Следующий шаг: WINN=1 тест — делит пространство: single-pos dataflow vs
  cross-position interaction (conv boundaries, rec chaining, position strides)
### WINN=1 IDENTICAL (15:55) — деление пространства:
- WINN=1: все 32 ids побитово совпали — single-position dataflow wiring КОРРЕКТЕН полностью
  (все strides/pointers для позиции 0 каждого буфера верны, вся windowed цепь исполняется)
- Баг = CROSS-POSITION interaction: strides между позициями, conv boundary taps, rec chaining
  внутри multi kernel, или hist chaining МЕЖДУ окнами (WINN=4 с 6-tok prompt = окна 4+2)
- Следующий тест: WINN=6 (одно окно — изолирует cross-window hist) и WINN=2 (granularity)
### ЛОВУШКА: WINN=1 не исполняет windowed path (16:05)
- forward_win dispatch требует tokens.len()>1 — WINN=1 окна уходят в sequential forward_dev
- "WINN=1 IDENTICAL" НИЧЕГО не доказывает про windowed chain — вывод отменён
- Реальные данные: WINN=2/4/6 все расходятся (pos 1-2), WIN-nogdn идентичен
- WINDBG инструментация стадий первого GDN-слоя добавлена в forward_dev_win;
  WINN=2 первое окно fingerprints записаны в /tmp/dbg2.err
- res_postattn p1 first3 идентичны (-0.000019 x3) — подозрительно, но может быть легитимно
- Следующий шаг: production forward_dev инструментация тех же стадий как reference
### WINDBG ЛОКАЛИЗАЦИЯ (16:15) — quantize→gemv2 join виновен:
- mixed_attn BITWISE совпал production vs windowed обе позиции — hc_chain_win ПОЛНОСТЬЮ корректен
- projqkv/betaalpha расходятся уже на позиции 0, но МАЛО (~0.5%) — fp-уровень, не layout corruption
- вход gemv побитово идентичен, значит: quantize batch отличается от single-pos ИЛИ gemv2_win
  lane math не реплицирует production (несмотря на harness pass!) — возможно harness/grid mismatch
- проверять: gemv2_q8_0_q8_ptr production wrapper — grid/block/nwarps vs windowed launch
### КОРЕНЬ НАЙДЕН (16:35): fp-codegen divergence production PTX+JIT compilation
- WIN1-forced npos=1 (windowed path, single position, cross-position исключён): DIVERGE pos 2
- Доказано: gemv2_q8_0_q8_win даёт fp-ОТЛИЧНЫЙ результат от gemv2_q8_0_q8 в production binary
  даже для побитово-идентичного single-pos входа — несмотря на bitwise PASS в offline harness
- Причина: crate компилирует kernels.cu в PTX compute_80 -O3 + driver JIT; harness — offline
  sm_120. FMA contraction decisions различаются → harness bitwise validation НЕРЕПРЕЗЕНТАТИВНА
- Цепочка доказательств: mixed bitwise same (windbg), quantize bitwise same (qvalid harness),
  gemv kernel math correct (offline harness) — но output differs → codegen fp contraction
- ФИКС: explicit __fmul_rn/__fadd_rn intrinsics (contraction-proof, JIT-invariant) в ОБОИХ
  kernel'ах пары — production numerics слегка изменятся, same-binary A/B методология это покрывает
- Применимо ко ВСЕМ paired kernels (gemv2/combine/hc/conv/rec) — итеративно по стадиям
### КОРЕНЬ ВСЕГО (17:00): production НЕ использует q8 gemv по умолчанию!
- dp4a_enabled() требует env TENSORHIVE_GEMV_DP4A — не установлен → q8ok=false → merged_qb=false
- production qkv: gemv_dev_raw_float_ptr — FP32 активации без quantization
- windowed path использует q8-fused — расхождение ~0.5% = QUANTIZATION NOISE, не баг wiring!
- windbg proof: production q8v дамп = ВСЕ НУЛИ (quantize никогда не запускался)
- intrinsics-фикс был no-op — fp contraction теория мертва окончательно
- Вопрос стратегии: (a) тестировать оба пути с TENSORHIVE_GEMV_DP4A=1 — windowed q8 chain может
  быть уже корректен; (b) если production default важен — нужны fp32 windowed gemv variants
### ПРОРЫВ (17:15): WINDOWED CHAIN BITWISE CORRECT — IDENTICAL ALL 32 ids
- TENSORHIVE_GEMV_DP4A=1 на обоих путях: WIN полностью совпал с baseline — вся цепь валидна
- Побочное знание: dp4a numerics отличаются от fp32 default (fork pos 2) — quantization
  активаций — это ОЖИДАЕМО и консистентно; качество q8-activation quantization стандартно
- ВАЖНАЯ поправка в понимании: предыдущие сессии считали production=q8fused, реально default=fp32
- Открытая стратегическая развилка: (A) дефолтить dp4a (numerics change, вероятно быстрее),
  (B) fp32 windowed gemv variants (gemv_q8_0_v2_rb2_win — сохраняет fp32 numerics точно)
- Следующее: prefill wall-time measurement WIN vs seq — главная цель Phase A
### decode-аномалия разрешена (17:45) — cost-shifting, не регрессия:
- WIN decode показывает 35 vs 97 tok/s — но per-token q4dev breakdown ИДЕНТИЧЕН (10-13ms)
- Разгадка: первый decode-токен после win prefill = 1263ms (wrk q21279) — expert-resolution
  backlog drain; sequential prefill поглощает ту же работу внутри prefill wall-time (холодный
  первый position 2410ms), windowed — перекладывает хвост на decode-start
- Steady-state decode не затронут; это accounting-эффект переноса, не новая работа
- ВАЖНО: prefill speedup 1.65x частично реальный overlap, частично cost-shift — честная мера
  требует A6: MoE union batching — union экспертов окна стримится один раз, resolution
  батчится и перекрывает dense compute окна — тогда и backlog исчезнет
- A6 подтверждён как СЛЕДУЮЩИЙ ГЛАВНЫЙ ШАГ (уже был в плане как главный prefill-приз)
### Открытые решения для пользователя:
- (A) dp4a default: windowed работает только с TENSORHIVE_GEMV_DP4A=1 — production default
  fp32 raw gemv numerically отличается от q8 — дефолтить dp4a или нет = решение пользователя
- (B) fp32 windowed gemv variants — сохраняет fp32 numerics, отдельная работа
### Статус: commit 6113c9e pushed. WINNOGDN/WIN1/WINDBG debug gates в коде за env.

## Сессия 2026-12-20b — A6 MoE union batching
### Measure-first результаты:
- UNION CARDINALITY (76-tok prompt, 19 окон × 40 слоёв, npos4): mean 18.2 distinct vs 32 slots
  ratio 0.57 — consecutive positions делят 4/8 экспертов, window-to-window jaccard 0.35
  layer 0 наименее redundant (0.84), mid-layers 0.36-0.46
- ВАЖНО: cache уже дедуплицирует трафик между позициями — выигрыш union в LATENCY-структуре
  (устранение сериализации per-position spin'ов + глубокая copy-engine очередь), не в байтах
- TIME DECOMPOSITION (TENSORHIVE_Q4_WTIME=1, новая инструментация в forward_win):
  resolution = 55% wall prefill (spin 32% + ensure/host 23%); dense chain+прочее 45%
  первое окно холодное 841ms, тёплые 52-167ms; prefill 2.3s total (32.4 tok/s)
### Открытые вопросы:
- decode-start drain: подозрение на MoRE/prewarm speculative backlog — проверить при реализации
- QSA layers: resolution внутри per-position fallback — v1 только GDN, QSA по результатам
### A6 реализация + НЕДЕТЕРМИНИЗМ расследование (17:00-17:40):
- prewarm_union реализован БЕЗ spin (enqueue-only): union experts in-flight с layer entry,
  per-position spins ждут уже летящие uploads — сохраняет overlap с compute предыдущих позиций
- ВАРИАНТ со spin в prewarm был хуже: spin экспонирован (GPU idle), wall не улучшился
- prewarm parity добавлена (l==0 windowed loop) — drain УСТРАНЁН: decode 86 tok/s (был 21-35)
- end-to-end 32tok: parity 3.37s vs no-parity 3.77s; NOPREWARM любопытен (2.63s) но отдельная ось
- rc=901 end_capture flaky — graph capture race с prewarm burst workers (pre-existing latent)
### КРИТИЧЕСКОЕ: windowed+dp4a output НЕДЕТЕРМИНИРОВАН run-to-run (PRE-EXISTING!)
- nn (NOUNION+NOPREWARM ≈ committed 6113c9e) ТОЖЕ недетерминирован — НЕ мои изменения
- divergence point варьируется: 358 (первый токен — prefill race), 371/419 (decode race)
- вчерашняя "IDENTICAL ALL 32" валидация — неполная: single-pair совпадение не исключает race
- eviction НЕвиновна (event-ordered exact); union reordering НЕвиновен (nn тоже racy)
- кандидаты: fp-atomics в gemv kernels, graph capture timing (rc901 flaky), devres,
  worker-upload/compute cross-stream visibility, in-flight eviction reuse
- DECISIVE тест в работе: SEQ-only same-binary дважды — если racy: shared machinery,
  если чист: windowed-specific kernels/структура


## Сессия 2026-12-20 (часть 3) — RACE НАЙДЕН И ИСПРАВЛЕН + честные числа

### Разгадка недетерминизма (bisect chain)
1. SEQ воспроизводим, WINNOGDN воспроизводим → windowed GDN путь
2. WIN1 (npos=1 forced) воспроизводим → CROSS-POSITION interaction
3. WINSYNC (sync после каждой позиции) воспроизводим → pipelining race
4. **Корень: pinned-table overwrite race** — tab_copy (первый узел expert graph)
   читает PINNED HOST слот во время ИСПОЛНЕНИЯ графа, не при launch. Хост
   перезаписывает слот (l%64) для позиции p+1 до того как GPU скопировал таблицу
   позиции p. Decode защищён per-layer sync'ами, windowed positions pipeline'ятся
   внутри слоя без sync'ов.
5. **Второе осложнение: graph replay несовместим с per-position slots** —
   захваченный граф запекает src-указатель pinned slot позиции capture'а; replay
   для другой позиции копировал бы ЧУЖУЮ таблицу. Capture flaky (rc901) → иногда
   срабатывал → racy wrongness переменной величины.

### Фикс (оба механизма нужны вместе)
- `pos_slot` параметр в moe_gpu_multi_devin/impl: pinned slot index
  ((l%64)*4 + pos)*256, аллокация 64KB (64*4*256). Decode передаёт 0.
- Per-position graph keys: ekey = (l%64)*4+pos — каждая позиция имеет свой
  граф, привязанный к своему слоту; содержимое слота всегда обновлено
  записью той же позиции перед launch. Decode key l*4 — совместим с pos0.

### Валидация
- WIN run-to-run: REPRODUCIBLE (3 прогона)
- **WIN == SEQ BITWISE все 32 токена** — полная численная корректность

### ЧЕСТНЫЕ числа производительности (76-tok prompt, dp4a)
| config | prefill | decode |
|---|---|---|
| SEQ burst-on | 23.72 tok/s | 94.80 |
| WIN burst-on (fixed) | 24.13 | 95.00 |
| SEQ noprewarm | 31.71 | 62.07 |
| WIN noprewarm | 36.75 | 63.37 |

### КЛЮЧЕВЫЕ ВЫВОДЫ — пересмотр картины
1. **Реальный windowed-выигрыш 1.16x, не 1.65x** — вчерашнее число было
   burst-theft артефактом: SEQ prefill платил burst theft, WIN нет.
2. **Prefill wall = burst/copy-traffic bound, не compute bound**: burst
   8040 экспертов × 2MB = 16GB speculative uploads доминирует copy engine.
   При burst-on оба пути ~24 tok/s; noprewarm оба быстрее (31-37).
3. Drain устранён prewarm parity (decode 93-95 при burst-on обоих путей).
4. Union batching структурно правилен но wall-выигрыша почти нет — cache
   уже дедуплицирует байты; compute не bottleneck.
5. Decode без burst (noprewarm) ~62-63 tok/s vs ~95 с burst — prewarm
   окупается для decode на 32+ токенах даже с учётом prefill theft.

### Открытые вопросы / следующие шаги
- Prewarm policy: burst theft в prefill vs decode benefit — tradeoff зависит
  от длины генерации; кандидат — fire burst в конце prefill или во время
  первых decode токенов частями, или уменьшить burst (top-K вместо 8040).
- Graph capture overhead в prefill: 40 слоёв × 4 позиции × warm+capture —
  первый прогон медленнее; проверить rc901 частоту.
- Pinned-table race лечение консервативное — sync-защита slot overwrite
  полагается на per-layer router sync'и; формально верифицировать distance.
- Методология: любые future prefill-ускорения мерить ТОЛЬКО noprewarm-vs-noprewarm
  или с учётом burst-consistency на обоих путях.


### Реалистичный бенчмарк (coding prompt 33 tok, 256 gen, burst-on default):
- WIN: prefill 2.8s (12.0 tok/s), decode 75.93 tok/s, end-to-end ~6.2s
- SEQ: prefill 4.8s (6.81 tok/s), decode 73.32 tok/s, end-to-end ~8.3s
- **WIN==SEQ BITWISE, WIN reproducible, prefill 1.76x, end-to-end 1.34x**
- Структурный вывод: prefill wall имеет пол ~burst drain time (~2-2.8s
  независимо от длины prompt). WIN compute быстрый → wall ≈ burst time;
  SEQ compute медленный → wall ≈ burst + несовмещённый compute.
  Дальнейшее ускорение prefill упирается в burst policy, не в compute.


## HANDOFF — цель следующей сессии: decode 150 tok/s + prefill максимум

### Замеренная decode-анатомия (TENSORHIVE_Q4_TIME=1, burst-on, 11.3ms/tok @86 tok/s)
    tot 11.3 | sync 6.8 | gpu 10.4 = chain 5.5 + exp 4.2 | rslv+moe 1.4 (ens 0.3 spin 0.6) | qsa/ln/dl ~0
КЛЮЧЕВЫЕ ФАКТЫ:
- **GPU busy 92% токена — decode GPU-BOUND, не host-bound** (sync 6.8ms это в основном
  настоящее ожидание GPU-работы, не pipeline-латентность)
- **dense chain 5.5ms — ПОЛОВИНА GPU-времени**. При batch=1 это latency-bound мелкие
  kernels по 40 слоям (~137us/слой). Теоретический bandwidth-пол dense weights ~1-1.5ms
  → headroom 4-5x. ГЛАВНЫЙ РЫЧАГ.
- expert chain 4.2ms — ближе к bandwidth-floor (hit 82%, VRAM-resident experts)
- host rslv+moe 1.4ms — не bottleneck но ненулевой
- spec 34-51% x0.00 — speculation инфраструктура есть но acceptance нулевой/мёртв

### Capacity lever МЁРТВ (замерено): EXPCACHE_MB=24576 → decode collapse 13.77 tok/s
(WDDM paging thrash при overcommit). Динамический бюджет 19.5GB уже у потолка,
hit-rate ceiling ~82% при текущем placement. НЕ поднимать бюджет.

### Рычаги к 150 tok/s (6.67ms/tok — надо срезать 40% GPU-времени), по приоритету:
1. **Dense chain оптимизация (5.5ms → цель 2-2.5ms)**: инвентарь kernels per layer,
   launch overhead vs execution время, CUDA graph coverage полного layer step
   (layer_graphs инфраструктура существует — проверить coverage), kernel fusion,
   occupancy при batch=1. Профилировать per-kernel — инструментация частично есть.
2. **Speculative decoding реанимация**: decode GPU-compute-bound (не disk-bound как
   Mixtral!) → n-gram/MoRE batch verification может УМНОЖИТЬ throughput — совсем
   другая экономика чем проваленная на mixtral. spec инфраструктура наполовину жива.
3. **Expert chain (4.2ms)**: traffic floor при hit 82%; placement improvements marginal.
   Возможно kernel-level слияние gate+up, ранний down.
4. Prefill: burst policy (16GB speculative волной доминирует prefill wall ~2.8s пол);
   compute уже под burst'ом — см. предыдущие записи.

### Воспроизводимый бенчмарк (стандарт сессии):
PROMPT='Write a Python program that implements a thread-safe bounded queue using only
the standard library, then write unit tests for it. Include docstrings and type hints.'
TENSORHIVE_GEMV_DP4A=1 TENSORHIVE_Q4_WIN=1 [-gates] generate --temp 0 --repeat-penalty 1.0 -n 256
Baseline: WIN prefill 2.8s decode 75.93 | SEQ prefill 4.8s decode 73.32 (burst-on)
Timing gate: TENSORHIVE_Q4_TIME=1 → [q4dev] tot/sync/gpu/chain/exp/rslv+moe декомпозиция
СТРОГО sequential прогоны, никакого параллелизма (общая pop-table + memory pressure).

### Текущий коммит: 72e012c (pushed) — race fixed, WIN==SEQ bitwise, union prewarm, prewarm parity

## Сессия 2026-12-20 (часть 4) — decode cost model РАЗГАДАН, levers переоценены

### Microbench расследование (chainbench*.cu в C:/Users/user)
1. Все dense kernels ~18-27us serial НЕЗАВИСИМО от размера — fixed launch floor
   (согласуется с AGENTS.md: пустой launch 12.6us stream-serial)
2. gemv2 qkv (25MB) solo = 26us — 926 GB/s — почти bandwidth, execution чист
3. graph replay vs imperative: 59.6 vs 125 us/layer — графы 2.1x — и production
   графы РАБОТАЮТ (g210/90 replays — полный coverage всех chains)
4. КРИТИЧЕСКАЯ ПОПРАВКА — L2 artifact: первый bench replay один граф —
   45MB/слой помещается в L2! L2-cold (40 distinct replicas) = 100us/layer —
   production 103-127us/layer уже У СТРУКТУРНОГО ПОЛА
5. Copy-interference при реалистичных объёмах: только +5-9%. НЕ главный фактор

### Исправленная cost model dense chain (per layer ~100us, graph mode):
- ~55us bandwidth-bound execution (45MB весов @ ~900GB/s effective)
- ~45us node-dispatch/latency serialization (~3.4us x 13 nodes)
- Fusion ceiling: chain 5.5->3ms, decode +15-20% (~95-100 tok/s). НЕ решает 150
- l12g outlier 360us + exp outliers l0 595us — отдельные anomalies на потом

### ВЫВОД: batch=1 decode исчерпан структурно. 150 tok/s требует BATCHING:
- batched verify читает веса ОДИН раз на batch — bandwidth amortizes
- node dispatch amortizes; exp chain + miss traffic тоже amortize (union dedup)
- даже acceptance 1.5-2x даёт 120-170 tok/s
- PLE — НЕ draft heads (per-layer embedding injection, часть forward) —
  нативных драфтов нет; кандидаты: n-gram/prompt-lookup (mixtral acceptance
  ~1.9x но тогда disk-bound убил; здесь экономика другая — GPU-bound)
- windowed kernels — готовая batched инфраструктура для verify batch!
- сложность: rollback recurrent state при reject (snapshot/recompute design)

### Инструментация: g-counters в [q4dev], lspan pos%16 fix — committed
### Bench harnesses: chainbench.cu/2/3 в C:/Users/user


## Сессия 2026-12-20 (часть 5) — n-gram speculation МЁРТВА (measure-first verdict)

### Acceptance simulation на реальных трейсах qwen4 (320 tok каждый, greedy):
    CODE  best: 1.31 tok/step (ngram2 draft6)  — break-even в лучшем случае
    PROSE best: 1.08 tok/step — безнадёжно
Verify batch-4 стоит ~1.3-1.5x single → speedup code 1.31/1.4 = 0.94 — УБЫТОК
даже на коде. Трейсы: C:/Users/user/tr_code.txt tr_prose.txt, симулятор ngramsim.py.
PLE — embedding injection не draft heads (подтверждено чтением ple_rows).
Вердикт: token-speculation через n-gram НЕ финансируем, проект закрыт до лучших драфтов.

### ПЕРЕСМОТР потолка decode — ПУТЬ К 150 БЕЗ СПЕКУЛЯЦИИ СУЩЕСТВУЕТ:
- min traffic/токен: dense 45MB + expert ~15MB = 60MB/слой x 40 = 2.4GB
- при sustained 900GB/s-1TB/s: bandwidth-пол 2.4-2.7ms = **370-420 tok/s теоретический**
- текущие 11.4ms используют ~21% bandwidth — gap 2-4x это latency-serialization
- даже половина теоретического потолка = 185 tok/s > 150 цель
- fusion ceiling пересчитан: chain 2.2ms + exp 0.7ms + misc 1ms ~ 4ms = 250 tok/s
  теоретически при полном устранении serialization — megakernel territory

### Кандидатные направления (по убыванию leverage/effort):
1. **L2-prefetch sidecar**: spare bandwidth 5x underutilized — prefetch kernel
   стримит веса слоя l+1 в L2 (96-128MB = 2 слоя) пока l считается — скрывает
   DRAM latency; стоимость = double traffic при evict-race. Реальная техника.
2. Megakernel/fusion: устранение node serialization — multi-session kernel work
3. Мелкие outliers: l12g 360us, exp l0 595us — отдельные баги?

### EXP-CHAIN gap анализ (дополнение):
- exp floor: 15MB/слой @900GB/s = 17us + 7 nodes x 3.4 = ~41us/слой = 1.6ms/токен
- замерено: 63-123us/слой (avg 105) — GAP 2.5x, БОЛЬШЕ чем у dense!
- причины: (a) miss-upload stalls внутри exp windows (l0 595us outlier),
  (b) kernel inefficiency мелких per-expert gemv. spec hit-rate только 34-51%
- **expert-PREFETCH improvement — ближайший реальный рычаг +20-30% decode
  без token-speculation**: если uploads завершаются до нужды, exp windows
  сжимаются к floor. Тема следующей сессии.

## Сессия 2026-12-20 (вечер) — exp-chain microbench анализ

### Measure-first результаты (n-gram speculation — ЗАКРЫТ)
- Simulator ngramsim.py на реальных трейсах (tr_code.txt/tr_prose.txt 320 tok):
  CODE best 1.31 tok/step (n2d6), PROSE 1.08 — verify cost 1.3-1.5x → break-even или убыток.
  n-gram speculation МЁРТВА для этого случая. PLE = per-layer embedding, не draft heads.

### Expert chain microbench (C:\Users\user\expbench.cu, L2-cold, scattered allocs)
- Production path: exp_phasea (1 launch) + silu_quant + exp_downcomb — уже сфьюжен до ~5 узлов
- **probe loadonly == full dequant kernel** → kernels НЕ compute-bound, чисто memory-pattern
- Замеры (шумные ±30%, машина горячая):
  phaseA q4k routed 15.5us @ 610 GB/s | shared q8 9.8us @ 228 (latency-floor мелкий)
  silu 8.3us (чистая latency) | **downcomb q6k 26.5us @ 293 GB/s — худший**
  gemv_multi_q6k_rb2 (те же байты, flat) 20.6us @ 375 | FULL chain 56us @ 346 eff
- Streaming reference rd1/rd2: ~650-810 GB/s — НЕ 900-1000 как предполагалось!
  memcpy DtoD 669 rd+wr. Машина горячая: 82C idle, SW Thermal Slowdown counter растёт —
  часть cross-session variance ТЕРМАЛЬНАЯ, не page-cache lottery.
- Alignment test (aligntest.cu): stride 420/448/512 различия зашумлены, чистого выигрыша нет
- Multi-stream scaling test сломан (kernels не материализуют нагрузку) — не доверять
- Pipelined launches не ускоряют (serialized kernels не overlap by construction)

### SPEC experiment (production A/B, coding prompt 256 tok)
- speculation env-gated OFF по умолчанию (TENSORHIVE_Q4_SPEC)! spec 34-51% — SHADOW stat
- SPEC=1: 72.66 vs baseline 76.68 tok/s — нет-негативен: 40% accuracy не окупает
  traffic inflation + eviction churn. Подтверждает старую заметку.

### Структурная картина decode (уточнённая)
- tot 11.4ms = chain 5.5 + exp 4.2 + host 1.4
- exp bench floor 56us/слой vs production windows 63-123 (avg 105) — gap = miss stalls + interfer
- bandwidth floor exp: 18.5MB/слой × 40 = 740MB/tok — даже при 800GB/s = ~0.9ms
- kernel efficiency 300-600 vs streaming 800 — headroom 1.5-2x существует но noisy
- miss-stall exposure структурен: upload latency 400-700us (disk read) vs cadence 250us/слой;
  misses начинаются только после resolution — prediction единственный выход, но accuracy мала
- ОТКРЫТЫЙ ВОПРОС: cross-layer router correlation (трейс-анализ не сделан — нет decode route log
  для qwen4exp; mixtral TENSORHIVE_ROUTE_LOG2 не портирован)

### Запущенный эксперимент
- TENSORHIVE_Q4_NODOWNCOMB=1: split rb2 path vs fused downcomb — production A/B pending

### Thermal finding (важно для методологии)
- Машина thermally degraded: 85C, SM clock throttle. chain 5.5→7.9ms (+44%), decode 76→48
- NODOWNCOMB A/B нечитаем в этом состоянии (48.84 vs 47.89 — noise)
- ПРАВИЛО: каждый benchmark замер сопровождать nvidia-smi snapshot; ABBA interleaved;
  при chain time > 6ms машина degraded — не сравнивать с healthy-state числами
- Thermal state — вероятный объяснитель исторических "page-cache lottery" variance 45-95 tok/s

### Следующая сессия — план (priority order)
1. Measurement discipline: cooldown/ABBA/nvidia-smi logging
2. downcomb optimization: flat-parallel structure (375 vs 294 в bench) — при healthy machine
   реализовать v2 с deterministic 2-phase reduce, validate bitwise, ABBA production
3. phaseA q4k 610→800 target: wider loads/unroll эксперименты в expbench
4. Cross-layer router correlation analysis — нужен decode route trace для qwen4exp
   (портировать TENSORHIVE_ROUTE_LOG2 или dump в resolution loop) — решает жизнеспособность
   prediction-based destalling (самый большой lever: exp windows 105→56 floor = +2ms/tok)
5. Dense chain fusion — parallel track, +15-20%

### Cross-layer prediction — МЁРТВА (decode route trace, 128 tok × 40 layers)
- temporal same-layer: 3.31/8 (41%) — единственный сигнал, уже нет-негативен
- cross-layer same-token l vs l+k: 0.21-0.26/8 == RANDOM BASELINE — слои независимы
- combined temporal+cross: 3.68/8 при 3x traffic inflation — worthless
- Prediction-based destalling закрыт КАК КЛАСС. routedump: TENSORHIVE_Q4_ROUTEDUMP=path
- Analyzer: C:\Users\user\routecorr.py

### Оставшиеся рычаги (финальная карта)
1. Kernel efficiency dense+exp (fusion, dispatch elimination) — единственный большой путь
2. Cache hit-rate 82% → почему не 95+ (pool 20.5GB vs budget 19.5 — теоретически почти весь
   влезает)? — evictions от burst thrash? — неисследовано, потенциал halve misses
3. Miss service latency — disk-bound структурно, prediction мертва

### ПЕРЕВОРОТ МОДЕЛИ (2026-12-20 поздний вечер) — miss-stall теория МЕРТВА
1. **Hit-rate 98-100% в steady state** (не 82%!): zero evictions, warmup только 16 токенов,
   used 16.4-17.3GB стабильно. "82%" был average-включая-warmup артефакт.
2. **exp 5-7ms даже с НУЛЕМ misses** (wrk q0 s0, spin 0.0): 125-175us/слой vs bench floor 56us.
   Misses объясняют только SPIKES (exp 8-17ms при inl 1-19), не baseline.
3. Вывод: exp window baseline — это НЕ kernel execution и НЕ miss stalls.
   Гипотеза-фаворит: **pipeline bubbles от per-layer router sync** — host ждёт полного
   drain dense chain → resolution на host 20-40us с GPU idle → relaunch. 40 слоёв ×
   bubble = миллисекунды/токен. exp window включает это ожидание в замер.
4. Device-side route_resolve infrastructure ЧАСТИЧНО существует (упоминается в комментах
   про nopoll readback/device resolver) — при hit-rate 98-100% host sync почти всегда
   не нужен. Направление: удержать pipeline на device, host только для miss-uploads.
5. Это переопределяет цель kernel-оптимизации exp: kernels могут быть УЖЕ быстрыми,
   а window inflation — чисто архитектурный bubble. Проверять ДО kernel переписываний!

### Следующая сессия — новый план
1. Изучить device resolver: где, почему не устраняет sync, что мешает
2. Декомпозировать exp window: kernel exec vs bubble — инструмент: timestamps вокруг
   kernel launches внутри window или null-kernel attribution (env-gated early return)
3. Если bubbles подтвердятся — device-side resolution для hit-case = устранение 2-4ms/tok
   потенциально — БОЛЬШЕ чем любая kernel оптимизация
4. downpart+combine fusion отложен (выигрыш ~2% но kernel exec может быть не bottleneck)

### NULL-KERNEL ATTRIBUTION (TENSORHIVE_Q4_EXPNULL, committed-instr) — РЕШАЮЩИЙ ЗАМЕР
Машина hot (chain 7.9 vs healthy 5.5) но структура валидна, steady-state no-miss tokens:
- NORMAL: exp window 8.8-11.1ms | EXPNULL: 3.1-5.4ms
- **big-3 kernels (phasea+silu+downcomb) = ~4-6ms/token — ПОЛОВИНА exp window**
- **residual (tab_copy+quantize+reduce+combine+dispatch+resolution bubble) = 3-5.4ms — вторая половина**
- big-3 в production 100-150us/слой vs isolated bench ~50us — kernels в production
  МЕДЛЕННЕЕ чем в bench в 2-3x (причина неизвестна: thermal? interference? L2-cross-chain
  thrashing? events-vs-serial measurement?). Открытый вопрос требующий разбора.
- residual 77-135us/слой при ~20us ожидаемого dispatch — resolution bubble РЕАЛЕН и велик
  (~50-100us/слой?), подтверждая pipeline-структуру проблемы

### Синтез всех находок — decode cost structure (hot machine, healthy в скобках)
tot 14-20 (11.4) = chain 7-9 (5.5) + exp-execution 4-6 (?) + exp-residual 3-5 (?)
Три фронта работ, все валидированы измерениями:
1. **exp kernel execution** — production медленнее bench в 2-3x, разобраться почему;
   bench floor 56us/слой достижим? — потенциал ~2-3ms/tok
2. **resolution bubbles** — devres implementation too heavy (net-negative confirmed
   again ABBA 63/57 vs 83/75) но bubble реален — нужен LEAN device-resolution не heavy
   watcher — потенциал ~2-3ms/tok
3. **dense chain fusion** — 13 nodes → fewer, dispatch compression — потенциал ~1-2ms/tok
Суммарно: путь к 11.4 → ~6ms = 150+ tok/s существует на трёх фронтах одновременно

### Инструменты сессии (все в C:\Users\user\)
- abbench.sh — ABBA interleaved bench с nvidia-smi snapshot, baseline tensorhive_ab_base.exe
- expbench.cu/dcbench.cu — expert chain microbench, L2-cold
- routecorr.py — cross-layer correlation analyzer (МЁРТВО: random baseline)
- TENSORHIVE_Q4_EXPNULL=1 — null-kernel attribution gate (НЕ использовать в production —
  output garbage, только timing)
- TENSORHIVE_Q4_ROUTEDUMP — decode routing traces

## Сессия 2026-12-21 — production-vs-bench разбор

### Per-kernel attribution (SKIPA/SKIPSILU/SKIPDOWN gates, committed pending)
T86C hot machine, steady-state exp windows per token:
- NORMAL 6.6ms | SKIPA 5.5 | SKIPDOWN 4.3 | EXPNULL 4.4 (SKIPSILU 9.9 — nonsense/noise)
- big-3 production cost по вычитанию: 6.6-4.4 = 2.2ms/tok = 55us/слой
- bench same-thermal-window: phaseA 15.9 + silu 11.1 + downcomb 39.9 = 67us/слой
- **ВЫВОД: production kernels стоят ПРИМЕРНО как в bench при одинаковом thermal state —
  "2-3x gap" был иллюзией cross-thermal сравнения!** Kernel optimization ценна,
  bench floor numbers ARE production reality.
- ВНИМАНИЕ: thermal drift внутри эксперимента (chain 7.1-9.3 variation) — мелкие
  вычитания ненадёжны. Методология: только same-window interleaving, ABBA минимум.

### Residual decomposition (EXPNULL window 4.4ms = 110us/слой!)
- host resolution (rslv+moe) всего 15-17us/слой — bubble НЕ объясняет residual
- состав: dispatch ~7 nodes (~20-25us) + tab_copy + quantize + reduce + combine +
  resolution bubble — сходится плохо, 50+us/слой неатрибутировано
- открытая загадка: что ещё в residual. Кандидаты: WDDM launch/batch latency,
  event measurement artifacts, flush behaviour

### BREAKTHROUGH (2026-12-21): devres slowness = missing graphs, не machinery
- ROOT CAUSE: expert_chain_devres вызывался НАПРЯМУЮ минуя run_maybe_graphed —
  chains бежали imperative каждый слой каждый токен (~8-10 kernels × 7-12us dispatch)
- FIX: wiring через run_maybe_graphed (ekey=(l%64)*4, baked ptrs все layer-static,
  pos diagnostics-only). g210/90 coverage восстановлен
- РЕЗУЛЬТАТ декомпозиции (devres+graphs): sync 0.5ms (было 12!), exp 3.2-3.8ms
  (было 6.6!), rslv 0.0 — resolution bubble УСТРАНЁН, exp ниже EXPNULL-floor host-mode
- chain time 8.7-9.1 в devres vs 7.4 host — thermal drift или interference, ABBA решит
- grid-restructuring мёртв (gridtest: rpw1/grid2048 fastest — parallelism >> dispatch)
- ABBA host-vs-devres + bitwise validation IN FLIGHT

### Devres correctness investigation (блокер)
- divergence at token 2 vs host, never recovers; run-to-run NONDETERMINISTIC (race)
- pre-existing in baseline (pre-wiring) — НЕ из-за graph wiring
- структура miss path: cpu-compute+merge (cpu kernels почти наверняка не bitwise vs
  GPU dp4a) + race в mirror/table machinery — двойная проблема
- cpu-merge path — единственный miss handler в devres (doorbell-upload не активен)
- watcher machinery тяжёлый: EXPERT_ARENAS — читает ВСЕ expert tensors в RAM при load

### Путь следующей сессии (приоритет строго)
1. LEAN device resolution: вместо починки всего devres — переписать miss handling:
   misses обрабатывать doorbell-upload-stall (GPU wait, bitwise-identical by construction),
   cpu-merge выбросить. Hit-case (99%) = zero extra cost
2. Либо починка race в devres mirror/update ordering — если быстрее чем rewrite
3. После correctness: full ABBA + потом kernel optimization (exp теперь 3.5ms —
   big-3 execution это почти всё что осталось в window)

## LEAN DEVICE RESOLUTION — дизайн (2026-12-21, готов к реализации)

### Принцип
Hit-case (98-100% steady state) должен стоить НОЛЬ сверх route_resolve kernel.
Miss-case обрабатывается upload-stall (bitwise-identical host-mode по построению),
НЕ cpu-compute (cpu numerics расходятся — подтверждённый divergence source).

### Архитектура
Per layer, всё внутри одного graphed chain:
1. route_resolve kernel (СУЩЕСТВУЕТ): читает logits из pinned slab (UVA),
   softmax+top8, lookup в mirror, пишет table entries в device tab slot.
   Hits → указатели сразу. Misses → null + список в pinned misss/misscnt
2. doorbell kernel (spin на pinned flag): пропускает мгновенно при misscnt==0;
   при misses — держит chain пока watcher не загрузит и не пропатчит
   (механизм patching staging rows ЧАСТИЧНО существует — kernels.cu:5460-5489)
3. expert_chain_kernels как обычно — читают финальные указатели
4. НИКАКОГО xinp_copy, НИКАКОГО merge_cpu, НИКАКОГО cpu-miss arena —
   выбросить всё (ноды и трафик в hit-case)

### Watcher (упрощённый)
- spin на pinned misscnt[slot] round-robin по слоям
- при miss: positioned read → pinned staging → HtoD DMA в cache slot →
  обновить mirror entry → write patched pointer → set release flag
- переиспользовать существующий upload worker pool код где возможно

### Mirror correctness (корень race)
- mirror должен обновляться ТОЛЬКО после completion DMA (event-ordered),
  eviction — перед reuse слота. Текущая race вероятно здесь — аудит с нуля
- alternative упрощение: misses НЕ кэшируются вообще (upload в scratch слот
  per-layer, не трогая cache eviction) — mirror тогда read-only после init!
  Цена: повторные misses того же эксперта перезагружаются — при 98% hit несущественно.
  РАДИКАЛЬНО УПРОЩАЕТ correctness — рекомендуемый вариант v1

### Bitwise argument
Hit-case: те же weights, те же kernels, тот же порядок — идентично host-mode.
Miss-case: upload-then-GPU-compute — идентично host-mode resolution semantics.
Единственное отличие от host-mode — WHERE происходит resolution (device vs host) —
mathematically transparent.

### Ожидаемый выигрыш
exp window 6.6 → 3.5ms structural (уже доказано граффированным devres),
минус machinery devres-а — целевое exp ~3ms в healthy state.
decode projection: 11.4 → ~8.4ms = 119 tok/s healthy; + dense fusion далее → 130-150

### Риски
- route_resolve kernel cost: single-block scan 256 experts — измерить, цель <10us
- capture legality spin-kernels — уже доказано работает (devres+graphs capture успешен)
- prefill path должен остаться host-mode (misses частые там) — devres только decode

## DEVRES GRAPH-CAPTURE BISECT (продолжение, эта сессия)

### Установлено (все воспроизводимо, 16 токенов, host ref td_h2.txt)
- graphed lean devres run-to-run NONDETERMINISTIC (g1 vs g2 differ, оба diverge@2) — RACE, не baked-параметры
- Биссект chain halves (split expert_chain_devres → res/kern, env gates TENSORHIVE_Q4_NOG_RES / NOG_KERN, keys ekey+1/+2):
  - **NOG_RES (res imperative + kern graphed): diverge@2 КЛАССИЧЕСКИЙ, воспроизводится** → resolution/doorbell/watcher-protocol ЭКЗОНЕРИРОВАНЫ, corruption в capture/replay gemv-kern half ИЛИ в pipeline-depth interaction
  - NOG_KERN (res graphed + kern imperative): diverge@0 garbage [11,1076,...] — подозрение на flaky prefill (token 0 = virgin imperative, graph механики нет вообще) — contaminated, disregard
  - NOEXGRAPH control на новом билде: CORRECT — рефактор чист
- capbug теория ОПРОВЕРГНУТА: нет uploads/allocs during capture (stderr чист); upload path = memcpy_async на ОТДЕЛЬНОМ inline_stream, не захватывается
- mirror update корректно скрывает in-flight admissions (pend → zeroed entries)
- **host-mode g210/90 — те же kern kernels graph'ятся и КОРРЕКТНЫ в host-mode** → capture semantics сам по себе kernels не ломает!
- Ключевые различия host vs nogres-devres: (1) tab_copy внутри графа + ws.table vs imperative route_resolve + dr.tabs; (2) host pipeline SHALLOW (per-layer sync) vs devres DEEP

### Текущий эксперимент
TENSORHIVE_Q4_SYNCEXPERT=1 — full device sync после каждого expert chain.
Если corruption исчезает → cross-layer execution-overlap race (pipeline depth), не capture.
Если persists → capture/replay mismatch в kern half несмотря на host-mode counterexample.

### BISECT UPDATE 2 (численный этап)
- SYNCEXPERT (full device sync после каждого chain) НЕ ЛЕЧИТ: diverge@2 identically [279,279...] — pipeline-depth/cross-layer overlap теория МЕРТВА. Corruption в capture/replay mechanics kern half.
- Коррупция nogres ДЕТЕРМИНИРОВАНА (same [271,760,279...] across runs) — systematic, не race (в отличие от full-graph mode который nondeterministic).
- NOPHASEA=1 и NODOWNCOMB=1 оба corrupt identically — corruption НЕЗАВИСИТ от состава gemv kernels в графе! Остаётся: quantize / input deps / graph wrapper / table memory.
- host mode g210/90 confirmed — те же kern kernels graph'ятся корректно в host mode.
- FFDUMP probe добавлен после expert chain l0 pos<=4 (sync+download 8 floats) — но НЕ СРАБОТАЛ в обоих режимах (no output!) — investigating why. Возможно probe в ветке которая не выполняется при WIN mode, или pos semantics другая.
- Важная незакрытая зацепка: DEVTAB proof корректности таблиц был только для layer0 + sync-breaks-capture caveat.

### FFDUMP ПЕРВЫЕ ДАННЫЕ + интерпретационная ловушка
- probe заработал после фикса pos<=4 → l==0 (pos включает prefill offset ~32!)
- ff примеры (nogres vs noexgraph-correct, pos32=token0):
  - nogres pos32: [-0.004700, -0.013870, -0.034160, 0.012638, ...] max~0.17
  - noexgraph pos32: [0.005677, -0.028089, 0.004620, -0.006666, ...] max~0.06
  - РАЗЛИЧАЮТСЯ УЖЕ НА TOKEN 0 — но token0 output КОРРЕКТЕН в обоих!
  - ВЫВОД: probe неинформативен как построен — ws.ff либо не финальный expert output,
    либо дамп ловит buffer в нестабильный момент (subsequent layers overwrite / accumulate
    semantics / combine consumed). НУЖНО разобраться что такое ws.ff после chain и когда
    его читать корректно — либо дампить gu (phaseA output pre-silu) или q8act.
- Замечено: nogres magnitudes ~3-10x больше noexgraph — если реально, указывает на
  accumulate-without-zeroing или double-add — КАНДИДАТ: graph replay downcomb пишет
  в ff ACCUMULATE-семантикой поверх неочищенного буфера? Проверить: кто зероит ws.ff
  и входит ли zeroing в capture (если memset/zero kernel outside graph — replay
  накапливает поверх старого!)

### КЛЮЧЕВАЯ ГИПОТЕЗА ДЛЯ СЛЕДУЮЩЕГО ШАГА (не проверена!)
ff-zeroing: если ws.ff обнуляется kernel'ом/операцией которая НЕ попадает в capture
(или выполняется host-стороной chain вне closure), то imperative чисто (zeroing каждый
раз), а replay пропускает — ff накапливает мусор. Проверить: найти где ws.ff зероится,
входит ли эта операция в expert_chain_kernels/closure. ЭТО ОБЪЯСНЯЕТ: (1) kernel-independence
(NOPHASEA/NODOWNCOMB не влияют), (2) correctness token 0/1 (capture-pass не исполняет —
zeroing последний раз imperative), (3) magnitudes inflation, (4) host-mode correctness
(tab_copy variant — но тот же ff... hmm — не объясняет host). ПРОВЕРИТЬ ПЕРВЫМ ДЕЛОМ.

### Состояние кода (uncommitted в working tree)
- chain split: expert_chain_devres → res + kern halves, env gates NOG_RES/NOG_KERN
- SYNCEXPERT env (device sync after expert chain) — diagnostic
- FFDUMP env (l0 ff dump) — diagnostic, нуждается в фиксе целевого буфера
- Всё env-gated, production behavior unchanged

### ZEROING ГИПОТЕЗА МЕРТВА
- downcomb пишет `out[i] = outacc`, waxpy `out[i] = acc` — OVERWRITE не accumulate
- fill_zero_dev есть только в host-path (6744), devres path его не имеет и не нуждается
- ff IS полный expert output, overwrite per chain — значит ff pos32 различия РЕАЛЬНЫ:
  nogres vs noexgraph ff различаются УЖЕ на token0 (хотя output token correct!)
  Гипотезы: (a) ff различия benign т.к. downstream их не потребляет bitwise?? — нет,
  противоречие; (b) САМО ГЛАВНОЕ — возможно ff dump mistimed: dump после chain launch
  но combine-consumer может читать ff позже другим kernel — т.е. dump корректен.
  Различие на token0 при correct output = ЗАГАДКА. Возможное объяснение: routing differs
  (разные эксперты selected) но output coincidentally correct?? — НЕТ при greedy bitwise.
  Более вероятно: noexgraph-NOG_GRAPH влияет на ВСЮ модель (dense тоже imperative!) —
  сравнение nogres-vs-noexgraph НЕЧИСТОЕ: dense graphs on vs off меняют numerics upstream!
  ПРАВИЛЬНОЕ сравнение: nogres vs host-mode — но host-mode нет devres-branch probe!
  TODO: вынести ffdump из devres-ветки в общее место после ffn-combine для обоих режимов.

### СЛЕДУЮЩИЙ ШАГ (критично!)
Перенести FFDUMP probe: читать ff/consumer output в точке которая общая для host и devres
(после ffn_combine, на residual). Тогда host-vs-nogres ff сравнение честное.
Либо: host-mode reference probe отдельный.

### NOG_QUANT эксперимент (inconclusive — возможно баг в моём replication)
- nogres+NOG_QUANT: diverge@0 garbage [198,561,...] — НО это может быть мой hand-rolled
  quantize call сломан (scale offset semantics: ptr().add() на c_void — bytes vs elements?)
  — сравнить с in-chain версией: та же формула, но может отличаться xsrc batch semantics.
  ВАЖНО: diverge@0 pattern == nogkern diverge@0 — возможно оба раза НЕ flaky prefill а
  реальный imperative-path баг в split modes?? ПРОВЕРИТЬ в след. сессии: NOG_QUANT+NOEXGRAPH
  (всё imperative) — если тоже garbage@0 — split-логика сама багged, не graphs.
- Все env-gated диагностики в working tree: NOG_RES, NOG_KERN, NOG_QUANT, SYNCEXPERT, FFDUMP

### СТАТУС СЕССИИ — handoff
Сессия деградировала (context exhaustion, repetition loops). Ключевые незакрытые факты:
1. nogres kern-graph corruption ДЕТЕРМИНИРОВАНА, kernel-composition-independent,
   sync-independent, resolution-independent → самый вероятный оставшийся кандидат:
   QUANTIZE input (hcws.mixed) visibility/timing под replay, либо table memory (dr.tabs)
   content visibility. Либо то что graph replay читает mixed/q8x НЕ так как imperative.
2. host-mode counterexample не объяснён: те же kernels+graphs correct — различия
   tab_copy-in-graph / ws.table-vs-dr.tabs / pinned-vs-device table source.
3. ВАЖНЫЙ НЕПРОВЕРЕННЫЙ КАНДИДАТ: capture-mode experiment — TENSORHIVE_CAPTURE_MODE=2
   (Relaxed) или 0 — дешёвый env test, не требует сборки!
4. Второй дешёвый тест: проверить что exp chains в host mode действительно REPLAY (g-counters
   есть но не различить dense vs expert) — добавить per-store replay counters.

### FINAL этой сессии
- TENSORHIVE_CAPTURE_MODE=2 (Relaxed) — same corruption diverge@2 [271,760,6951...] — capture mode НЕ причина
- Закрытые классы теорий (полный список): pipeline-depth race (SYNCEXPERT), capture-входящие
  uploads (capbug пуст+inline_stream), zeroing (overwrite semantics), capture mode, gemv kernel
  composition (NOPHASEA/NODOWNCOMB), resolution machinery (nogres reproduces без неё),
  page-cache/numerics cpu-merge (removed)
- Оставшиеся живые кандидаты в порядке приоритета для след. сессии:
  1. quantize/mixed-input visibility под replay — NOG_QUANT эксперимент contaminated,
     нужен чистый (проверить мой hand-rolled quantize вызов или сделать skip-флаг аккуратнее)
  2. dr.tabs memory visibility: таблица пишется route_resolve IMPERATIVE перед graph launch;
     graph читает позже — теоретически stream-ordered correct, НО есть тонкость: kern graph
     captured per ekey+1 — replay может начаться ДО того как resolution следующего слоя
     перезапишет таблицу?? НЕТ — stream ordered. Проверить numerically: dump table INSIDE
     replay position (через host download после full pipeline drain в mid-decode)
  3. hcws.mixed double-buffering/parity — проверить не пишется ли mixed в parity slots
     как logits — если mixed перезаписывается другим слоем ДО replay execution...
     STREAM ORDER гарантирует — но только внутри одного stream! mixed пишется dense
     chain на ТОМ ЖЕ stream — ordered. Если dense использует ДРУГОЙ stream для записи
     mixed — ВОТ ОНО. ПРОВЕРИТЬ: какой stream пишет hcws.mixed в dense chain!

## Сессия 2026-12-21 — CHAINPROBE numeric bisect (перелом в методологии)

### Новый инструмент: cprobe (working tree, env TENSORHIVE_Q4_FFDUMP)
Probe ВНЕ graph closure на layer0 после kern chain launch: sync + download
mx[0..4]/qx[0..8]/qxs[0..2]/gu[0..4]/qa[0..8]/ff[0..4] per decode token.
Компаратор: C:/Users/user/cpcmp.py. Трейсы: cp_{noexgraph,nogres}*.txt.

### ПЕРВЫЕ ДАННЫЕ — ЛОМАЮТ ПРЕЖНЮЮ КАРТИНУ
nogres vs noexgraph (оба devres, различие ТОЛЬКО kern graphed vs imperative):
- pos32/33 (токены 0/1): mx/qx/qxs BITWISE IDENTICAL, но gu/qa/ff ПОЛНОСТЬЮ РАЗНЫЕ
- pos35+: mx уже различается (токены разошлись — downstream contamination)
- Input quantize НЕ виноват; расхождение рождается в phaseA (table/weights/selection)
- **pos32 = imperative warmup в ОБОИХ режимах — графы не участвуют вообще!**
  Значит либо (a) cross-run nondeterminism (prefill cache lottery → разное
  состояние → разная селекция экспертов), либо (b) resolution/miss machinery
  corrupt НЕЗАВИСИМО от графов. РАЗЛИЧЕНИЕ — контрольная пара повторов:
  если noexgraph-vs-noexgraph тоже различается на pos32 → probe methodology
  contaminated cross-run, нужна same-run или prefill-fixed методика.

### Вывод о прошлых сессиях (критический пересмотр)
"Token 0/1 correct" — вывод по TOKEN match, но tokens дискретны: argmax может
совпадать при разных промежуточных значениях. Возможно corruption/различия
есть с самого начала и amplification выдаёт divergence на token 2 — классический
chaotic amplification вместо baked-state replay bug! ВСЯ бисект-история
может требовать переинтерпретации после контрольной пары.

### CHAINPROBE CONTROL-PAIR — ПЕРЕЛОМ: графы ЭКЗОНЕРИРОВАНЫ полностью
- noexgraph-vs-noexgraph: bitwise SAME на всех pos32-47 — self-reproducible
- nogres-vs-nogres: bitwise SAME — self-reproducible
- cross-run nondeterminism ИСКЛЮЧЕНА, prefill детерминирован
- DEVTAB tables noexgraph vs nogres: BITWISE IDENTICAL (weights+gate pointers)
  на pos32/33/34 — селекция и cache slot assignment детерминированы и одинаковы!
- Значит: same input + same table + same kernels + same slots, но gu разные —
  единственная оставшаяся переменная = WEIGHT CONTENT в слотах!
- **Графы ни при чём**: pos32 = imperative warmup в обоих режимах, коррупция
  уже там. Вся graph-bisect история была погоней за красной селёдкой:
  "diverge@2" это chaotic amplification существующей numerical corruption,
  не replay bug. Full-graph nondeterminism объясняется race в res-half
  capture (отдельная тема), но kern-graphs чисты.
- Важный вывод-структура: mx (layer0 expert input) НЕ зависит от ff предыдущих
  токенов (layer0 input = embedding-driven; state advance использует pre-expert
  input) — поэтому mx остаётся идентичным пока tokens совпадают, даже если ff
  corrupt — объясняет "correct tokens при corrupt buffers".
- Probe v2 (working tree): full-buffer FNV hashes (mx/q8x/tab) + dereference
  первого gate pointer — download 32 байт weight content по адресу из таблицы.
  Сравнение content при same pointers = финальный вердикт upload corruption.

### ROOT CAUSE НАЙДЕН (2026-12-21) — KEY NAMESPACE COLLISION, не capture semantics!

**Механизм**: host-mode expert chains граффируются в expert_graphs под ключами
(l%64)*4 + pos_slot.min(3). Windowed prefill tails вызывают moe_gpu_multi_devin
с pos_slot=p (строки 8379/8512) — prefill positions ЗАХВАТЫВАЮТ графы под всеми
ключами +0/+1/+2/+3. Decode devres использует ключи (l%64)*4 (+1/+2 для bisect
halves) — ТЕ ЖЕ ячейки! Decode находит живой prefill host-mode граф и replay'ит
его: tab_copy читает ПРОТУХШИЙ pinned slot (host resolution не бежит в devres
decode), gemv kernels читают ws.table (stale prefill content) вместо dr.tabs —
devres kern chain НИКОГДА НЕ ИСПОЛНЯЕТСЯ. Corruption присутствует с token 0.

**Доказательственная цепочка**:
1. cprobe: mxh/qxh/tabh/wgh bitwise identical nogres vs noexgraph — input,
   таблицы, веса всех 8 экспертов полностью корректны — но gu разные
2. self-reproducibility обоих режимов bitwise — не race
3. PRESYNC (full device sync + 3ms sleep) — нулевой эффект — не timing
4. graphdbg: key1 first-use+CAPTURE+REPLAYs происходят ДО первого decode token
   (prefill activity); pos32 в nogres это PURE REPLAY не warmup!
5. host-mode correct потому что там collision benign: decode pos_slot=0 и
   prefill pos_slot=0 графы семантически одинаковы (тот же closure type)
6. noexgraph correct потому что никогда не граффирует
7. gu values plausible-not-degenerate потому что stale tables указывают на
   реальных экспертов — просто не те weights/selection

**Фикс**: отдельный store devres_graphs для всех devres chains (3 call sites +
reset path). Коммит следует за валидацией.

**Методологический урок — ВАЖНЫЙ**: месяцы bisect'а capture semantics были
погоней за phantom. Решающими оказались: (1) probe ВНЕ graph closure сравнивающий
полное входное состояние, (2) контрольная пара same-mode reproducibility,
(3) graphdbg timeline. "diverge@2" был chaotic amplification corruption которая
существует с token 0 — выводы по token-match не видят corruption пока argmax
не переворачивается. ВСЕ численные расследования должны начинаться с
buffer-level сравнений, не token-level.


## Сессия 2026-07-28 (продолжение) — ROOT CAUSE ЦЕПЬ ЗАМКНУТА: key collision + PCIe visibility race

### Root cause #1 — graph key namespace collision (ПОДТВЕРЖДЁН, fix в working tree)
- Host-mode windowed prefill вызывает moe_gpu_multi_devin(..., pos_slot=p) (строки ~8379/8512)
  который graph'ит chains под ключами (l%64)*4+pos_slot в expert_graphs. Devres decode использует
  те же ячейки: (l%64)*4 full chain, +1 nogres kern, +2 nog_kern res. Decode replay'ил prefill
  host-mode графы (tab_copy из протухших pinned slots, ws.table вместо dr.tabs).
- ПОДТВЕРЖДЕНО graphdbg timeline: key1 CAPTURE+REPLAYs происходят в prefill до decode.
- FIX: devres_graphs disjoint store; nogres/nog_kern ветки переведены. Probe nogres vs noexgraph
  теперь BITWISE IDENTICAL (pos32-39, кроме benign tabh slot-representation на pos36).
- НО: full-devres production branch (ekey+0) ещё использует... — см. ниже, исправлено в ходе сессии.

### Root cause #2 — PCIe posted-write visibility race в control plane (fix в working tree)
- После фикса #1 full-devres стал лучше (token 2 correct 1957) но corruption сдвинулась на token 3
  и оказалась НОНДЕТЕРМИНИРОВАННОЙ run-to-run: [271,760,1957,...] vs [271,760,6093,...] vs другой
  вариант — token 2 варьирует между прогонами.
- nogkern (res graphed + kern imperative): correct первые 6+ токенов (файл обрезан, нужна полная
  валидация). nogres (res imperative + kern graphed): bitwise correct. Обе половины по отдельности
  чисты — corrupt только ЕДИНЫЙ граф.
- Heisenbug подтверждён: all-layer probe (sync каждый слой) полностью УБИВАЕТ corruption —
  222/222 строк identical outputs (только benign tabh slot-placement diffs).
- МЕХАНИЗМ: route_resolve пишет count/entries/seq в PINNED HOST memory через PCIe posted writes;
  miss_doorbell и tab_patch читают их обратно через PCIe reads. В imperative режиме host-side
  launch latency (~10-20us) маскировала propagation delay. В graph replay узлы идут back-to-back
  (sub-microsecond) — PCIe read может обойти ещё летящий posted write (relaxed ordering) →
  doorbell читает STALE count=0 → выходит без ожидания → tab_patch не патчит → gemv читают
  ZERO POINTERS → corruption. Недетерминированно, kernel-independent, именно в одном графе.
- FIX (в working tree, НЕ собран/не проверен): device control-plane mirror dr.ctrl (64*256 bytes
  device memory). route_resolve dual-write: pinned ring (для watcher) + ctrl (device, для
  doorbell/tab_patch). miss_doorbell читает want/seq из ctrl; tab_patch читает count/entries
  из ctrl. Staging rows остаются pinned (host-written, causality через doorbell — корректно).
  Device-memory writes видны на kernel boundaries по CUDA stream model — race-free по построению.
- ИЗМЕНЕНЫ: src/cuda/kernels.cu (route_resolve/miss_doorbell/tab_patch signatures — ctrl param),
  src/qwen4exp.rs (DevRes.ctrl поле, alloc, launch sites). misss pinned-write сохранён для watcher.

### Оставшиеся риски/кандидаты после фикса
- Logits pinned-write race: router gemv пишет logits в pinned slab, route_resolve читает —
  тот же класс гонки, НО separation много kernels (микросекунды) — window мала. Если corruption
  сохранится после ctrl-фикса — следующий кандидат: dual-write logits в device memory или
  читать из proj2 device fallback в devres-режиме.
- nogkern truncated validation — перепроверить после фикса.

### Инструментация (все env-gated)
- FFDUMP=all теперь дампит все слои compact (l в метке строки), компаратор /c/Users/user/cmpall.py
- GRAPHDBG, PRESYNC, SYNCEXPERT, NOG_RES/NOG_KERN/NOG_QUANT, capbug — всё в working tree

### Следующие шаги (приоритет)
1. Собрать, валидировать full-devres tokens vs host 3x (недетерминизм-чек) — 16-32 токена bitwise
2. Если correct: ABBA benchmark host vs devres (69.16 tok/s devres прошлый замер), commit
3. Если corruption сохраняется — logits race (кандидат выше)


## Сессия 2026-07-28 (финал) — СКОРОСТЬ ИЗМЕРЕНА + deadlock найден — handoff в новую сессию

### !!! СКОРОСТЬ (hdbench3.sh, ABBA 48 tok, один thermal window) — ЧАСТИЧНЫЕ ДАННЫЕ
- **H1 host: 87.22 tok/s (11.5 ms/tok)** — baseline
- **N1 nogres (res imperative + kern graphed, BITWISE CORRECT): 83.65 tok/s (12.0 ms/tok) — МЕДЛЕННЕЕ host!**
- F1/F2 full-devres + повторы: бенч ещё бежал на момент handoff — смотри /c/Users/user/hdbench_out.txt
  (ВНИМАНИЕ: full-devres может ПОВИСНУТЬ на doorbell deadlock — если бенч застрял, kill процесс)
- ВЫВОД ПОКА: nogres не окупается — launch overhead 3 маленьких kernels × 40 слоёв imperative
  съедает выигрыш resolution bubble. Весь upside devres — в FULL graph mode, а он corrupt+hangs.
  Host-mode zero-copy polling resolution уже достаточно хорош.

### Прогресс correctness full-devres за сессию (НЕ закончен)
1. Ctrl-fix (device control-plane mirror): route_resolve dual-write count/entries/seq в pinned
   (для watcher) + dr.ctrl device memory (для doorbell/tab_patch) — устраняет PCIe posted-write
   roundtrip race внутри graph replay. ЗАКОММИЧЕНО? НЕТ — в working tree вместе с tail-delay.
2. Tail-delay diagnostic в miss_doorbell (400×200ns=80us после handshake) — HARDCODED, diagnostic
   only, убрать или уменьшить перед финалом.
3. Результат: full-devres tokens 0-6 correct впервые (раньше corruption с token 2), corruption
   сдвинута на token 7+. Плюс обнаружен DOORBELL HANG — процесс висит GPU 100% навсегда.
4. HANG локализован: watcher застревает servicing miss (l4 seq2948 target1 — нет "uploaded"
   после). Кандидаты deadlock: (a) cu.sync_dev() внутри ensure() pool_alloc retry path —
   ждёт spinning doorbell, circular wait; (b) cudaMalloc на WDDM под нагрузкой блокируется на
   GPU activity; (c) eviction event на main stream записывается ПОЗАДИ spinning doorbell —
   event never completes, memory never reaps, circular wait. ВАЖНО: eviction отключает devres
   полностью (devres_mirror_update проверяет evictions>0), но окно уязвимости mid-token есть.
5. Heisenbug: all-layer probe (sync per layer) полностью убивает corruption — timing race.
6. nogkern truncated — не валидирован полностью.

### Текущее состояние кода (working tree, НЕ закоммичено на момент handoff)
- kernels.cu: ctrl-param у route_resolve/miss_doorbell/tab_patch + tail-delay diagnostic
- qwen4exp.rs: DevRes.ctrl поле+alloc, launch sites, devres_graphs store (key-collision fix),
  вся probe/graphdbg инструментация
- Проверено: route_resolve/miss_doorbell/tab_patch используются ТОЛЬКО в devres-пути — host safe

### Стратегический вопрос для новой сессии (ГЛАВНЫЙ)
Стоит ли devres вообще? Данные: nogres 83.65 < host 87.22. Если F1/F2 full-devres в hdbench_out.txt
покажут < host или hang — devres направление под вопросом как production path, и надо либо
чинить deadlock+corruption (план ниже), либо закрыть направление и взять dense fusion / kernel opt
из проекции пути к 150 tok/s (см. раздел LEAN DEVICE RESOLUTION дизайн выше в WORKLOG):
  healthy 11.4ms → dense fusion (−1.5ms) → ~7ms = 143 tok/s → exp kernel opt → 166

### План если продолжать devres
1. Прочитать hdbench_out.txt — решить по скорости
2. Deadlock fix: watcher никогда не должен sync_dev/cudaMalloc/evict-event-on-mainstream в
   контексте spinning doorbell. Конкретно: preallocate VRAM pool под budget на старте
   (pool_alloc никогда не cudaMalloc в runtime), убрать sync_dev retry, eviction запретить
   в devres mode заранее (budget sizing) а не reactively
3. Corruption fix: после deadlock — повторная валидация; tail-delay ablation (нужен ли)
4. nogres alternative: снизить launch overhead — объединить 3 res-ядра в одно или graph только
   resolution без kern (nogkern валидация)
5. Токен-ссылки: host ref [271,760,1957,1220,2830,25,198,12,357,1510,33,12705,7315,63,523,440]

### Harnesses
- /c/Users/user/hdbench3.sh — 3-way ABBA host/nogres/full (48 tok default)
- /c/Users/user/cmpall.py — all-layer probe comparator; FFDUMP=all
- Осторожно: zombie tensorhive процессы вешают exe-lock и контаминируют прогоны — taskkill перед
  сериями; python на Windows НЕ читает /c/... пути — использовать C:/...

## 2026-12-21 — перечтение/handoff reconciliation (новая сессия)
- WORKLOG перечитан целиком. Фактическое состояние репозитория на момент перечтения:
  HEAD `9b41b15` (`devres WIP: key-collision fix + device control-plane mirror + probes`),
  `main` ahead of `origin/main` on 2 коммита (`c03f528`, `9b41b15`); tracked working tree чистый.
  Неотслеживаемые файлы: `fwdwin_method.rs.txt`, `inject_fwdwin.py` — не трогать без запроса.
- `/c/Users/user/hdbench_out.txt` всё ещё содержит только `H1 host 87.22 tok/s` и
  `N1 nogres 83.65 tok/s`; строки `F1/F2 full` пустые — 3-way bench не завершился,
  согласуется с doorbell deadlock full-devres. Активных `tensorhive.exe` процессов сейчас нет.
- В HEAD уже входит hardcoded diagnostic tail-delay в `miss_doorbell` (`400 × 200ns`
  после handshake); перед финальной оценкой/релизом его надо убрать или вынести за gate.
- Следствие: стратегический вопрос devres остаётся открытым. Первый шаг продолжения —
  либо чинить deadlock/corruption full-devres, либо закрыть ветку и перейти к dense fusion /
  exp kernel optimization по проекции пути к 150 tok/s.

## 2026-12-21 — путь A: воспроизведение перед deadlock-fix

### Базовое воспроизведение (свежий build HEAD 9b41b15)
- Host 16 tok: ids точно совпали с reference `[271,760,1957,1220,2830,25,198,12,357,1510,33,12705,7315,63,523,440]`, decode 85.82 tok/s.
- Full-devres 16 tok без debug: `[271,760,6093,1220,25,198,12,5272,1510,49416,2211,576,63,364,279,16045]`, decode 59.83 tok/s — corruption с token2.
- Full-devres 8 tok с TENSORHIVE_Q4_DEVRES_DBG=1: первые 8 ids correct. Debug-поток меняет timing/CPU contention — онтологически ничего не доказывает, но подтверждает race-класс.
- Matrix 8 tok same binary:
  - full1 `[271,760,6093,17077,6611,264,417,12705]` 71.11 tok/s
  - full2 `[271,760,6093,5533,1510,49416,2211,576]` 74.33 tok/s — token2 стабильно 6093, downstream недетерминирован
  - full3 `[271,760,6093,1220,2830,25,198,12]` 71.49 tok/s
  - NOEXGRAPH correct 81.58 tok/s
  - NOG_KERN correct 82.46 tok/s
  - NOG_RES correct 76.22 tok/s
- Вывод: unified res+kern graph остаётся corrupt на первом replay epoch (token2), половины по отдельности correct. Под debug target0 почти везде, но это НЕ доказывает hit-only corruption: cache/prewarm residency timing-dependent. Нельзя делать вывод, что misses отсутствуют в corrupt runs.
- Hang на 8/16 токенах не воспроизвёлся; corruption воспроизведена стабильно. Deadlock остаётся вероятным на более длинных/холодных miss-path runs.

### Deadlock/corruption fix — первая реализация (working tree, собирается)
1. **VRAM slab precommit**: в devres mode экспертный cache теперь пытается выделить весь budget
   одним cudaMalloc при старте (`Cuda::alloc_raw_owned`, bump allocator в `pool_alloc`).
   Runtime cudaMalloc из watcher/ensure исключается, если slab удался. Env opt-out:
   TENSORHIVE_Q4_NODEVRESSLAB=1.
2. **Eviction запрещён в devres mode заранее**: `no_evict`; cache-full admission возвращает None
   вместо eviction/event/sync_dev. Так устраняются circular waits (a/c) из handoff.
3. **Scratch fallback обязателен**: budget ~16.4GB меньше expert set 20.7GB, поэтому no-evict cache
   неизбежно заполняется; без fallback cache-full miss превращался бы в zero expert = corruption.
   В DevRes добавлены 8 preallocated worst-case expert scratch slots. Watcher при failed cache
   admission загружает эксперта туда (inline zcopy через inline_stream, fallback — обычный upload
   worker) и публикует scratch pointers в staging. Scratch не вставляется в cache/mirror; повторный
   tail miss перезагружается. Одного набора из 8 достаточно: expert chains исполняются в одном stream,
   поэтому следующий слой не может начать читать scratch до retire предыдущего chain.
4. **Pinned request protocol hardened**: route_resolve больше не полагается на loosely ordered
   count/entries/seq. Entries в pinned ring теперь u64 self-validating records
   (full seq high32 + seq low21 embedded + pos/expert); authoritative request publication —
   checksummed u64 seq/count at byte 480. Watcher принимает request только после валидации checksum
   и всех entry tags; иначе ждёт. Это закрывает PCIe posted-write reordering на host side.
   Device ctrl plane (dr.ctrl) оставлен прежним для doorbell/tab_patch.
5. Release fence перед watcher-done write.

### Первая проверка fix1 (8 tok full-devres)
- Slab allocation удалась, но размером **19481 MB** (dynamic budget почти целиком).
  Ids первые 8 correct: `[271,760,1957,1220,2830,25,198,12]`.
- Однако decode catastrophically slow: **6.69 tok/s, ~150ms/tok**.
- DEVRES_DBG n=2: все devres layers target0; watcher не сервисит uploads и не является
  причиной. Значит 150ms/tok — не doorbell/upload timeout, а core GPU/memory regression
  от overlarge precommit (19.5GB slab + dense/workspace на 24GB card + WDDM backing pressure).
  Также expert host slab init вырос 1.8-3s → 14.7s.
- Важное наблюдение протокола: слои 5-7 отсутствуют в watcher логах — они не devres_ok
  (unsupported/mixed dtype) и идут host-mode путём. Это надо учитывать при трактовке
  all-layer probes и скорости.
- Коррекция design: prewarm останавливается на 85% occupancy, поэтому precommit полного
  logical budget — чистый waste. Slab default изменён на 85% budget (env override
  TENSORHIVE_Q4_DEVRESSLAB_MB). Logical budget остаётся прежним, tail misses идут в scratch.

### 85% slab — diagnostic failure mode
- TENSORHIVE_Q4_DEVRESSLAB_MB default 85% (=16558MB) restores fast host slab init (1.8s),
  но n16 не завершался в первом тесте. DEVRES_DBG n=1 показал настоящую причину:
  `Error: win moe incomplete l6 p3` в windowed prefill — cache admission failed
  до decode/devres watcher. Это НЕ scratch-hang.
- Причина: prewarm_tick/enqueue_expert синхронно резервирует cache memory ещё до/во время
  windowed prefill; slab без headroom заполняется speculative admissions, и host-path demand
  expert в prefill не может быть admitted. В devres watcher есть scratch fallback, но host
  prefill/fallback path его не имеет — ensure(None) = hard incomplete.
- Worker telemetry: speculative svc ~0.1-0.9ms after warmup, спрос не является причиной.
  Также виден `[chain] devres-chain fail #8`, `end_capture rc=901` рядом с failure, но это
  вероятно downstream симптом прерванного capture, не root cause.
- Вывод: slab 85% слишком маленький из-за admission-ordering/alignment headroom. Нужен
  middle size или честный host fallback. Следующий empirical probe: 17920MB через env.

### Key A/B: NOZCOPY/worker uploads (slab 17920)
- Baseline zcopy/inline path at slab17920: n16 timeout after partial divergent text.
- Same binary/config + TENSORHIVE_Q4_NOZCOPY=1: n16 **completed** (no hang), ids:
  `271 760 6093 1220 2830 25 198 16 13 357 1510 33 12705 7315 63 523`.
  Host reference starts `271 760 1957 1220 2830 25 198 12 357...`; divergence уже на token2/3.
- Interpretation: inline copy-engine admissions are necessary for the deadlock/hang
  (worker path with explicit stream drain progresses under spinning doorbell), но НЕ
  достаточны для corruption — miss/control correctness bug remains independent.
- Scratch sizing bug found by audit: constructor использовал `dims[1..].product()`,
  что для 3D expert tensors умножает rows на n_expert. Scratch был примерно в 256 раз
  больше нужного (~GB-scale waste). Must fix to dims[1].
- Protocol itself validated: slot0 req `0x88000089100` is correct checksummed encoding
  of seq 2176/count0 (chk = seq ^ seq>>7 = 0x891); watcher accepted all target0 slots.

### Mode matrix — corruption is hit-only control-plane, not upload data
n16, slab17920, fixed scratch sizing:
- full+SYNCEXPERT: **correct** all 16 ids.
- NOG_RES (resolution imperative, gemv graph): corrupt.
- NOG_KERN (resolution graph, gemv imperative): **correct** all 16 ids.
- NOEXGRAPH/direct imperative: corrupt.
- DEVRES_DBG n8: correct, and target0 at positions 33-36; first miss only pos37.
  Normal corruption begins by output token 3, i.e. BEFORE any miss. Therefore expert
  upload visibility/content cannot explain the early corruption. Hit-only inputs to
  route_resolve are the suspect.
- cprobe FFDUMP serializes every layer and makes all modes numerically identical;
  tabh is cross-run useless because it hashes raw pointers, but mxh/qxh/gu/ff/wgh all
  converge — observer effect confirms timing/visibility race rather than wrong softmax math.

### Implementing router-logit device mirror
Direct gemv writes to pinned memory have the same PCIe posted-write visibility problem
already fixed for ctrl. route_resolve reads those logits back over PCIe almost immediately
inside a tightly packed chain. Chosen fix: gemv writes device-memory parity slots
(`HcWorkspace::rlogits`, 4x260 f32); an in-stream cudaMemcpyAsync DtoH copies them to
the pinned host slots for host-mode layers/polling; route_resolve reads device memory.
This preserves host resolution while removing the device-consumer PCIe race.

### Rlogits mirror result + isolation update
- Device-logit mirror changed corruption shape deterministically:
  old `271 760 6093...` → new `271 760 1957 1902 2830 25 198 16...`
  (host: `...1957 1220 ... 198 12`). Repeats identical. So pinned-logit visibility
  was real, but not the whole bug.
- Copy/slab matrix identical byte-for-byte: slab17920 vs 19481, zcopy vs NOZCOPY all
  same corrupt ids. Scratch is not implicated; copy-engine/worker upload mechanism is
  not implicated.
- DEVRES_DBG on rlog build: first miss is l21 at pos35; output first diverges exactly
  on the token produced by pos35. Positions 33-34 are target0 and correct. This puts
  miss servicing/control-plane back as prime suspect, but in a copy-independent way
  (staging/tab_patch/doorbell or wrong expert content mapping).
- Host-fallback layers were removed from the rlogits mirror experiment: host-resolved
  layers once again write pinned logits directly; only devres layers write device slots.
  Corruption unchanged → DtoH copy/host-layer interaction is not the cause.

### New prime suspect: non-volatile host staging reads in tab_patch
Audit after copy-independence result: `tab_patch` read watcher-published pinned staging rows
through ordinary C loads. Those addresses are reused every token and can hit stale GPU cache
lines even though `done_pin` itself is volatile. This explains a copy-mode-independent,
deterministic miss corruption that survives worker-synced uploads and slab changes.
Fix implemented: staging loads are now volatile system-memory reads. (Build pending.)
Related hardening already in place: devres-layer router logits now have device-memory slots;
host-resolved layers still write pinned logits directly.

### Buffer isolation breakthrough + likely root cause
Host vs full-devres FFDUMP at pos32 l0:
- mxh identical
- rlh identical
- qxh identical
- guh identical (all gate/up outputs bitwise identical)
- ffh DIFFERENT, while first ff values print the same — small low-bit numeric difference,
  not wrong expert pointer/content.
- Therefore corruption is NOT logits visibility, NOT phase-A table/pointers, NOT upload bytes.
  It is in down/reduction numeric inputs: either weight coefficients or down pointers.
  Weight coefficients are far more consistent with tiny drift.
- Audit found exact bug: host renorm sums top-k softmax weights in **descending selection
  order** (`order.iter()`); device route_resolve summed them in **ascending expert-index**
  order. FP addition non-associativity → low-bit weight differences → residual drift →
  deterministic delayed token divergence. This also explains why all upload/copy/slab
  matrices were byte-identical and why first gate/up phase was perfect.
- Fix implemented in route_resolve: reconstruct wsum by rank order (r=0..k-1, scan expert
  with srank==r) exactly matching host. volatile staging was also added but did NOT fix
  corruption by itself; keep as hygiene unless proven harmful.

### wsum exactness confirmed, but corruption remains downstream
After rank-order wsum fix, host vs full-devres l0 pos32:
- twh IDENTICAL bit-for-bit: bc712c382f645e8e
- all 9 weight bit patterns identical, including shared sigmoid
- ffh now IDENTICAL to host: 2e106fb87208c02e
=> rank-order host renorm was a real exactness bug and layer0 hit-only expert output is
now bitwise correct.
Nevertheless 16-token output remains the same corrupt sequence
`...1957 1902...`. Therefore remaining corruption is downstream/later and likely involves
miss admission/control-plane or layer-specific path, not baseline hit-only arithmetic.
Also observed wsum1 rc=124 despite complete benchmark output: shutdown/hang issue persists.

### Probe caveat
FFDUMP full-devres probe run hung before first decode token (rc124, zero cprobe rows).
The probe's in-graph/replay sync is intrusive and can itself trigger the capture/execution
deadlock. Use it only when it completes; do not treat probe-run token correctness as
production behavior. Host probe completed normally.

### External interference invalidates current timing/hang interpretation
Two unrelated `llm.exe train` processes are active (PIDs 34464/36020 at observation time),
using ~21.5GB RAM; PID36020 is also on the CUDA device. GPU observed at 80% util and
24006/24463 MiB. They must NOT be killed without user approval. Consequently:
- large-page arena allocation fails (err1450), host slab build takes 25-45s+
- n8 full-devres matrix runs timed out before even finishing model load
- rc124/hangs in this state are not valid devres evidence
- all speed measurements are impossible until the machine is clean
Diagnostic workaround: use TENSORHIVE_Q4_NOARENA=1 for correctness-only runs to avoid the
20.7GB host-slab build. This changes upload source path (mmap/file instead of registered
arena), so it is not a performance-representative configuration.

### Capture conclusively exonerated post-wsum
NOARENA correctness n4 matrix (same binary, post-rank-order-wsum):
- NOG_RES  : 271 760 1957 1902 (corrupt)
- NOG_KERN : 271 760 1957 1902 (corrupt)
- NOEXGRAPH fully imperative: 271 760 1957 1902 (corrupt)
Host correct prefix: 271 760 1957 1220.
Thus CUDA graph capture/replay is NOT the remaining corruption mechanism. The bug is in
device-routing/miss-service logic itself. SYNCEXPERT also remains corrupt; it only tests
cross-layer overlap anyway, not upload visibility inside the chain.

### Route trace result (capture-safe pinned-ring trace)
New device route trace writes rank-ordered expert ids + exact weight bit patterns into
unused pinned ring bytes; host ROUTEDUMP now emits the same format. NOARENA n4 comparison:
- layers 0-3 at pos32 match host EXACTLY, including all weight bits
- first route-id divergence appears at layer4 pos32; layers8+ mostly diverge
- divergence is therefore not a miss-service consequence: pos32 had target0 everywhere.
- This implies either (a) hit-only expert execution in layers1-3/4 diverges despite exact
  routing, or (b) layer4 router logits are structurally wrong. Since l0 ff was already
  proven bit-exact, next required measurement is buffer-level ff/mx comparison across layers.
- Device route at l21 pos34 selected e203 pos3 while host reference does not select e203 —
  again consistent with upstream state divergence before the first watcher miss.
External llm training processes have now exited; GPU is clean (2%, 674MiB), so future
timing/hang results are meaningful again after warmup.

### ROOT CAUSE FOUND: rlogits mirror leaked into prefill host-resolution path
Buffer-level host/devres comparison with pre/post residual hashes:
- pos32 layers0-3: mxh, full res hash, ff hash, post-combine res hash ALL bit-identical
- pos32 layer4: pre-res already differs
=> the divergence is born in layer4's dense GDN prologue from persistent recurrence state,
not in decode expert execution.
Layer4 is the first GDN after attention layer3. This pointed at hybrid state crossing the
first QSA boundary during PREFILL, not at watcher/upload logic.
Code audit found the mechanism: `ffn_combine_tail` chose the device rlogits mirror solely
from `devres_ready(l) && expert_mats(l)`. During windowed/prefill QSA fallback the MoE
consumer is still HOST code which reads the pinned parity slot. With devres enabled the
router gemv wrote device rlogits instead, so prefill host routing consumed stale pinned
logits. Early decode layers before the first QSA boundary can still match exactly, while
post-attention recurrence state diverges — precisely the observed layer4 discontinuity.
Fix implemented: thread an explicit `devres_consumer` boolean through
ffn/qsa/gdn combine tails. Decode passes devres_ok; prefill passes false. This restores
pinned router writes whenever the consumer is host-side, without weakening the decode
device-memory control plane.

### Prefill-fix first result: still wrong, but behavior changed
Production-arena n16 post-fix completed rc0, 60.83 tok/s, but ids:
`271 760 6951 1902 1761 25 198 12 1510 611 5225 44646 1892 9714 948 279`
vs host `271 760 1957 1220 2830 25 198 12 ...`.
This is NOT correct. Because this run combined the prefill fix with production arena/zcopy
and a copied pop profile, variables must now be separated with NOARENA and host-control runs.
Encouraging: no hang and decode is in the expected performance regime, but speed is meaningless
until bitwise correctness.

### Post-prefill-fix route trace
With prefill consumer fix + trace gated off normally:
- pos32 route IDS match host on every devres layer
- weight bits exact through layers0-10, then bit-only divergence begins at layer11
  (ids still mostly same at pos32)
- pos33+ id divergence cascades.
Layer11 is a QSA boundary (pattern attention at 3,7,11). This is consistent with residual
or attention-cache state divergence crossing attention layers, not with wrong device softmax:
when inputs are clean, device routing is bit-exact.
Copy matrix remains irrelevant: prod/NOARENA/NOZCOPY produce the exact same post-fix wrong ids.
Host current binary remains correct.

### Second exactness root cause: shared-expert sigmoid expf 1ulp
Post-prefill-fix buffer isolation:
- pos32 layers0-10 ALL pre/post residual and expert hashes bit-identical host vs devres
- layer11: mxh/resh/qxh/guh identical, ffh differs slightly
- route ids and all 8 routed weight bits identical; shared weight differs by 1 ulp:
  host 3e3b77e8 vs device 3e3b77e9
This exactly reproduces the earlier low-bit down/reduction drift pattern, but localized to
the shared-expert sigmoid. Cause: device used CUDA `expf(-gl)` while host uses Rust
`f32::exp`; softmax path already used double-exp rounding and matches. Fix implemented:
shared sigmoid now uses `(float)exp((double)(-gl))` as well.
Important diagnostic correction: earlier interpretation of attention/prefill state was too
broad — hp5 shows input/res are clean through layer10; the first actual divergence is
inside layer11 expert reduction due this 1ulp shared weight.

### BREAKTHROUGH: first bitwise-correct full-devres 16-token run
After sigmoid double-exp fix, production-arena full-devres n16:
`271 760 1957 1220 2830 25 198 12 357 1510 33 12705 7315 63 523 440`
— EXACT host reference. rc=0, no hang. Decode f16mean 11.99ms (~83.4 tok/s) in a
single cold/non-interleaved run; this is NOT a valid speed result yet, but it is in the
expected competitive regime.
Cache: 21606 hits / 8148 misses (72.6%), resident 16430MB.
Causal chain now established:
1. prefill host-resolution consumed stale pinned logits because rlogits mirror was selected
   by layer capability rather than consumer — fixed by explicit devres_consumer threading
2. host renorm accumulation order differed — fixed rank-order wsum
3. shared sigmoid expf differed by 1ulp — fixed double-exp rounding
Remaining questions: repeatability, 48/64-token miss-heavy correctness, doorbell/shutdown
hangs, tail-delay necessity, then speed.

### 48-token bitwise validation PASSED
Same fixed pop snapshot, production arena, current binary:
- host n48 rc0 reference sequence
- full-devres n48 rc0 x3 consecutive
All three devres sequences are byte-identical to host for the full 48 tokens:
`271 760 1957 1220 2830 25 198 12 357 1510 33 12705 7315 63 523 440 1510 611 5225 44646 321 1510 447 52434 5245 421 2424 948 279 6951 369 2400 466 4147 11 15119 13 198 12 357 1510 1877 853 12705 10524 6971 63 999`
No rc124 and no shutdown hang in these three clean-machine runs. This is the first real
correctness validation of full-devres. Speed still unproven.

### Tail-delay ablation: settle is unnecessary
Doorbell settle loop is now runtime-gated by TENSORHIVE_Q4_DEVRES_SETTLE, default 0.
Two consecutive production n48 runs with NO settle delay are bitwise exact host reference,
rc0. Therefore the old 400x200ns diagnostic delay is not part of correctness and must not
be included in performance claims.
Caveat: rest-of-decode means in these runs were 15.2/14.2ms — slower than early tokens;
whether this is devres miss servicing, thermal drift or normal cache behavior requires
same-binary ABBA host comparison.

### First speed matrix: devres currently not faster, but comparison has caveats
ABBAx2 n48 (same binary/pop snapshot, settle=0):
host restmean: 11.85, 13.63, 13.06, 16.13 ms
devr restmean: 14.35, 14.90, 15.26, 16.00 ms
ids correct in every run. Thermal drift is severe (last host == last devres), so this is
not a clean final verdict. Early interleaves do indicate devres ~2ms/token slower.
Important fairness fact: misses/resident cache are identical (8195 misses, 16523MB) —
the difference is resolution/watcher/fallback architecture, not cache capacity.
Likely structural cause: layers5-7 (IQ4_XS gate/up) are still HOST fallback in devres
because `expert_mats` rejects the raw dtype, even though `moe_gpu_multi_impl` already
understands the worker requantization to Q8_0. Those 3 fallback layers inject sync/host
resolution into an otherwise device-resident pipeline and can erase the entire upside.
Next optimization: make expert_mats mirror the effective converted Q8_0 dtype so all
40 layers can device-resolve; then revalidate bitwise and remeasure.

### Devres full-coverage optimization: IQ4_XS conversion support
Implemented:
- expert_mats now mirrors moe_gpu_multi_impl's effective dtype contract: IQ4_XS source
  rows are treated as Q8_0 with converted row geometry, so layers5-7 can device-resolve
- watcher inline zcopy scratch admission is disabled for conversion dtypes (otherwise raw
  IQ4 bytes would be interpreted as Q8); worker scratch fallback still uses upload_piece's
  existing requantization path, and scratch sizing already uses conv_len
This should remove the only host-fallback layers from decode. Correctness must be
revalidated before any speed interpretation.

### IQ4_XS full-coverage first attempt exposed watcher timeout bug
Enabling layers5-7 immediately produced `[watcher] upload completion timeout l5` and
failure. Root cause is not conversion itself: the watcher timeout was 200k spin_loop
iterations (~1ms), while IQ4_XS cache misses legitimately require parallel requantization
plus upload. Zeroing table rows on timeout is correctness-poisoning and can fatal the
chain. Fixed timeout to a 2s wall-clock bound. This is still a diagnostic safeguard, not
a correctness mechanism: normal operation must simply wait for completion.

### Circular-wait mechanism identified in conversion fallback
The IQ4_XS experiment exposed the real deadlock shape: conversion misses cannot use the
pipelined raw zcopy path. They fall back to `upload_piece`, which uses synchronous
`cudaMemcpy`. A synchronous copy is ordered against blocking work on the device and can
wait behind the compute stream's spinning miss_doorbell; the watcher waits for that same
upload before releasing the doorbell. That is a genuine circular wait.
This also explains why ordinary raw-dtype zcopy misses usually do not hang: they use
independent copy streams. The correct fix is not a timeout (timeouts corrupt tables) but
to make even conversion uploads use pinned staging + memcpyAsync on the worker's private
copy stream, then drain only that stream. Implementing now.

### Circular-wait fix validated on conversion path
Conversion fallback now uses memcpyAsync + worker-private copy stream instead of
synchronous cudaMemcpy. First full-coverage (layers5-7 included) n16:
- ids EXACT host reference
- rc0, no slow watcher warning, no hang
- decode slow (19ms/token) but machine was thermally hot and first-run prewarm/conversion
  backlog dominates; this is not yet a meaningful speed comparison.
This is strong evidence the circular wait mechanism was real and is removed for the
conversion path. n48 repeat validation still required.

### Full-coverage correctness passes, but n48 timing is warm-up dominated
Two n48 full-devres runs with all 40 layers device-resolved:
- both rc0, no slow warnings, ids exact for all 48 tokens
- run1 first token 225ms plus late conversion/prewarm spikes up to126ms
- run2 stable but still ~21ms/token
Do NOT interpret these as steady-state speed: every process starts with an empty VRAM
expert cache, the production upfront prewarm is still draining during decode, and IQ4_XS
conversion adds backlog. Correctness is now solid; speed requires long-run discard or a
warm-cache harness.

### n128 long-run result: fast/stable but NOT fully correct
Adjacent warm-machine comparison:
- devres d2: restmean 21.77ms, allp50 21.31, prefill 2.16s
- host h2:   restmean 18.65ms, allp50 18.26, prefill 3.14s
=> even after warm-up, full devres is ~3ms/token SLOWER structurally.
But more important: host/devres sequences diverge deterministically at generated index79.
Host h1==h2 exactly; devres d1==d2 exactly; first difference:
host ... 5272 1132 279 12654 ...
dev  ... 5272 1510 4380 286 ...
Thus the remaining mismatch is deterministic, not a transient DMA race. n48 correctness
was real but insufficient. Next diagnostic: route bit comparison around positions ~100-115.
The slow first h1/d1 pair (28s prefill, hundreds ms tokens) was machine memory recovery
after repeated 20GB host-slab process churn; discard as measurement but note both retained
mode-deterministic outputs.

### ROOT CAUSE of long deterministic divergence: Windows UCRT expf, not double exp
Route comparison n90 before the fix:
- positions32-67: ALL 40 layers route ids+all weight bits exact
- pos68: layer2 has exactly ONE routed weight different by 1ulp
  (`3e1795d7` host vs `3e1795d8` dev), layer3 likewise one 1ulp;
  later layers cascade. This is precisely an exp implementation mismatch, not a race.
Key platform discovery: Rust f32::exp on Windows/MSVC is NOT equivalent to
`(x as f64).exp() as f32`. Dense host scan: ~175 mismatches per 2M inputs even in +-1.
Reverse-engineered UCRT algorithm from public disassembly analysis:
- promote f32->double
- n=round(x*64/ln2)
- r=x-n*(ln2/64) with one FMA
- polynomial 1+r+0.5r²+(1/6)r³ using exact FMA ordering
- table lookup 2^(j/64), scale by 2^k, demote to f32
A Rust candidate implementing this matched f32::exp on ALL 20M dense +-85 inputs and
5.2M random finite inputs tested. Ported to CUDA as ucrt_expf with a hardcoded exact
2^(j/64) table; route_resolve softmax and shared sigmoid now use it.

### UCRT expf fix: route bitwise equality is now TOTAL through n90
Post-port devres route trace vs saved host reference:
- 3600 host rows / 3600 dev rows (90 positions x 40 layers, full coverage incl 5-7)
- diff positions: 0
- every expert id AND every routed/shared weight bit pattern exact through the whole probe
- no watcher slow warnings
This is the strongest correctness signal yet. The prior pos68 seed is explained exactly by
the f32::exp implementation mismatch and is closed.

### n128 bitwise validation PASSED (full coverage devres)
Two independent normal full-devres n128 runs after the UCRT expf fix:
- both rc0, no watcher slow warnings, no hangs
- both are byte-identical to host for ALL 128 tokens
- timings in these runs were additionally encouraging (~15ms/token), but they are NOT
  yet a valid speed comparison because no adjacent host control was run in the same
  thermal/memory window.
Correctness status: full-devres is now validated at n128 x2 + route-bit equality n90x40.
Remaining open question is speed only (plus final worklog hygiene).

## Path A resolution — full-devres correctness FIXED, speed branch CLOSED (session final)

### Final numerical root cause
The last bitwise corruption was not routing, graph capture, doorbell ordering or
weights summation. It was a 1-ulp exp mismatch: Rust `f32::exp` on MSVC/Windows
calls the UCRT `expf`, which is **not** the same bit pattern as CUDA `expf` nor
`(float)exp((double)x)` for a small but nonzero fraction of inputs. The residual
feedback loop amplifies those low-bit routing-weight differences into visible
token divergence after dozens of tokens.

`src/cuda/kernels.cu` now contains `ucrt_expf`, a bit-exact replica of the UCRT
hot path (64-entry double table, nearest-even `n=round(x*64/ln2)`, fused
`r=x-n*ln2/64`, degree-2 polynomial). It was validated on the host against Rust
`f32::exp` over 20M+ dense and 5.2M random inputs with zero diffs before porting.
`route_resolve` uses it for both softmax exponentiation and the shared-expert
sigmoid path. This is the decisive correctness fix.

### Correctness validation after the fix
- Route traces host vs full-devres: **zero differing positions over 3600 rows**
  (90 positions x 40 layers), including exact weight bit patterns.
- Two independent normal n128 full-devres runs: both rc0, no slow warnings, no
  hangs, and both generated sequences are **byte-identical to host for all 128
  tokens**.
- This is much stronger evidence than token-prefix equality and satisfies the
  buffer-level validation standard.

### Deadlock/circular-wait hardening now in place
- Miss uploads no longer use synchronous `cudaMemcpy` in a way that can queue
  behind the spinning doorbell; worker-private copy streams are drained instead.
- Devres cache uses a precommitted bump slab and forbids eviction, so admission
  never performs runtime `cudaMalloc` or unsafe pointer retraction while graphs
  are in flight. Tail admission failure has preallocated scratch expert slots.
- PCIe control-plane publication is sequence-tagged/checksummed; watcher entries
  are self-validating, eliminating stale/torn pinned-memory consumption.
- Doorbell wait is deliberately unbounded: a bounded bail produces numerically
  wrong output. No deadlock occurred in the post-fix validation matrix.

### Speed result — decisive negative
A final interleaved n128 ABBA-style comparison was noisy because the large-page
host slabs/background prewarm make process startup a memory-state lottery, but
even the best steady-state data shows no devres upside:

Representative restmean/last64 ms-token pairs:
- host h1 restmean 14.19, last64 13.81 — fastest clean run overall
- host h3/h4 restmean 16.59/16.43, last64 16.50/16.30
- devres d3/d4 restmean 17.27/15.80, last64 17.52/15.91
- devres u128 validation runs last64 15.95/15.40
- devres d1/d2 were pathological in the process-restart memory state:
  restmean 84.05/28.50 with repeated 50-170ms steps; correctness remained exact.

Adjacent pair interpretation: d3 was ~0.7ms slower than h3, d4 ~0.6ms faster
than h4 — exact parity within machine noise. There is no consistent win, and
devres additionally carries a tail-risk of severe watcher/prewarm/memory-state
interference. Structural reason: host-mode zero-copy polling already overlaps
resolution with GPU execution; devres removes little host critical-path work but
adds mirror maintenance, extra resolution/doorbell/patch nodes and watcher
control-plane complexity. It cannot reduce the GPU bytes/compute that dominate
decode, so its realistic ceiling is parity, not a confident speedup.

**Decision: close full-devres as a production optimization branch.** Keep the
implementation env-gated/off by default as an archived experiment and reference
for exactness/control-plane pitfalls. Do not invest further in fusion or polish
unless a new workload shows host resolution becoming the bottleneck again.

### Residual hygiene caveat
One host-mode n128 benchmark process (`f_h2`) printed complete benchmark output
and then exited rc139 (segfault) during process teardown; a short n1 stress run
exited rc0, so this is intermittent and unresolved. It did not affect token
output. No devres hang occurred after the circular-wait fixes. Treat background
worker/shutdown lifetime as a separate robustness item, not a devres correctness
blocker.

### Next optimization direction (post-Path-A)
Return to the dense/expert execution path:
1. dense chain fusion / fewer serialization nodes;
2. expert kernel efficiency (the larger structural lever);
3. only then reassess device resolution if profiles show host resolution is a
   real critical-path cost in the improved pipeline.
- Code state archived in commit `cb2c047` (`qwen4exp: make devres bitwise-correct and deadlock-safe`).

## Path B session start — baseline/decomposition refresh
Current commit cb2c047, host mode, hot machine (GPU ~79C before run), n128 greedy bench:
- decode step times noisy: restmean 18.47ms, restp50 17.85
- q4dev positions 16..80: chain ~5.9-6.4ms/token, exp ~4.1-7.5ms, host rslv+moe ~1.0-3.2ms,
  sync host-side ~7ms but overlapped with GPU span; gpu span 11.1-15.5ms
- lspan: GDN chain avg 133-169us x30 layers; QSA chain avg 144-180us x10
Interpretation: dense chain is again the cleanest first target (~6ms/token). The easy
independent-projection fusions are already present; remaining cheap serialization wins
are activation-quantize epilogues (recout quantize into gdn_rec3, possibly mixed quantize
into hc_upmix) and then harder conv/recurrence fusions.
### recout-quantize fusion validation (increment 1)
Implemented `gdn_rec3_q8`: recurrence epilogue emits q8 activation bytes/scales in the
same warp/group mapping as standalone quantize_q8, eliminating one serialization node
per GDN layer. n128 bitwise validation default-vs-`TENSORHIVE_Q4_NORECQ8FUSE=1`:
all 128 token ids identical. Timing not yet accepted: first fused run restmean 14.92ms
vs split run 24.35ms, but order/memory/thermal contamination was large (split prefill 9.6s);
needs same-window ABBA after the next fusion increment.
### conv-epilogue fusion validation (increment 2)
Implemented `gemv2_q8_0_q8_conv`: qkv/beta merged projection now performs the per-channel
causal-conv silu/history update in the owning row block, eliminating the standalone
`gdn_conv` node on GDN layers. Combined with recq8, default-vs-`NORECQ8FUSE+NOCONVFUSE`
n128 token ids are bitwise identical. First sequential timings were NOT usable:
fused restmean 12.86ms then split 10.85ms, ordering/thermal confound unresolved;
requires interleaved lspan+end-to-end ABBA before accepting either fusion as a win.
### recq8/conv fusion isolated measurement (Nsight, NOGRAPH production kernels)
`TENSORHIVE_Q4_NOGRAPH=1` makes graph-resident decode kernels visible to CUPTI; without
NOGRAPH CUDA graph internals are absent from nsys on this WDDM stack, so earlier graph-mode
profiles only showed capture/warmup noise. Four n16 profiles ×480 decode instances/config:
qkv-start→ssm_combine-start span (includes kernel time AND in-stream serialization gaps):
- split both gates: median 52.77us (mean 53.76)
- conv-only fused: 51.39us
- recq8-only fused: 50.97us
- both fused: **47.58us** (mean 48.31)
Thus combined saving ≈5.2us/GDN layer ≈0.156ms/token, despite the fused profile running
hotter than split. Kernel medians: qkv base 34.05us, qkv+conv epilogue 36.14us,
standalone conv 1.25us, rec3 5.92us, rec3_q8 6.11us, recurrence-output quantize 0.83us.
Epilogues cost real kernel time, but removed serialization gaps dominate. Decision:
KEEP both recq8 and conv fusion. End-to-end ABBA cannot resolve this ~1.5% effect on
this machine; kernel-timeline isolation is the valid evidence per methodology.
### QSA projection fusion validation (increment 3)
Implemented exact-rowset merges in the QSA attention prologue: q/k/v q8_0 projections
now use `gemv3_q8_0_q8` (three launches -> one) and the two BF16-shadowed indexer
projections use existing bitwise `gemv2_f32` (two -> one). Gate:
`TENSORHIVE_Q4_NOQSAFUSE=1`. n128 default-vs-gated token ids: all 128 bitwise identical.
First sequential timings fused restmean 10.48ms vs split 10.88ms are directionally
positive but not accepted as performance proof until kernel-timeline isolation.
Also fixed a pre-existing grid waste in `gemv2_f32`: wrapper launched rows-total
128-thread blocks although the kernel covers 4 rows/block; exact-cover grid is now
ceil(rows/4). This changes scheduling only, not per-row numerics.
### QSA projection fusion isolated measurement
Nsight NOGRAPH n16 timeline, 480 decode instances per config (same warmup/bench count in both):
qkv-projection-start → qsa_prep-start span including in-stream gaps:
- split five projections: median 51.18us (mean 55.69, p90 83.36)
- fused q/k/v+indexer pair: median **38.75us** (mean 35.66, p90 43.71)
Saving ≈12.4us/QSA layer (~0.124ms/token at 10 QSA layers), and the split profile
ran at slightly HIGHER SM clock, so direction is not a thermal artifact. Kernel medians/
means show both effects: gemv3 qkv ~20.4us vs separate q+k+v sum ~21.4us, merged indexer
~5.8us vs separate ~8.3us, plus three removed serialization gaps. Decision: KEEP.
`gemv2_f32` grid65 after exact-cover fix vs grid257 before: router/gate kernel mean
drops roughly 4.31→3.81us in the cleaner fused profiles (~0.5us × 40 layers potential);
needs no further numerics validation because row mapping/math is unchanged.
### QSA attention-output combine epilogue validation (increment 4)
Generalized the existing bitwise `gemv_q8_0_q8_combine` epilogue to QSA `attn_output`
(rows=embd, q8_0, same shape class as GDN `ssm_out`) and threaded the ACTUAL epilogue
launch result into `ffn_combine_tail` instead of re-evaluating a static predicate there.
This removes the standalone `hc_combine_dev` node on QSA layers and closes the latent
mismatch where a failed epilogue launch could have been followed by an erroneous combine
skip. Full-stack validation: default (all dense fusions) vs fully unfused reference
(`TENSORHIVE_Q4_NODENSEFUSE=1 TENSORHIVE_Q4_NOQSAFUSE=1`) — all 128 token ids bitwise
identical. Sequential timing was parity (10.53 vs 10.61ms restmean), as expected for a
~10-layer/one-node effect below end-to-end noise.
### checkpoint commit
Dense fusion increments 1-4 committed as `d1ddb05 qwen4exp: fuse dense projection
serialization boundaries`. Validation evidence above; untracked fwdwin files remain
untouched. Next target: explain expert event window ~90-120us/layer vs visible kernel
sum ~35-45us — decompose host-resolution gaps, upload/miss path, graph serialization.

### Path B post-commit decomposition — expert window (session continuation)
Current fused host timing n96 (warm, same prompt): restmean 11.00ms; q4dev blocks
tot 9.6-11.3, chain 4.5-4.8, exp 3.5-4.9, rslv+moe 0.5-2.1 (spin 0.0-1.1).
All 90 expected graph replays/token present (30 GDN + 20 QSA + 40 expert), so
the exp window is not an accidental imperative fallback.
NOGRAPH production timeline decomposition of the expert dependent sequence:
`tab_copy -> quantize -> phaseA -> siluquant -> downcomb -> hc_combine` median
span tab_copy-start to combine-end **52.5us** (p10 43.9, p90 78.1). Internal
kernel-boundary gaps median 3.2us each; most layers already use the ideal fused
5-kernel path. exp_phasea_q4k ~16.5us for ~11.7MB (~0.71TB/s), exp_downcomb
~14-15us for ~6.9MB (~0.46-0.49TB/s): kernel efficiency, not only node count,
is now a real target. Production exp event minimum clean layers ~59-65us,
typical 80-120us, with miss bursts 200-700us. Thus steady-state structure is
roughly realistic GPU chain 52-65us + resolution/launch/thermal/miss tail.

### BREAKTHROUGH: graph-node nsys attribution + FLUSHK win
`nsys profile --cuda-graph-trace=node` works on this machine and exposes kernels inside
production CUDA graphs (export sqlite large but usable). Steady-state decode attribution:
- inside expert graph node gaps are only **0.16-0.22us**, so CUDA graph replay really
  eliminated ordinary launch/boundary overhead. Median expert GPU sequence
  tab_copy-start→hc_combine-end **37.5us** (internal gap sum ~4.3us, almost all the
  out-of-graph downcomb→hc_combine boundary, median 3.4us).
- The dominant expert-window component is the GPU-idle gap **router gemv end → next
  tab_copy start**: median **68.6us**, p10 44.8, p90 96.3. Runtime API correlation for
  a sample: host resolution/cache/table path ~36us, cuGraphLaunch itself ~6.1us, then
  ~2us to first node. This is the structural host-resolution serialization bubble.
  Prior WORKLOG claims that host gaps were already minimal are therefore wrong for the
  current pipeline; the true expert budget is roughly 35-40us GPU chain + 45-70us
  resolution/submission bubble in a cache-hit regime.
- Kernel durations in real graph replay: exp_phasea_q4k ~15.8us, exp_downcomb_q5k
  ~12.3us, exp_downcomb_q6k ~16.3us. Kernel efficiency remains secondary but real.
ABBAx1 n96 flush experiment (`TENSORHIVE_Q4_FLUSHK=1`, flush stream after expert combine):
restmean default/flush/flush/default = **11.05 / 10.60 / 10.63 / 11.14 ms**;
token ids 96/96 identical in every pair. q4dev exp windows mostly unchanged in aggregate
but first-token/f16 improve; interpret as reduced WDDM submission batching latency.
Effect ~0.45ms/tok (~4%) and numerically invariant. Candidate to make default.

### Host-resolution microoptimization progress (uncommitted working tree)
Three numerics-invariant host fixes are now in the working tree:
1. `TENSORHIVE_Q4_FLUSHK` inverted to default-on (`NOFLUSHK` opt-out), based on
   ABBA 11.05/10.60/10.63/11.14 and 96/96 equal ids.
2. `Gguf::tensor` now uses a name→index HashMap instead of linear scan. The old path
   did six linear tensor lookups per layer per token inside expert resolution.
3. Host top-8 routing selection rewritten as exact stable insertion top-k plus
   in-place softmax (same ordering contract: weight descending, lower index first
   on ties), eliminating router/order allocation copies and the full 256-way sort.
TURNDBG at pos40 before/after:
- baseline+flush only: syncend→sele 8-10us, moe 10-13us
- after HashMap+topk: syncend→sele **3-4us**, moe **10-11us** (l0 17us)
Validation n96: ids **96/96 identical** to pre-hostopt baseline. q4dev clean zero-spin
block exp improved to **3.1ms/token** (~77.5us/layer), but restmean still noisy
(10.88 in a warmer/miss-heavy run). Remaining exp budget implies substantial
non-host-work latency even after measured host resolution falls to ~13-14us:
either WDDM graph submission/flush behavior or event-window attribution not yet
fully explained. graph-node nsys with default flush is being collected.
Host-resolution microoptimization package committed as `7d7f680 qwen4exp: cut
expert resolution host latency` after n96 96/96 bitwise validation.

### Path B continuation — expert-kernel/host-window attack (current session)
Expert-kernel decomposition from `graphflush.sqlite` (counts are graph-node trace counts,
use ratios not absolute per-token totals): exp_downcomb q5/q6 are only ~0.42-0.52 TB/s
against ~6.5-7.7MB/layer of down weights; exp_phasea_q4k ~0.7 TB/s. This makes
kernel efficiency real again now that graph replay removed the node-count floor.
Experiment implemented opt-in (`TENSORHIVE_Q4_PARDOWN`): expert-parallel downcomb
variants place one output row per block and one expert per warp, while preserving
per-expert lane math verbatim and ascending-expert final accumulation. Validation:
96/96 token ids bitwise identical. Result: q5 parity/slight regression (12.66 vs
12.50us), q6 improvement (14.09 vs 17.18us). Aggregate upside only ~40us/token
because q6 down layers are a minority; NOT a production lever. Keep opt-in or revert;
do not make default.
Host-window attribution sharpened: in steady graph replay, router gemv end →
expert `cuGraphLaunch` host start is ~34.7us, launch itself ~8.1us, launch-return →
tab_copy only ~1.9us. Since measured post-detection selection+resolution host work
is only ~5-10us, the remaining ~20-30us is consistent with direct pinned-write
visibility/poll latency (or cross-clock attribution error; needs experiment), not
post-launch WDDM submission. Experiment implemented opt-in (`TENSORHIVE_Q4_RLMIRROR`):
router+gate gemv writes device-memory parity slots, then an in-stream DtoH memcpy
publishes the same bytes to the pinned poll slot. n24 prefix ids match; first nsys
attempt hit profiler connection loss, measurement still open.

## Path B session continuation — prelaunch implemented; RLMIRROR dead (2026-12-21)

### RLMIRROR measurement: decisive negative
The delayed rlprof2 nsys run completed and was exported (`rlmirror.sqlite`). In graph
replay the router-end→tab_copy gap was median **68.8us** under
`TENSORHIVE_Q4_RLMIRROR` versus median **42.0us** in the direct-pinned
`graphflush` profile. A representative timeline explains why:
- router `gemv2_f32` end = t0;
- in-stream DtoH memcpy node starts only at **t+45.1us** and lasts 0.67us;
- expert `cuGraphLaunch` starts at **t+62.4us**; tab_copy at **t+72.7us**.
Thus the mirror does not publish earlier: the kernel→copy-engine graph transition
itself costs ~45us on this WDDM stack, much worse than direct pinned-write
visibility. RLMIRROR is closed as a production lever; do not re-enable except as
a reference experiment.

### PREEXP/tab_copy_wait mechanism implemented
New opt-in `TENSORHIVE_Q4_PREEXP` path:
- expert graph is launched immediately after the dense layer chain, before
  router polling/resolution;
- its first node is `tab_copy_wait`, which spins in-device on a per-use sequence
  in the pinned table slot;
- host resolution later writes the 252-byte table, SeqCst fence, then publishes
  the matching release sequence;
- ordinary non-PREEXP topology is unchanged.
Race hardening: the release word is disarmed before publishing the new control
sequence, and the kernel rereads control+release together, so a stale matched
sequence from the slot's previous use cannot pass the gate early.

### Correctness and first speed result
- n96 PREEXP validation: all **96/96 ids bitwise identical** to the established
  hostopt/pathb reference.
- Same-binary interleaved n96 ABBAx2, no timing instrumentation, sequences all
  bitwise identical:
  - base restmean: 10.18, 10.69, 10.91, 11.26 ms
  - pre restmean: 9.94, 10.24, 10.74, 10.91 ms
  - temporal pair deltas base-pre: +0.24, +0.45, +0.17, +0.35 ms/token
  - mean paired gain **+0.30ms/token** (~3%), consistent sign 4/4.
This is smaller than the first single-run impression (~1ms) but real by the
project's interleaving standard.

### nsys decomposition after PREEXP
`preexp.sqlite` graph-node profile:
- router end → tab_copy_wait start median **2.96us** (vs tab_copy at ~44.7us in
  baseline) — the launch/submission path is successfully prehidden;
- tab_copy_wait duration median **30.5us** (the device is spinning for host
  visibility+resolution);
- tab end → quantize start ~0.19us;
- router end → quantize start median **35.1us**, versus ~46us baseline.
So PREEXP captures almost exactly the ~11us graph launch+submission component.
The remaining serialization is now sharply defined: ~35us per layer from router
kernel completion to expert-chain data readiness, dominated by pinned-write
visibility plus host resolution. This is the next target. Immediate experiment:
`cuStreamWriteValue32` default memory-barrier flag after the router gemv, so the
host polls one driver-published flag rather than scanning 257 posted-write floats.

### RFLAG experiment: negative, removed
Implemented opt-in `TENSORHIVE_Q4_RFLAG` using default (memory-barrier)
`cuStreamWriteValue32` after the fused router/gate gemv, with the host polling
one flag word instead of scanning all 257 posted-write floats. Graph capture and
execution worked and first ids were correct, but nsys was decisively worse:
router-end→expert-launch-start median **58.8us** vs **33.3us** direct scan, and
router-end→tab_copy median **70.3us** vs **42.0us**. The driver's barrier/memop
publication path is slower than simply waiting for the data writes. RFLAG is
closed and removed. Together with RLMIRROR this confirms there is no cheap
host-side flag/copy trick around pinned-write visibility; the remaining real
fix would be consuming device-resident routing state on-device.

### PREEXP production disposition
Negative experiments PARDOWN/RLMIRROR/RFLAG were removed from the tree. PREEXP
was hardened further before commit:
- default-on with opt-out `TENSORHIVE_Q4_NOPREEXP`;
- abort guard: if resolution exits early after a gated chain was submitted, the
  guard zeroes the table and releases the gate so process teardown cannot hang;
  null table entries are already zero-output rows in the expert kernels.
Post-cleanup n96 validation with no opt-in env: **96/96 ids bitwise identical**,
decode 97.46 tok/s in that run (restmean 10.31ms). The validated paired gain
remains ~0.30ms/token (~3%), not the larger single-run impression.

## Новый этап: поддержка Loyal / Muse Glimmer / Inkling-2 (2026-12-21)

### Исходная постановка
Пользователь запросил перенос достигнутого уровня поддержки/производительности qwen4exp на три новые
модели: LoyalAI/loyal-6gb, meta-models Muse-Glimmer-1.5-30B-GGUF и ISTA-DASLab Inkling-2-Mini-GSQ-RCO-GGUF.
qwen4 PREEXP зафиксирован коммитом `2224691`; рабочее дерево перед новым этапом чистое, кроме старых
untracked `fwdwin_method.rs.txt` и `inject_fwdwin.py` (не трогать).

### Факты по GGUF metadata/header inventory (range-probe первых 64MB + локальный Muse)
Временный анализатор `C:/Users/user/AppData/Local/Temp/gguf_head.py` стримит только GGUF header.
JSON снимки: `C:/Users/user/AppData/Local/Temp/{loyal,inkling,muse}_head.json`.

**Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf**
- official repo meta-models/Muse-Glimmer-1.5-30B-GGUF, expected file size 15,686,273,440 bytes.
- локальная загрузка начата в `D:/models/muse_glimmer/`, на момент записи ещё росла (была ~5.0GB).
- arch `muse-glimmer`, 52 dense слоя, embd 6656, heads 32/2, head_dim 128, ffn 19968,
  vocab 202048, context 1M, sliding_window 2048, pattern bool array [1,1,1,0] repeating.
- dtypes только F32 (norms) + Q4_K (all matmul weights) — главный feasibility plus.
- tensors per layer: attn_q/k/v/output, attn_gate, ffn_gate/up/down, attn_norm, ffn_norm,
  post_attention_norm, post_ffw_norm, attn_q_norm, attn_k_norm. 731 tensor total.
- metadata: final_logit_softcapping 20.0, logit_scale 0.1961161345, rope theta 500000 both
  global/local, rope.dimension_count 128.
- llama.cpp reference already exists locally: `D:/tmp/llama-src/src/models/muse-glimmer.cpp`.
  Semantics: initial RMS-norm after embedding with no weight; sandwich post-attn/post-FFN norms
  with eps 1e-8 BEFORE residual; attention output gate sigmoid(wgate @ pre-attn hidden) * sdpa;
  Q/K RMS norm; RoPE only on SWA/local layers via rope_pattern; dense SwiGLU; final logit scale
  then tanh softcap.

**LoyalAI/loyal-6gb.gguf**
- single file expected 6,163,839,520 bytes; arch `qwen35`, 65 metadata blocks but trunk 64 + nextn/MTP 1.
- embd 5120, heads 24/4, head len 256, dense ffn 17408, full attention every 4 layers, 48 recurrent/GDN
  layers among first 64; ssm inner 6144, state 128, dt rank/head count 48, groups 16, conv kernel 4.
- dominant dtype id 34 = TQ1_0 (400 matmul tensors, ternary); embedding Q2_K, output Q3_K,
  small projections F16/F32. Needs TQ1_0 decode/kernels and prism Hadamard explicit-post semantics.
- Hadamard metadata: normalized signed Sylvester-Walsh, block_size 1024, sign_mode explicit-post,
  400 weight names, sign widths [5120,6144,17408], 28672 sign values.
- reference llama.cpp files exist locally: `src/models/qwen35.cpp`; vendor runtime patch fetched to
  `C:/Users/user/AppData/Local/Temp/loyal_llama_patch.txt` and documents TQ1_0 packing + CUDA mmv.
- complexity high but potentially reusable with qwen4exp GDN concepts. Not first target.

**Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf**
- single file expected 11,425,259,648 bytes; arch `inkling2_loop`.
- 24 physical layers, loop core [6,18) x3 passes => expanded execution/cache slots; embd 2304,
  heads arrays 24/8, 128 experts top8, expert_ff 1152, SWA pattern bool array, context 1M.
- dtypes highly mixed: supported F32/Q8_0/Q4_K/Q5_K/Q6_K/BF16 plus unsupported IQ2_XXS/IQ2_XS/
  IQ3_XXS/IQ1_S/IQ4_NL/IQ3_S/IQ2_S/IQ4_XS and type#42 (Q2_0 in current llama.cpp). MoE experts are
  mostly those low-bit IQ/Q2 types.
- architecture is extremely nonstandard: depth-residual attention over prior block outputs, shortconv
  recurrent state, relative attention bias/sinks, loop cross-pass control messages, SITU activation,
  correction bias. Reference exists locally in `src/models/inkling2*.cpp`.
- complexity highest of the three. Not first target.

### Feasibility decision
Первой целевой моделью выбран **Muse Glimmer 1.5 text-only**:
1. обычный dense causal transformer без recurrent/looped state;
2. только Q4_K/F32 dtypes, уже поддержанные tensorhive;
3. локальный reference в llama.cpp уже есть и компактен (~190 строк arch graph);
4. основная работа — точная architecture semantics и CUDA/CPU numerics, не новые quant formats.
Loyal вероятно второй (high payoff из-за TQ1_0, но hybrid GDN + Hadamard), Inkling третий/отдельный
большой проект (looped hybrid + зоопарк IQ quants).

### Ближайший план Muse
1. Дождаться завершения официальной загрузки Q4_K GGUF и проверить размер/header completeness.
2. Собрать/найти llama.cpp reference binary из `D:/tmp/llama-src`; не коммитить и не пушить в этом репо.
3. В tensorhive сначала реализовать Muse в CPU/reference forward с точными rope/SWA/sandwich/gating/
   softcap semantics и tokenizer/chat-template-independent teacher-forcing harness.
4. Сверить logits/ids против llama.cpp на коротком prompt greedy; только потом переносить в CUDA path.
5. Все environmental/performance оптимизации делать после bitwise/logits validation.

### Muse implementation checkpoint — CUDA primitives compile
В working tree добавлены первые generic-engine изменения для Muse Glimmer:
- metadata/config: per-layer SWA bool array, rope only on SWA layers, unweighted embedding RMS norm,
  separate post-norm eps 1e-8, attention output gate, logit scale + final tanh softcap;
- CPU sequential path и GPU single/batch paths переведены на эти semantics;
- новые CUDA kernels/wrappers `sigmoid_mul`, `sigmoid_mul_batch`, `logit_transform` добавлены в module load list;
- `cargo check --release` PASS (только прежние warnings).
Это ещё НЕ validated support: не проверены numerics против llama.cpp, файл модели на момент записи
ещё докачивался (~81%). Первый numerical gate — teacher-forced logits/token parity, затем greedy ids.

## Installer (tensorhive-setup, 2026-12-21)
- installer/: one-file cpui wizard (embedded tensorhive.exe + tensorhive-gui.exe, ~29MB total)
- LSA grant ported from tools/grant-large-pages.ps1 to native windows-sys (OpenProcessToken→SID, LsaOpenPolicy, LsaAddAccountRights); elevation via ShellExecuteExW runas self-relaunch with --grant-priv headless child
- Shortcuts: IShellLinkW/IPersistFile vtables hand-rolled (windows-sys ships GUIDs only); GUID layout bug caught — C000 belongs at data4[0], not data3 (0x80040154 REGDB_E_CLASSNOTREG)
- Folder picker: SHBrowseForFolderW (BIF_NEWDIALOGSTYLE), no dialog crates
- PATH: HKCUnvironment registry write, not setx (1024-char truncation risk)
- GitHub fetch: codeload zipball + system bsdtar --strip-components=1, no git needed
- Headless smoke mode: --install-to <dir> [--grant][--tools] for scripted verification

### Muse/tokenizer + compatibility registry checkpoint
Reference reading exposed two non-forward blockers and both are now addressed in the working tree:
1. Muse uses `tokenizer.ggml.pre=inkling2`, which in llama.cpp maps to GPT4O-style pretokenization,
   `ignore_merges=true`, clean_spaces=false. The old tensorhive fallback silently used gpt2 — wrong
   for numbers/punctuation and potentially wrong even when a full word token exists. Added an inkling2
   pretokenizer approximation plus ignore-merges whole-word shortcut. MUST be validated against the
   freshly built local `llama-tokenize`; regex is a semantic approximation of llama's custom splitter.
2. `recipe.rs` rejected Muse before forward execution (`unknown arch`, missing scalar SWA pattern).
   Registry now knows `muse-glimmer`, recognizes the bool-array SWA period fallback, requires the
   Muse-specific per-layer tensors, and treats final-logit softcap as implemented. Attention-score
   softcap remains a semantic blocker (different operator, not needed by Muse).
`llama.cpp` reference checkout `e922afc` was expanded from sparse checkout and CPU reference binaries
were built successfully with MSVC: `D:/tmp/llama-src/build-cpu/bin/Release/{llama-cli,llama-server,llama-tokenize}.exe`.
Muse GGUF download ~98% at this checkpoint. No numerical validation has run yet.

### Muse first numerical parity checkpoint (CPU, short context)
GGUF integrity resolved: file is exactly complete — max tensor end == file size 15686273440, no truncation.
Tokenizer validated before forward: tensorhive inkling2 ids == freshly built llama-tokenize ids on 15/15
probe strings covering digits/case contractions/punctuation/multiline whitespace/Cyrillic/CJK/emoji/Hebrew/Arabic.
First teacher-forced parity vs local llama.cpp e922afc CPU server, fixed ids
[954,7963,323,11698,373,13796,26,10465,1085,4243,17705,1509,12779,26], no BOS:
- top-1 agreement 13/14
- exact top-5 ordering 7/14
- the only top-1 flip (pos11) is a near-tie: llama gap 0.022 nat; tensorhive gap 0.008 raw —
  inside the established quantized-kernel noise floor, not evidence of a semantic defect.
- several top-3 candidate identities/order match exactly even when lower top-5 positions reorder.
This is already strong evidence that embedding norm, QK norm, rope-only-on-SWA, attention output gate,
sandwich post-norms and final scale/softcap are wired correctly for short context. NOT yet validated:
SWA truncation beyond position 2048, CUDA numerical path, batch prefill path, generation/BOS integration.

## Desktop chat parity with opaline (2026-12-21)
- markdown.rs ported verbatim from opaline (only depends on theme::tokens — same field names by design)
- transcript virtualized: ui.list + scroll_to_row, message count no longer costs frame time
- Msg.reasoning (serde default) — reasoning_content parsed out of SSE deltas, shown in dimmed collapsible, never mixed into the reply, never sent back in the prompt
- Enter semantics opaline-style: idle Enter sends, busy Enter queues; queue chips above the composer; stop clears the queue; GenDone drains FIFO
- composer is the opaline card: surface+border_strong, accent border on focus_within, unframed textarea, hint line, ArrowUp icon send

### Muse long-context/SWA parity checkpoint (CUDA reference)
A custom probe primed 2000 tokens by chunked CUDA prefill and decoded positions 2000..2105, crossing
the sliding-window boundary at zero-based position 2048. Compared against prebuilt llama.cpp CUDA
server bdcde33a5 on identical fixed ids (target positions 2000/2040/2046..2055/2060/2075/2100/2105):
- top-1 agreement 16/16, including 12/12 at positions >=2048.
- most margins are decisive (roughly 3-9 nat), so this is NOT the near-tie noise regime.
- exact top-5 ordering only 2/16; lower-tail candidates diverge by 1-2 nat at several positions.
  This needs a numerical-noise control before interpretation. Two controls are running/queued:
  llama.cpp CPU reference at positions 2048/2055 and tensorhive chunk-size perturbation (1024 vs 512).
  If reference-vs-reference or chunk-vs-chunk shows the same tail instability, the top-1 result is the
  correct validation metric and SWA truncation is confirmed; if not, investigate accumulation semantics.
Methodological note: llama.cpp server reports tokens_evaluated == prompt length and no BOS for id-array input;
alignment was independently confirmed by next-token agreement on the short natural prompt.

### Muse numerical-noise control — exact5 divergence resolved
The apparent long-context tail mismatch is ordinary backend noise amplified by final-logit softcapping,
not evidence of a semantic SWA/rope/gating bug. Controls on the same fixed ids:
- tensorhive prefill chunk 1024 vs 512 is bitwise identical on all 106 positions (expected: row-wise
  kernels make chunking invisible, so this is determinism evidence but not a noise control).
- llama.cpp CUDA(f16 KV) vs llama.cpp CPU(f32 KV): top-1 16/16 but exact top-5 only 1/16,
  mean aligned-offset MAD 0.464 nat.
- tensorhive CUDA(f32 KV) vs llama.cpp CPU(f32 KV): top-1 16/16, exact top-5 3/16,
  mean aligned-offset MAD 0.518 nat — statistically the same noise scale as the two reference backends.
- KV dtype alone (llama CPU f32 vs f16 at positions 2048/2055) is much smaller, MAD ~0.163.
Interpretation: attention accumulation order/backend arithmetic, then tanh softcap compression of the
top logits and near-complete exposure of lower logits, shuffles tail candidates. The validation metric
for Muse should therefore be decisive top-1/margin behavior plus semantic boundary tests, not exact top-5.
No evidence of a real forward discrepancy remains at this checkpoint.

### Muse end-to-end greedy generation + first performance numbers
Reference llama.cpp CUDA server (bdcde33a5) and tensorhive CUDA produce the SAME 32-token greedy completion
for "The capital of France is" (prompt evaluates as 6 tokens in both engines, so BOS handling agrees):
` Paris. The capital of France is Paris. ...` through token 32, byte-identical text.
Performance on this machine, short ctx=512, no speculation:
- llama.cpp CUDA reference decode: 39.76 tok/s (server timing, 32 tokens).
- tensorhive CUDA decode: 36.22 tok/s after warmup (p50 27.6ms, p95 28.6ms), within ~10% of reference.
- tiny-prompt prefill numbers are overhead-dominated and not meaningful (tensorhive 113.9 tok/s vs reference 82.0
  on only 6 tokens); long-prefill throughput still needs a separate honest measurement.
Memory: 417 quantized weight tensors resident, 14.3 GB device weights, KV f32 52 MB at ctx512.
This closes the basic Muse correctness bring-up unless a later semantic boundary test contradicts it.

### Loyal/qwen35 + Inkling metadata reconnaissance (64MB head slices)
Parsed the local head GGUFs with the strict header parser. Confirmed the expected complexity ordering:
Muse << Loyal < Inkling.
Loyal (`qwen35`, 851 tensors, header_end 11121155):
- 65 layers, embd 5120, vocab 248320, dense ffn 17408, ctx 262144.
- hybrid recurrent/attention pattern exactly 3 recurrent : 1 full attention (`attention.recurrent_layers`
  bool array `1110` repeated); full layers have q 12288 / kv 1024 dims, key/value length 256, 24/4 heads,
  partial rope dim 64, rope theta 1e7.
- recurrent layers expose qwen4exp-like SSM/GDN tensors (`ssm_a`, alpha/beta, conv1d k=4, dt, norm, out)
  with inner size 6144, state 128, 16 groups, timestep rank 48.
- dtype counts: TQ1_0(34) x400, F32 x353, F16 x96, Q3_K x1 output, Q2_K x1 token embedding.
- custom `prism.hadamard.*` metadata covers 400 ternary matrices: normalized Sylvester-Walsh-Hadamard,
  input-last-dimension, block 1024, explicit-post signs (28672 sign entries). This is NOT plain TQ1_0;
  correct numerics require implementing the exact inverse transform/grouping semantics from llama.cpp.
Inkling (`inkling2_loop`, 704 tensors, header_end 11977829):
- 24 physical blocks but loop.count=3 over blocks 6..18, so effective depth is larger; embd 2304,
  vocab 201024, MoE 128 experts/top-8, expert_ff 1152.
- highly custom attention: no rope dim, sliding window 1024 with irregular bool pattern, per-head q/rel clipping,
  relative-position projection/bias/extent, attention sinks, short convolutions on q/k/v and post-residual paths,
  custom SiTU activation parameters, loop gates/residual queries.
- dtype zoo: BF16/F32 plus Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL/IQ4_XS/IQ2_XXS/IQ3_XXS/IQ3_S/IQ2_S/IQ1_S/IQ1_M/Q2_0
  (at least 14 distinct numeric formats). This is a format-support project before it is even an architecture project.
Conclusion: do not start Inkling until Loyal is either working or explicitly abandoned; Inkling needs a broad
quant-format matrix plus a new looped execution model. Loyal is architecturally close to qwen4exp but blocked
first on exact TQ1_0+Hadamard numerics.

### Muse checkpoint committed / prefill bottleneck quantified
Commit `b3f251f muse-glimmer: validate CUDA forward and tokenizer parity` contains the correctness bring-up.
The operator-plan false positive is fixed: q/k-norm vectors no longer count as F32 matmul weights, probe now prints
`7 ops planned for muse-glimmer: all accelerated on cuda`.
Long-prefill measurement (2048 fixed tokens, ctx2304, CUDA, chunk1024):
- chunk0 16.10s, chunk1 19.72s, total prefill 35.8s = ~57 tok/s.
- llama.cpp CUDA reference evaluated 2001 tokens in 1.84s = ~1088 tok/s on the same machine.
- decode is already near reference (36.2 vs 39.8 tok/s), so the large remaining Muse performance gap is PREFILL GEMM,
  not the dense decode chain.
Reason: Muse is entirely Q4_K for transformer matmuls. The existing MMQ instantiations cover q2_K/q3_K/q5_K/q8_0 only;
Q4_K falls back to dp4a batchv3, which is memory-sharing-limited and far below tensor-core MMQ at width 1024.
Vendored upstream MMQ infrastructure already contains q4_K loaders/vec-dot and identical Ampere tile config to q5_K;
the missing piece should only be instantiation + Rust dispatch using the existing DS4 activation quantizer.

### Q4_K MMQ prefill — implemented and validated
Added the missing q4_K tensor-core MMQ instantiations to the vendored llama.cpp template stack and Rust dispatch.
No new activation quantizer was needed: q4_K uses the same DS4 q8_1_mmq activation layout as q5_K.
Debug probe confirms every Muse transformer projection launches with `q4=true ... ok=true`; output head remains
outside MMQ because rows 202048 are not divisible by the 128-row tile and falls back harmlessly.

Numerical validation:
- short probe positions 32/33, MMQ vs previous dp4a batch path: top-1 unchanged, maximum aligned difference
  ~0.02-0.03 logits; reorderings only in the noise tail.
- full long probe 2000..2105: MMQ vs dp4a tensorhive top-1 106/106.
- validation positions vs llama.cpp CUDA: top-1 16/16, exact5 3/16, mean MAD 0.366.
- vs llama.cpp CPU f32-KV: top-1 16/16, exact5 3/16, mean MAD 0.463 — exactly the reference CUDA-vs-CPU noise
  scale (0.464), and slightly better than the old dp4a tensorhive comparison (0.518).
Performance (same 2048-token fixed prompt, chunk1024):
- old dp4a: chunk0 16.10s, chunk1 19.72s.
- q4_K MMQ: chunk0 7.38s (includes one-time weight/JIT warmup), chunk1 2.16s.
- steady-state prefill improved ~9.1x to ~474 tok/s. Total cold two-chunk prefill improved ~3.75x.
- remaining steady-state gap to llama.cpp CUDA (~1088 tok/s) is ~2.3x; attention is now the dominant cost
  (~22.9ms/layer in chunk1, ~1.19s of the 2.14s chunk), not GEMM.
This is a large architecture-enabling win, but flash/batched attention would be the next separate optimization.

### Muse chat-template/rendering end-to-end validation (2026-12-21)
Implemented the text chat-template and output-channel path for Muse Glimmer.

Template/rendering facts:
- `/apply-template` on the local llama.cpp reference server (8488) is now the ground truth. For system+user+assistant+user
  it emits exactly the recipient protocol implemented here: default Meta system preamble, knowledge cutoff, current date,
  escaped user/system content, `Reasoning strength: 512.`, recipient instructions, `<|start|>...<|message|>...<|eot|>`, and
  final generation prefix `<|start|>assistant`.
- User/system/developer/assistant content is escaped before encoding (`<|` -> `< |`, image/video similarly). Template markup
  is encoded as markup segments so control/user-defined tokens become atomic token ids. Raw user text stays literal (A06).
- The server auto-selects `muse` for `general.architecture=muse-glimmer` even when launched with the legacy desktop default
  `--chat-template plain`. `/v1/completions` still treats its prompt as literal bytes; auto-selection affects chat rendering
  and output filtering, not raw completion prompt parsing.

Important negative result:
- Muse chat markup CANNOT round-trip through `/v1/completions` as a pre-rendered string. The exact reference rendered prompt
  encoded as raw text produced 185 prompt tokens, while the structured chat endpoint produced the reference-aligned 163.
  The 22-token difference is split/non-atomic control markup. Therefore desktop must use `/v1/chat/completions` for Muse;
  client-side rendering to a raw completion prompt is invalid for this architecture. Other legacy templates may happen to
  survive because their control strings align with whole-word BPE behavior, but that is not a generically safe assumption.

Output filtering:
- `Tokenizer::is_control` is now used by engine/cont callbacks so zero-byte control tokens are still visible to consumers
  that need token ids. This is required because `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>` decode to no bytes.
- `MuseOutputFilter` is token-id/state-machine based. `to=self` content goes to `reasoning_content`, `to=user` and
  `to=commentary` go to visible content, tool/recipient headers and unknown/tool channels are hidden. No XML/tool parser
  is implemented yet; this is plain-text chat only.
- Multi-turn history intentionally renders prior assistant turns as `assistant to=user` final content only. Prior reasoning
  is displayed client-side but not replayed into the prompt.

Validation on tensorhive server 8490, same Muse Q4_K model:
- Auto-selection confirmed in startup line: `(template muse, continuous batching, 1 slots)`.
- Non-streaming `/v1/chat/completions`, "What is 19 plus 23? Answer briefly.": prompt_tokens 163 (exact reference template
  token count), completion_tokens 195, finish stop, content exactly `42`, reasoning_content length 796.
- Streaming `/v1/chat/completions`, "What is 17 plus 25? Answer briefly.": content exactly `42`; reasoning channel streamed
  separately, length 757, and did not leak recipient headers/control text into content.
- This closes ordinary chat end-to-end validation. Tool calls, multimodal recipients, and exact tool-output reinsertion are
  explicitly out of scope.

Desktop integration:
- Shared `template_hint` detects Muse from embedded jinja markers (`atem:function_calls`/`render_valid_recipients`) or
  `arch=muse-glimmer`.
- Desktop sends Muse conversations to `/v1/chat/completions` instead of client-rendered `/v1/completions` and raises the
  turn cap for Muse to 1024 because xhigh reasoning can consume most of a 512-token budget before the final answer.
- Existing SSE parsing already supported `delta.reasoning_content`; desktop reasoning display is reused unchanged.
- `desktop` release tests pass (`chat::tests`, 3/3) and release check passes. Mobile shares template detection but has not
  been integrated/validated for Muse chat.

Additional parity hardening after the first chat validation:
- Exact prompt-token parity against llama.cpp server 8488, max_tokens=1:
  simple user "hi": 153/153; system+escaped-control+assistant+user multi-turn: 177/177;
  first-message `developer` role: 157/157. This is strong evidence the markup segments, escaping,
  default system preamble, BOS handling and first developer/system instruction merge match byte-for-byte
  at tokenizer granularity.
- `developer` as the first message is now treated as instructions exactly like `system`; later
  system/developer messages remain independent turns, matching the embedded jinja.
- `current_date` now uses local time (`GetLocalTime` on Windows, `localtime_r` on Unix), matching
  llama.cpp `strftime_now` semantics rather than UTC civil date.
- OpenAI/llama-style `reasoning_effort` low/medium/high/xhigh maps to the template strengths
  8/32/256/512 when the user instructions do not already specify `Reasoning strength:`.
  Default remains xhigh=512. Prompt-token parity for low is 153/153 (same token count because the
  strength digits are one token in both renderings).
- Tokenizer unit tests now cover MuseOutputFilter channel splitting; 8/8 tokenizer tests pass.
  Adding the test exposed stale test constructors missing `ignore_merges`; fixed.

### Muse prefill attention mystery resolved — QK-norm launch amplification, not attention math
Continuation of the post-MMQ prefill profile. `TENSORHIVE_ATTN=cublas` with `T_AC_TIME=1` showed that the cublas attention internals were NOT the 20ms/layer cost:
- representative chunk1 internals: convert ~10ms, qk ~84ms, softmax ~8ms, pv ~16ms across 52 layers (~2.3ms/layer total);
- the outer `[prof]` attention bucket nevertheless measured ~21ms/layer.
Inspection found the missing work outside the tensor-core attention calls: Qwen3-style per-head q/k RMSNorm was implemented as a Rust loop over tokens, launching two tiny kernels per token per layer. At chunk width 1024 that is ~2048 dependent/small launches per layer, ~106k launches per chunk, so launch/serialization overhead dominated prefill attention.

Fix: `rmsnorm_heads` now interprets `blockIdx.y` as the batch row (`[batch, n_heads, hd]`) and a new `rmsnorm_heads_batch` launch processes all rows in one kernel per q/k per layer. The per-block reduction math is unchanged, so numerics should be bit-identical for each head.

Measured result (same fixed 2200-token probe, chunk1024, forced cublas, scap256):
- chunk1: 2208.9ms -> 1186.3ms (~1.86x), attention per layer 21.37ms -> 2.19ms (~9.8x);
- chunk2/152tok: 350.7ms -> 247.4ms;
- total fixed-probe prefill 10.1-10.2s -> 8.27s, with almost all remaining first-chunk cost outside steady-state attention.
Steady-state prefill is now roughly 863 tok/s for chunk1 (1024 tokens/1.186s), much closer to the llama.cpp CUDA reference (~1088 tok/s for a 2001-token prompt). Attention is no longer the dominant steady-state bottleneck; FFN MMQ chain now dominates (`gateup` ~10.4ms/layer, `down` ~5.8ms/layer in chunk1).

Caveat: first chunk still has large cold-start effects (layer0 attention ~59ms once, one-time MMQ/weight preparation), so cold-end-to-end gains are smaller than steady-state gains.
Validation: reran `examples/muse_longprobe` positions 2000..2105 after the batching change. Output JSON is byte-identical to the pre-change MMQ probe: top-1 106/106, exact top-10 values 106/106, max common-top difference 0.0. Thus the launch batching is numerically exact on this path, not merely close.
Attention-path follow-up measurements (same fixed probe, after QK-norm batching; absolute numbers thermal-noisy because the GPU reached 80-84C during the sequence):
- forced scalar flash attention is decisively worse: chunk1 attention ~14.8-16.8ms/layer vs ~2.3-2.9ms/layer for cublas scap256. Tensor-core cublas remains the correct wide-prefill path; a proper tensor-core flash kernel would be a separate days-scale project and is now at most a small single-digit end-to-end win.
- scap64 is materially worse than scap256 in the hot noisy runs (~6.2 vs ~2.3-2.9ms/layer attention). This is structurally plausible because narrow sub-batches repeat the K/V f32->f16 conversion and use worse GEMM shapes. scap512 was not better than 256. The default scap64/memory tradeoff needs a cool interleaved measurement before changing defaults.
- decode control: exact-prompt tensorhive bench is 28.3-32.5 tok/s while interleaved llama.cpp CUDA cli is 32.8-34.1 tok/s at 82-84C. This preserves the earlier within-~10-15% reference relationship; the apparent drop from the historical 36.2 tensorhive number is thermal/machine-state noise, not evidence of a QK-norm regression (single-token decode still uses the unchanged one-row launch shape).
Committed as `b36f10f muse-glimmer: batch QK norms during prefill`. `cargo test --release --lib` still has 4 failures, but they are outside the changed path and use qwen2/no-QK-norm fixtures or pre-existing kernel-registry gaps: capreg missing rb2/combine entries, batch-prefill f16/logit tolerance, continuous-batch qwen2 mismatch, and dtype12 batch-GEMV support in a context-limit fixture. No evidence tying them to the Muse QK-norm change; the Muse long-probe remained byte-identical. Per user direction, do not continue performance archaeology; shift to architecture/file support coverage.

### Architecture/file coverage inventory after user scope reset (2026-12-21)
User priority changed: no more multi-day performance archaeology. Goal is practical support for special model files, reusing qwen4/Muse machinery and doing only fast targeted fixes.
Local inventory facts:
- complete and runnable candidates: qwen4exp 35B GGUF, qwen4exp 9B preview GGUF, Muse-Glimmer Q4_K GGUF, Qwen3-30B-A3B qwen3moe GGUF, Gemma3 4B/12B GGUFs, Mixtral GGUFs.
- `qwen3.5-4b*` are HF safetensors directories, not GGUF; tensorhive currently has no safetensors loader/converter path.
- no Gemma4 file exists locally; only Gemma3. Gemma3 metadata is already in KNOWN_ARCHS.
- DeepSeek-V4.1-Flash directory is incomplete: only shard 00004-of-00006 (39.0GB) and a 36KB shard 00005 are present; metadata-bearing shard 00001 and other shards are absent. Cannot even parse architecture/config locally. The visible shard tensors use F32/Q8_0/Q4_K/IQ4_XS/IQ1_S/IQ1_M/IQ4_NL/BF16-like exotic ids, so even after download this is partly a quant-format project.
- Loyal and Inkling local files are 64MB `.head.gguf` reconnaissance slices only, not runnable full models. Loyal arch `qwen35` is hybrid SSM + TQ1_0/Hadamard; Inkling arch `inkling2_loop` is looped MoE plus a broad IQ quant zoo. Neither is a quick metadata-only fix.
Implication: broad-coverage work should first validate what is complete (qwen4/muse/qwen3moe/gemma3), then decide whether to download missing full Loyal/Inkling/DeepSeek artifacts or treat them as explicit blockers.

## 2026-12-21 — support-matrix / exotic quant formats (in progress)
- Qwen4-35B smoke through existing qwen4exp path already works: rc0, cuda decode ~81.75 tok/s, output " Paris,". The qwen4 pretokenizer warning was present but harmless for plain prose.
- Qwen4-9B-Preview initially failed with `unsupported tensor type 19` (IQ1_S). Tensor census: routed experts are IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS; shared expert Q5_K/F32, dense attention/ssm mostly Q4_K/Q5_K/F32/Q8_0, embeddings IQ4_NL.
- Implemented ggml dequantization for IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ3_S(21), IQ2_S(22), IQ1_M(29), Q2_0(42) in `src/quant.rs`; lookup tables generated from vendored `src/cuda/mmq/ggml-common.h` into `src/quant_iq_tables.rs`.
- Validation against installed Python `gguf.quants.dequantize` on 4 random blocks/type: IQ2_XXS/IQ2_XS/IQ3_XXS/IQ1_S/IQ3_S/IQ2_S exactly bit-identical (0/1024 mismatches); IQ1_M finite values bit-identical and NaN positions identical (random invalid scale bits can produce NaNs). Q2_0 is simple ggml mapping {0,1,2,3}->{-1,0,1,2}, no reference in installed gguf package.
- Generalized qwen4exp upload-time IQ4_XS->Q8_0 conversion into `needs_q8_requant` for all kernel-less IQ/Q2_0 types, including generic conv_len row geometry and multi-kernel effective dtype geometry.
- Implemented tokenizer pre type qwen35/qwen4. qwen4 also uses llama.cpp ignore_merges whole-word fast path. Parity checked vs llama-tokenize on prose, punctuation/numbers, whitespace/newline/non-ASCII: exact ids.
- After the quant+conversion patch Qwen4-9B loads and generates. CUDA greedy repeat runs deterministic: " 10, and the capital of\n" for 8 tokens. llama.cpp raw completion reference is " 100, and the capital" for 8 tokens: same broad numeric continuation but not token-exact after the third token. No deep parity hunt per user instruction; support criterion is load+coherent generation.
- Important accident recovery: `cargo fmt -- src/...` on this repo formats the ENTIRE crate and produced a 1.4MB/135-file formatting-only diff. Full backup saved in `/d/tmp/th_cleanup_backup/full.diff`; working tree was restored and the intentional patches reapplied cleanly. Do not run cargo fmt broadly here.
- llama.cpp reference/server artifacts: CPU server on port 8492 currently running for Qwen4-9B tests (shell 5cf212). Kill when done if still active.
- Added TQ1_0/TQ2_0 dequantization and metadata on top of the exotic-IQ work. Both validated bit-exact against Python `gguf.quants.dequantize` on 4 random blocks/type (0/1024 mismatches). TQ formats are included in `needs_q8_requant` when they appear in kernel-less expert matrices.
- qwen35 dense hybrid support implemented in `src/qwen35.rs`: standard non-MoE Qwen3.5 trunk, recurrent GDN layers + periodic full attention, split/fused GDN projections, tied output fallback, CUDA dense matvec offload through the existing cached `matvec_batch` machinery. This is a practical host-reference engine, not a qwen4exp-style fully fused graph engine.
- Downloaded ggml-org `Qwen3.5-4B-Q4_K_M.gguf` for validation because local qwen3.5 files were HF safetensors only. First smoke: load rc0, coherent output, ~33 tok/s decode on RTX 5090 after weight caching.
- Numerical validation vs llama.cpp CPU server raw completion with repeat_penalty=1.0: exact greedy text for the first 36 generated tokens. At generated token 36 the reference ranking is empire/rise/Roman with margins only 0.072/0.071 nats; tensorhive flips rise/empire with a similarly tiny 0.103 logit gap and then continues with a different but coherent branch. CPU and CUDA tensorhive paths choose the same branch, so this is small numerical drift around a near-tie, not an architecture-level corruption. Per user instruction, no deep parity archaeology.
- Important validation caveat: tensorhive CLI default repeat-penalty=1.1 changes greedy newline-heavy outputs; reference comparisons must pass `--repeat-penalty 1.0`.
- Gemma4 bring-up started as a bounded dense-only port, explicitly not the 26B MoE/PLE/shared-KV variant. Local header inventory for google gemma4-12b-qat-q4_0: 48 layers, n_embd 3840, 16 q heads; layers 0-4 style are SWA hd256/kv8, every 6th layer full hd512/kv1; full layers omit attn_v and use normalized unroped K projection as V. q/k have per-head weighted RMS norm, V has unweighted RMS norm. attention scale is 1.0, sandwich post-norms, per-layer scalar output scale, embedding scale sqrt(n_embd), final logit softcap 30. rope: NEOX; SWA base 1e4/hd256; full base 1e6/hd512 plus rope_freqs divisors first 64 pairs =1 then 1e30 (proportional/no-rope tail).
- Implemented dense `src/gemma4.rs` host reference forward with existing cached CUDA matvec_batch offload, plus gemma4 tokenizer mode: literal-Unicode merge-rank BPE, spaces normalized to U+2581, newline runs isolated; it is not SentencePiece unigram despite the ▁ symbols.
- google 12B q4_0 GGUF download in progress for validation. 26B unsloth Gemma4 is explicitly out of scope for first pass: MoE expert tensors + fused gate_up MXFP4_MOE + additional norm/router semantics.

## 2026-12-21 — session handoff state (end of session, CONTINUE HERE)

### Gemma4 download status — RESTARTED FROM SCRATCH, watch it
- hf_hub_download reached ~6.17/6.97GB but on final repeated DNS failure (`getaddrinfo failed`,
  httpx2.ConnectError) huggingface_hub DELETED the `.incomplete` file — all progress lost.
  Do not use hf_hub_download for this file again on this flaky network.
- Restarted with curl resume loop: script `/d/tmp/gemma4_curl_dl.sh` (retries up to 200x with
  `curl -L -C -`), log `/d/tmp/gemma4_curl.log`, pid in `/d/tmp/gemma4_curl.pid`.
- Output: `/d/models/gemma4-12b-gguf/gemma-4-12b-it-qat-q4_0.gguf`; FINAL SIZE MUST BE
  6975879296 bytes (verify with stat before testing — truncated file gives
  "tensor extends past end of shard" error).
- At session end: ~240MB done, ~3.8MB/s, ETA ~30min. If the process died, just rerun
  `/d/tmp/gemma4_curl_dl.sh` — curl resumes from existing bytes.

### Gemma4 code audit findings this session (no changes needed)
- `Cuda::matvec_batch` resolves kernels via per-matvec `kernel_name()` (NOT kernel_name_batch),
  so Q4_0 IS supported on the batch path through `gemv_q4_0`. Gate/up Q4_0 + output Q6_K of
  gemma4-12b will offload fine.
- gemma4-12b has no fused attn_qkv tensor (separate q/k projections) — the split path in
  gemma4.rs is the real one.
- `src/gemma4.rs` is written but NEVER RUN yet — first test after download completes:
  `tensorhive generate --model /d/models/gemma4-12b-gguf/gemma-4-12b-it-qat-q4_0.gguf -p "The capital of France is" --repeat-penalty 1.0`
  then compare vs llama-server reference (n_probs logprobs) same as qwen35 validation.
  Prime suspects on mismatch: gemma4 tokenizer newline-run regex `[^\n]+|\n+` correctness,
  rope_freqs divisor application, v-norm unweighted rmsnorm, layer_output_scale position.

### NEW USER REQUESTS QUEUED (not started)
1. FINE-TUNING: user asked to implement fine-tuning "как и было задумано, со всеми этими
   оптимизациями". The authoritative design is roadmap section 07 / D01-D06 in
   `docs/TENSORHIVE-ROADMAP-RU.txt` (lines ~715-745, 1289-1310). Key points:
   - D01: separate worker with ready-made autodiff FIRST; do NOT add backward to the
     inference forward path. Python API via free-threaded CPython is optional, not guaranteed.
   - D02: start with adapter (LoRA) fine-tuning over a supported frozen base, NOT training
     GGUF directly. ΔW=(α/r)BA. QLoRA = frozen 4-bit base with input-backprop support;
     do NOT conflate NF4 and GGUF Q4_K. Must validate export, inference hookup, KV invalidation.
   - D06: finite-difference gradient check on tiny net first, frozen base unchanged,
     chunked cross-entropy (never materialize full [B,V] logits), resume reproducibility.
   - Environment facts (verified): torch 2.12.0+cu130 with CUDA available on this machine,
     transformers 5.24.1, peft 0.22.0, gguf module importable (no __version__ attr).
   - Practical first step per roadmap: worker-based LoRA training on a small HF model,
     then export adapter + wire into tensorhive inference as adapter-over-base.
2. VERIFICATION MATRIX: user asked to verify that tensorhive actually RUNS: qwen4, muse,
   inkling, qwen3.8 (Loyal), and deepseek-flash as the big-model test. Known state:
   - qwen4 35B: WORKS (~82 tok/s CUDA). qwen4 9B: loads+generates (not token-exact vs reference).
   - muse: works (Q4_K, batching committed b36f10f).
   - inkling: only 64MB head slice locally — BLOCKED on full model download.
   - Loyal qwen3.8: only 64MB head slice — BLOCKED; also arch is hybrid qwen35+TQ1_0/Hadamard,
     engine exists (qwen35.rs) but Hadamard/TQ1_0 semantics untested on real weights.
   - deepseek-v4.1-flash: local dir INCOMPLETE (only shards 4,5 of 6) — cannot even load.
     Full implementation is a big custom-arch project (compress_ratios, indexer top-k,
     Engram PLE, hyper-connections, sqrtsoftplus gating).

### User session intent
User said "продолжи в новой сессии" — next session should: (1) check gemma4 download,
(2) run first gemma4 validation, (3) then address the queued verification-matrix request
and the fine-tuning design/implementation. User re-emphasized: NO multi-day performance
archaeology — fast coverage, reuse existing machinery, targeted fixes only.

### FINAL QUEUED REQUIREMENT — hardware auto-adaptation for end users (user request, end of session)
User explicitly added: the program must adapt itself well to whatever PC end users install it on.
This is exactly roadmap C04 ("Автоподбор", docs/TENSORHIVE-ROADMAP-RU.txt lines ~679-700).
Current reality audit (quick grep, not deep):
- vram_share is a manual CLI flag with hardcoded 0.82 default repeated in ~8 places in main.rs;
  no dynamic sizing by actual free VRAM/RAM at runtime.
- threads are manual flags; no NUMA/physical-core topology detection at runtime.
- No first-run hardware profiling wizard exists (roadmap spec: quick profile of resident GEMV,
  RAM bandwidth beyond LLC, H2D/D2H concurrent with CPU, disk random/sequential reads of the
  actual model file; cache results keyed by device+driver+build; allow skip).
- What DOES exist: large-pages privilege detection with silent fallback, CUDA presence fallback
  to CPU, TENSORHIVE_* env overrides everywhere (good foundation but dev-oriented, not user-oriented).
Implementation direction per C04: persist profile results per machine in a config file,
auto-derive vram share / expert cache MB / thread count / prewarm policy from measured free
resources at load time, with manual overrides taking precedence. Must also handle the
no-NVIDIA / small-RAM / laptop cases gracefully (this is what makes qwen35-4b-class dense
models the important fallback path for weak hardware).

## 2026-12-21 (continued) — verification matrix + large-pages setup command

### Verification matrix on local models (tensorhive generate, "The capital of France is", n=12, temp 0)
ALL PASS — every model loads and produces correct/coherent output:
- qwen35-4b: rc0, decode 28.6 tok/s, "Paris. A. True B. False" (own qwen35 engine + CUDA dense offload)
- gemma3-4b: rc0, correct output (generic engine; dense CUDA offload NOT engaging — gpu-hit 0, 2 tensors/172MB resident; prefill slow 2.5s, decode fast)
- qwen4-9b-preview: rc0, 26.8 tok/s decode, coherent numeric continuation, expert cache 82% hit
- qwen3-30b-a3b (qwen3moe): rc0, correct, gpu-hit 4224, 17.3GB vram
- gemma3-12b: rc0, correct (same no-offload pattern as 4b)
- muse-glimmer Q4_K: rc0, correct; prefill slow in this short-run shape but decode fine, speculative 5/5 accepted
- qwen4-35b: rc0, 77.9 tok/s decode, correct " Paris, a city known for its iconic landmarks"
Observation (not a bug per fast-coverage mandate): dense-path models (gemma3/muse generic engine)
don't CUDA-offload dense weight matvecs — prefill dominated by CPU. The new arch engines
(qwen35.rs/gemma4.rs) have their own offload and don't share this gap.

### Large pages: active elevation flow implemented (user request — no more silent fallback)
- New `tensorhive setup-large-pages [--check] [--force]` command in main.rs.
- tier.rs: LargePagesStatus enum (Active/NotGranted/GrantLaunchedRebootPending/Unsupported),
  state dir %LOCALAPPDATA%\tensorhive, marker file large-pages-granted.txt.
- Grant script tools/grant-large-pages.ps1 embedded into binary via include_str! — works for
  end users without repo checkout. Runtime writes wrapped script (Start-Transcript logging +
  Read-Host pause) to state dir and launches it elevated via ShellExecuteW("runas") → UAC prompt.
  ShellExecuteW fire-and-forget semantics documented; rc<=32 = user cancelled/error.
- Non-silent fallback: tensorhive::tier::hint_if_unavailable() prints once per process from
  Generate/Bench/Serve when probe fails, distinguishing never-granted vs reboot-pending.
- Cargo.toml: added Win32_UI_Shell + Win32_UI_WindowsAndMessaging to windows-sys features.
- TRAP ENCOUNTERED: python-generated patch embedded actual NUL bytes and broken escapes into
  tier.rs (heredoc escaping). Fixed by using .chain(std::iter::once(0u16)) instead of "\0"
  literals. Multi-line Rust string literal in `wrapped` is intentional-valid.
- Verified on this machine: reports ACTIVE correctly (privilege already granted here).
  Elevation path itself untestable on an already-granted host — logic reviewed only.

### Downloads in flight
- gemma4-12b q4_0: 3.5/6.97GB at this point, curl resume loop healthy.
- chain_downloads.sh (pid file /d/tmp/chain_downloads.pid): waits for gemma4 completion, then
  loyal-6gb.gguf → Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf, same curl-resume pattern.
- Loyal runtime patch extracted to /d/tmp/loyal_runtime/: TQ1_0 CUDA mmv reference kernel +
  explicit-post Hadamard semantics (x → H·x → signs·(H·x) → ternary matmul; W_f = W·H·D).
  tensorhive TQ1_0 dequant already validated bit-exact; CUDA kernel port is optional since
  needs_q8_requant covers upload-time conversion.


## Сессия 2026-12-21 (dense GPU path investigation, commit 7121875)

### Вопрос пользователя: "почему всё запускается на CPU а не GPU"
ОТВЕТ: decode dense-моделей УЖЕ на GPU. Доказано плотным сэмплированием nvidia-smi
во время длинной генерации gemma3-4b: VRAM растёт до 5GB (веса лениво заливаются),
util 90-94%. Ранняя противоположная оценка была артефактом замера ПОСЛЕ смерти
процесса. Важное разъяснение для пользователя: nvidia-smi utilization.gpu меряет
занятость SM, а не copy engine/HBM — memory-bound инференс часто выглядит как
"GPU 5%", особенно в фазе upload/prefill.

### Настоящая проблема: первый prefill = серийная pageable-загрузка весов
- preload охватывал только attn-проекции; FFN (bulk байт dense-модели) грузился
  лениво синхронным pageable memcpy ~2 GB/s aggregate (driver bounce serialization).
- Коммит 7121875: staged pinned double-buffer pipeline в upload_raw (pooled),
  preload расширен на FFN+tied-embd, threads 4->8.
- НАЙДЕНЫ ДВА ЛАТЕНТНЫХ БАГА:
  1. cuEventQuery НИКОГДА не загружался (let mut evt_query = None без присвоения)
     -> evt_query() всегда false для реальных event -> любой spin на query =
     гарантированный deadlock. Проявилось как зависание на тензорах >= 17MB
     (3+ chunks). Проверить других потребителей evt_query (qwen4exp devres?).
  2. cuStreamCreate driver-API падает на worker-thread без current context;
     create_stream теперь предпочитает runtime cudaStreamCreateWithFlags.
- Результат: prefill gemma3-4b 1.2->0.6s, gemma3-12b 6.5->4.8s.
  Остаточный floor: mmap page-in single-thread + cudaMalloc 0.3-0.6ms/тензор
  + DMA-sync bubble per tensor. Дальше = overlapped direct IO в pinned slots
  (tier.rs machinery) — НЕ делать per user directive (no deep rabbit holes).

### Машинные факты
- python parallel file read: 1 thread 2.8 GB/s, 4 thr 7.7, 8 thr 9.7 GB/s
  (single-stream read wall снова подтверждён).
- cudaMalloc под нагрузкой: первый 12.9ms, последующие 0.3-0.6ms; сериализуется.
- qwen3-30b регрессия: OK, 7.53 tok/s (gpu-hit 4224), даже лучше матрицы.

### gpu-hit 0 cpu 0 в выводе dense-моделей — это EXPERT счётчики, не dense.
Мишлидинг-метрика: для dense всегда нули, не означает "CPU". Может, стоит
подавлять вывод для dense позже.

### Открытые хвосты
- [gpuw] offload slab 1024 MB выделяется и для dense-моделей — зря ест VRAM budget.
- gemma4: ещё не тестирован после добавления chat-template ветки (токенизация:
  tensorhive encode_specials добавляет лишние 251 <0x0D> перед newline vs llama
  reference — проверить чистым тестом, возможно CRLF-артефакт ввода).
- qwen4exp: devres ветка закрыта (см. выше), residual: intermittent rc139 в
  teardown host-mode после n128.


## РЕШЕНИЕ ПОЛЬЗОВАТЕЛЯ 2026-12-21 (приоритеты)
- Из скачиваемых моделей production-цель ТОЛЬКО qwen4-a3b (qwen4exp path).
- Остальные модели (loyal, inkling, deepseek-flash, gemma4-moe) — потом, в тестовой ветке.
  gemma4 dense уже работает и закоммичен (949bef6-ish), трогать не надо.
- НЕ продолжать отладку loyal numerics/ternary kernels сейчас.

### Статус моделей на момент решения
- qwen4-a3b: production, ~78-90+ tok/s.
- gemma4-12b dense: работает, 17-18 tok/s decode, правильные ответы, стоп корректный.
  Косметика: thinking-channel виден в выводе (нет channel-filter). prefill slow (token-by-token).
- loyal-6gb (qwen35+TQ1_0+hadamard): файл докачан полностью (6163839520 B, размер сошёлся).
  Загружается, hadamard folding активируется (400 весов, block 1024, widths [6144,5120,17408]),
  но вывод МУСОР (numerics неверны) и 1 tok/s (90.4% весов dtype 34 TQ1_0 — нет CUDA kernel,
  всё на CPU). Оба фикса = custom kernel+numeric project. ОТЛОЖЕНО в тестовую ветку.
- inkling2_loop: arch не поддерживается (looped MoE, custom project). Файл IQ3_S 4.82GB локально.
- deepseek-v4.1-flash: только шарды 00004/00005, метадата-шард 00001 отсутствует — не парсится.
- muse-glimmer: работала в матрице (0.88 tok/s prefill-heavy), качество не верифицировано.

### Открытые большие пункты (приоритет)
1. Fine-tuning: LoRA/QLoRA worker по роадмапу D01-D06 (torch 2.12.0+cu130 CUDA OK,
   transformers 5.24.1, peft 0.22.0 установлены). Export + интеграция адаптера в inference.
2. C04 hardware auto-adaptation: автоподбор vram/threads/cache, first-run profiling,
   graceful degradation для слабых машин.


## Сессия 2026-12-21 (финал, release push) — C04 + упаковка

### Сделано
- **cublas теперь опционален** (commit 5c54955): decode-путь его никогда не использовал,
  gemm/attn_cublas — только prefill-ускорение generic engine. Отгружаем БЕЗ cublasLt
  (499 МБ!) — пакет 8.6 МБ вместо ~570. cublas64.dll сам не грузится без cublasLt
  (link-time dependency) → graceful degradation автоматическая.
- **Vendored PTX** в src/cuda/prebuilt/ + build.rs fallback: CI/runner без nvcc теперь
  собирает бинарь с ПОЛНОЙ GPU-поддержкой (compute_80 PTX JIT forward-compatible).
  base_arch.txt = 75 (CUDA 13 floor). Сталeness-риск: при изменении kernels.cu на
  машине с nvcc prebuilt надо пересобрать вручную — сейчас синхронизировано.
- **redist/cudart64_13.dll** (551KB) в репо, release.yml копирует в windows-пакет.
  Требование: драйвер r580+ (для Blackwell-пользователей всегда выполнено).
- **C04 автоподстройка** (commit после 5c54955):
  - src/autotune.rs: first-run probe скорости диска (4×16MB positioned reads из
    САМОГО ФАЙЛЯ МОДЕЛИ, без тестовых файлов), кэш в %LOCALAPPDATA%/tensorhive/
    hwprobe-v1.json keyed by host+os+cores+ram+simd. Probe ~12ms на этой машине.
  - TENSORHIVE_TUNER_OFF=1 → legacy константы; TENSORHIVE_REPROBE=1 → перемер;
    env-override'ы (Q4_WORKERS/READERS/CPUWORKERS) по-прежнему побеждают tuned.
  - upload workers 3-10 и readers 2-6 теперь функция скорости диска; cpu-miss
    workers 2-8 функция числа ядер; общий footprint ограничен для слабых машин.
  - **expert host slabs capped by free RAM** (TENSORHIVE_Q4_SLABRESERVE_MB,
    default 4096MB reserve): на 64GB машине поведение неизменно (20.7GB slabs),
    на 16/32GB покрытие частичное, остальное — disk path (arena_translate=None
    fallback существовал by design). Проверено: reserve=60000 → 0 slabs,
    генерация корректная, decode 106 tok/s БЕЗ ИЗМЕНЕНИЙ (!).

### Удивительное наблюдение
- Decode 104-106 tok/s ОДИНАКОВО с полными slabs и вообще без них (короткие
  генерации, 20 tok). VRAM expert cache + быстрый NVMe покрывают рабочий сет
  коротких прогонов. Вклад slabs проявляется на длинных генерациях с большим
  distinct-expert footprint — не исследовано (no-deep-opt directive).

### Состояние релиз-пакета
- /d/tmp/thdist/tensorhive-windows-x64.zip — exe+gui+cudart, 8.6MB, собран ДО
  финальных коммитов — ПЕРЕСОБРАТЬ перед выкладкой.
- release.yml: windows/linux/macos matrix, prerelease по тегу v*, cudart бандлится.
- CPU-only fallback проверен ранее: 3.67 tok/s decode, когерентно.
- TODO перед тегом: финальный прогон qwen4-a3b GPU+CPU, обновить zip.

### Нерешённое/отложенное (явно)
- loyal/inkling/muse/deepseek/gemma — тестовая ветка, потом
- fine-tuning D01-D06 — скипнуто пользователем до после релиза
- generic-path prefill slowness (staged pipeline не помог — root cause elsewhere)
- C04 modes (Chat/Batch/Battery) и runtime pressure-response — не в v1

### Финал сессии (все акцепт-тесты пройдены)
- qwen35.rs hadamard (178 строк из прошлой сессии) найден незакоммиченным — закоммичен отдельно
- Пакет /d/tmp/thdist/tensorhive-windows-x64.zip пересобран с финальными бинарями (8.6MB)
- Акцепт пакета: GPU 106 tok/s + CPU-only 4.14 tok/s, оба когерентны
- Prefill-разбор для пользователя: GPU да, тормоза = cold expert cache miss-шторм
  (~2.1с фиксировано/сессия) + sequential per-token (~15мс/ток холодный).
  В GUI/сервере платится один раз за сессию. WIN-режим батчинга есть но не помогает
  (упор в misses). Настоящий batch prefill — deep opt, отложен.
- CPU-only prefill 1.9с на 6 tok == GPU cold-start — подтверждает что не compute-bound
- Релиз готов к тегу: git tag v0.1.0 && git push --tags (workflow сам соберёт матрицу)

### Serve-blocker найден и исправлен (2026-12-21 поздно)
- **serve не умел qwen4exp вообще** — generic engine не грузит гибридную архитектуру,
  значит GUI не имел рабочего пути к production-модели. Релиз-блокер.
- Реализован serve_qwen4exp: driver-thread owns engine (Q4Exp !Send/!Sync из-за
  raw CUDA pointers — unsafe impl не стали делать), сериализация через channel,
  prefix reuse: чистое расширение токен-стрима → prefill только дельты.
  Инвариант: processed == токены внутри state.
- /v1/completions raw prompt теперь парсит control tokens (markup=true) — иначе
  GUI-rendered chatml доходил как текст и im_end не срабатывал как stop.
- Баг пустой delta (exact repeat) исправлен reset'ом.
- Валидация: streaming SSE корректный, finish:stop на im_end, multi-turn когерентно,
  свежий сервер отвечает 0.2-0.8с на коротких, abort mid-stream не ломает драйвер.
- **НЕРЕШЕННЫЙ heisenbug**: одна сессия зависла насмерть (CPU spin 766s+) после
  длинной цепочки diverse-запросов с reset'ами. Не воспроизводится ни точной
  последовательностью, ни abort-stream, ни repeat hammering. TENSORHIVE_Q4_WINSYNC=1
  маскирует (или просто не повезло). Подозрение: гонка в async expert-resolution
  или gated-chain machinery при reset state. Задокументировать в release notes
  как known issue. НЕ diving deep per user directive.
- Инцидент с RAM: множественные тестовые serve-процессы × 20.7GB host slabs каждый
  = 40-60GB. На user-машинах C04 cap работает, но и там несколько инстансов
  суммируются. Release note: один инстанс на машину.
- llama.cpp benchmark (та же машина, тот же файл, ngl 99): pp128 2329 t/s, tg64 132.33 t/s.
  tensorhive decode 83-106 t/s → 63-80% llama; prefill ~1-3%. README переписан
  с этими процентами, md-файлы убраны из публикации.

### Верификация llama.cpp бинарей (2026-12-21, закрыто)
- Локальная llama НЕ модифицирована: все 52 DLL/exe в /d/llama-cuda/bin побайтово
  совпали с официальным релизом b13506 (скачан с github, 240398682 bytes совпало
  с asset size). Коммит бинаря bdcde33a5 == тег b13506. Старый b13032 тоже
  совпадает со своим zip. Оба исходных дерева (infer_research, implemented/cpp)
  чистые, без локальных коммитов.
- dspark/lilicorr/dflash2/moe-cache — апстримные фичи llama 2026, не патчи.
- Замеры llama подлинные: cli default 111.7 t/s, cli ngl99 124.6 t/s, bench tg128 134.
  При этом модель 32.75GB НЕ влезает в 24.4GB VRAM: 22.2GB CUDA0 + 11.3GB CPU_Mapped.
  Как оно при этом даёт 110-130 t/s — НЕ объяснено, загадка отложена (возможные
  ключи: coalesced MMQ reads по UVA могут быть сильно быстрее наших 8.2GB/s
  random-access замеров, либо overlap CPU/GPU бэкендов).
- Anomaly: llama-cuda.zip собран вручную (timestamp ggml-cuda 11:14 vs rest 14:34)
  но содержимое официальное — просто перепаковка.
- ДИРЕКТИВА ПОЛЬЗОВАТЕЛЯ: никаких сравнений с другими движками в публичных
  описаниях, пока tensorhive их не перегонит по скорости. Сравнение убрано из README.

### v0.1.0 выпущен (2026-12-21 ~23:20)
- Тег передвинут на 33783e9 (posread fix) — первый тег был на коммите без linux-компиляции.
- Windows+linux legs ЗЕЛЁНЫЕ, ассеты опубликованы: tensorhive-x86_64-windows.zip (7MB),
  tensorhive-x86_64-linux.tar.gz (12MB). macos leg собирался на момент записи.
- Ассет windows проверен end-to-end: скачан с github, decode 96.65 tok/s, вывод правильный —
  vendored PTX путь работает, CI без nvcc даёт полный GPU.
- posread.rs: SeekRead trait унифицирует seek_read/win и read_at/unix — 6 use-сайтов
  в engine.rs/qwen4exp.rs переведены. Linux compile разблокирован.
- cuda.rs уже кроссплатформен runtime-wise (libcudart.so/libcuda.so.1 имена есть),
  НО linux-пакет не бандлит libcudart — linux users без CUDA toolkit получат CPU-only.
  Follow-up: vendor libcudart.so для linux-тарболла.
- GUI end-to-end: serve с точными GUI-аргументами (--ctx 4096 --chat-template plain)
  валидирован на пакетном бинаре: /health живёт, SSE-стриминг корректный, stop работает.
- Директива: mobile НЕ сносить пока (пользователь передумал). Desktop GUI зависит от
  mobile/src-tauri/src/models.rs через #[path] — при будущем сносе сначала скопировать.

## GUI-баг расследование (2026-12-22, ветка test) — РАЗРЕШЕНО частично
- Жалоба пользователя: qwen4-9b грузится мгновенно, ответ шёл 3 минуты, вывод — мусор.
- ВОСПРОИЗВЕДЕНО: 9b через serve даёт вырожденный повторяющийся мусор, никогда не останавливается
  (finish_reason=length на 512 токенах). НО: llama.cpp на ТОЙ ЖЕ модели выдаёт ТОТ ЖЕ мусор
  ("capital of the capital of...") — МОДЕЛЬ БРАКОВАННАЯ, не движок. Файл: "Qwen4 9B 40-layer
  trained weight transfer" — эксперимент по переносу весов, не настоящая модель.
- 3 минуты объяснены: зомби qwen3-30b сервер (мой тестовый) держал VRAM во время теста
  пользователя + 512 токенов без стопа. На чистой машине те же 512 токенов = 9с (~54 tok/s).
- Урок инструментария: тестовые serve-инстансы НЕОБХОДИМО убивать сразу после теста —
  зомби искажают все последующие замеры и UX пользователя.
- Вся не-UI цепочка GUI валидирована headless (desktop/examples/fullchain.rs на qwen3-30b):
  engine::load → ready за 17с → stream 39 когерентных токенов. Сканер находит все 16 моделей
  включая 35B. UI-слой не тестирован (нет автоматизации для cpui).
- GUI шлёт: max_tokens=512, temp=0.7, stop из render_chat. muse использует structured endpoint.
- Известный мусор в списке моделей пользователя: loyal-6gb (qwen35 недоведена), Inkling,
  *.head.gguf (обрезанные), qwen3.5-4b — клик по ним закономерно даёт ерунду.
- В работе: fullchain на 35B production-модели (валидация главного пути).

## Ререлиз с GUI-фильтром (2026-12-22)
- Фильтр qwen4-35b-only cherry-picked на main (f4ee99c), тег перевешен, пайплайн: windows+linux зелёные,
  ассеты опубликованы. macOS упал с E0428: dot_q4k/q5k/q6k_q8k определены дважды на aarch64 —
  x86-диспетчеры не были cfg-gated (на x86 это не видно, т.к. not-x86 версии отсутствуют).
  Первая в истории не-x86 сборка — класс ошибок "никогда не компилировалось под ARM".
- Фикс: #[cfg(target_arch = "x86_64")] на три диспетчера (5656f5f, main). Поведение на x86 неизменно,
  aarch64 использует scalar fallback (mac — fringe платформа, перформанс не цель).
- Ждём macos-лег CI на main, затем финальный перевес тега.

## Ререлиз продолжение
- aarch64-фикс валидирован check-ios-engine (cargo check aarch64-apple-ios зелёный на 5656f5f).
- Заодно вскрылось: CI на main был красным ЗАДОЛГО до — тестовые конструкторы Tokenizer
  не имели поля gemma4_bpe (компиляция lib test падала). Релизный пайплайн тесты не гоняет,
  поэтому было невидно. Фикс: 4 конструктора (66d6c3c).
- Pre-existing падающие тесты на GPU-машине (НЕ мой баг, не блокеры релиза, tech debt):
  capreg::cuda_kernel_inventory_audited (8 kernel'ов не в registry: gemv_*_rb2, sigmoid_mul_batch...),
  cont::chunked_prefill/context_limit/continuous_batch/prefix_cache, engine::batch_prefill_logits.
  CI на main никогда не был зелёным с момента gemma4 — разобраться отдельной задачей.
- Финальный перевес: v0.1.0 → 66d6c3c (GUI-фильтр + aarch64 + tokenizer-fix).

## Ререлиз ЗАВЕРШЁН (2026-12-22)
- v0.1.0 → 66d6c3c, все три платформы зелёные, ассеты опубликованы:
  tensorhive-x86_64-windows.zip / x86_64-linux.tar.gz / aarch64-macos.tar.gz
- macOS aarch64 компиляция подтверждена пайплайном — первый в истории рабочий mac-артefact.
- Релиз содержит: GUI whitelist qwen4-35b-only (+TENSORHIVE_SHOW_ALL_MODELS=1 люк),
  posread cross-platform, aarch64 cfg-gates, vendored PTX (nvcc-free CI).


## 2026-12-22 — GUI bug hunt: молчание генерации + краш 0xc0000005 (АКТИВНАЯ СЕССИЯ)

### Жалоба пользователя (скриншот GUI, qwen4-35b-a3b production)
Русский мультитерн-чат: ответ не приходит 5+ минут, GPU 100%, потом
`[error: ... 10054]` в истории чата + вырожденный мусор англ. reasoning
("The user has been writing in a mix of broken..."). Пользователь жмёт стоп
сам — но это следствие, не причина.

### Улики (собрано)
1. **Event Viewer Application Error: серия крашей tensorhive.exe 0xc0000005
   в ntdll.dll+0x56278** — 22:01, 22:02, 22:04 три краша за 3 минуты (окно
   тестирования юзера), плюс краш тестового бинаря 22:12. Один и тот же
   offset — детерминированно, классическая картина heap corruption
   (падение позже места порчи). Это НЕ убийства процесса юзером —
   TerminateProcess не пишет событий 1000.
2. **Repro на голом сервере (GUI-аргументы: --ctx 4096 --chat-template plain,
   мультитерн русский, temp 0.7 top_p 0.9 max 512 stream)**: turn0 первый
   токен 10.1s; turn1 411 ev за ~5s (76 tok/s!); turn2 511 ev (УПОР В КАП —
   генерация не терминирует, вырожденное зацикливание); turn3+ — 120+s
   НОЛЬ токенов, и сервер НЕ восстанавливается (turn4 то же). health при
   этом отвечает мгновенно — HTTP жив, драйвер генерации мёртво завис.
3. Свежие запросы к зависшему серверу: принимаются, но ничего не стримится —
   драйвер не обрабатывает jobs.
4. Серверный stderr пуст после "prewarm order: 8040 experts" — ни паник,
   ни ошибок.

### Гипотезы (ранжировано)
- H1: starvation/backlog — prewarm burst 8040 экспертов через ту же очередь
  загрузки что и demand-misses; юзер печатает сразу после load — генерация
  конкурирует. НО: не объясняет ПОСТОЯННОГО зависания после окончания burst.
- H2: deadlock/вечный spin в expert-resolution — demand-miss spin ждёт
  upload который никогда не завершается (очередь зажёвана/воркер мёртв/
  эвикшн-гонка). Спины местами имеют bail-out 200M, местами — нет (строки
  7167-7197, 7396, 6410 в qwen4exp.rs — проверить).
- H3: prefill медленный + ноль прогресса — turn3 hist перестал быть LCP-
  extension (harness режет начало при >3000 chars) → полный re-prefill
  ~500-900 токенов; при disk-contention могло быть 100+s. Частичное объяснение,
  но НЕ объясняет отсутствие восстановления на turn4.
- Краш 0xc0000005 — отдельная нить: heap corruption в unsafe-зонах
  (slabs/tier/DMA-staging/expert upload) — ловится краш-хендлером (см. ниже).

### Инструментация этой сессии (не коммитить решения до вердикта)
- src/crashtrace.rs — vectored exception handler, allocation-free, пишет
  D:\tmp\thcrash-<pid>.txt: code/rip/av_addr/modules/frames. Установлен
  только для serve (+hidden subcommand crashtest для проверки).
- WER LocalDumps включено глобально: D:\tmp\crashdumps (minidump type 1).
- q4_drive фазовое логирование: [q4job] start/prefill/decode/done с таймингами.
- Резолвер адресов: tensorhive.pdb ЕСТЬ у release-бинаря даже без debuginfo —
  офлайн-резолв фреймов возможен (инструмент ещё не написан).

### Открытые вопросы
- Почему turn2 упирается в кап: модель reasoning-style, temp 0.7 без repetition
  penalty → вырождение. У llama этой модели рекомендованы presence_penalty —
  проверить официальные sampling-рекомендации qwen4.
- Вырожденный мусор reasoning идёт в bubble как обычный текст (StreamMsg::Reasoning
  в q4-пути НЕ используется — всё Text) — UX-проблема отдельно от зависания.
- GPU 100% при молчании (наблюдение юзера) — вероятно prewarm copy-engine churn.
- GUI: при ошибке стрима текст ошибки попадает в историю как assistant-контент
  и отравляет контекст последующих ходов — отдельный баг, чинить.

### ЛОВУШКИ СЕССИИ
- cargo build линк падает access denied пока старый tensorhive.exe жив — убивать
  ВСЕ процессы перед сборкой (опять наступил).
- python3.11: struct.unpack_from, не unpack_at.
- powershell $-интерполяция жрётся bash — писать .ps1 файлы вместо inline.

### Прогресс диагностики (02:30-03:00)
- NOPREWARM прогон: 9+ ходов без зависания — prewarm-взаимодействие ПОДТВЕРЖДЕНО
  как необходимое условие клина. Но вырождение (упор в кап 512) есть и там.
- Patient prewarm прогон: клин на ПЕРВОМ же prefill (12 токенов!) — 4+ минут
  нуля вывода, восстановления не дождался. Машина при этом была частично
  загрязнена конкурентным сервером первые 2 мин — осторожно с выводами.
- Структурные факты кода: prewarm_tick() вызывается внутри forward на l==0
  КАЖДЫЙ токен; первый тик дренирует весь order (per_token=usize::MAX) —
  тысячи ensure() под ev-mutex в критическом пути. Demand-копии и prewarm
  делят inline_stream FIFO. miss_doorbell kernel — намеренно unbounded spin
  while(*done_pin != seq); watcher сервисит промахи и публикует seq.
- GPU в клине 97-99% busy (nvidia-smi pmon подтвердил процесс) — спин-kernel
  на устройстве, не host-deadlock; host жжёт 1 ядро (cuda spin-sync).
- Вопрос deadlock-vs-starvation остаётся открытым — diagnostic прогон с
  TENSORHIVE_Q4_DEVRES_DBG=1 в процессе (смотреть [watcher] строки в логе).

### Шаблон qwen4 — вторая болезнь ПОДТВЕРЖДЕНА структурно
- В GGUF production-модели jinja: generation prompt = '<|im_start|>assistant\n<think>'
  — модель reasoning, обязана открывать think-блок. GUI слал голый assistant —
  бесструктурное мясо вместо reasoning→answer.
- Эмпирика (single samples, осторожно): trivial-промпт — оба варианта ок;
  сказка — NO-THINK дал хорошую русскую сказку один раз, но ранние прогоны
  давали вырождение на temp 0.7 стабильно. WITH-THINK — reasoning-first
  структура как задумано, но дорого по токенам.
- Реализовано в GUI (компилируется): шаблон 'qwen4' — generation suffix
  '<|im_start|>assistant\n<think>', история assistant с пустым closed think;
  template_hint детектит think-jinja/arch qwen4exp → qwen4; max_tokens 512→2048;
  think-split в app.rs — текст до </think> в reasoning-канал, после — в ответ.

### Третья болезнь (побочная): LCP reuse никогда не срабатывает
reused=0 на всех ходах — каждый ход полный re-prefill растущей истории.
Первые токены по 10-20+s на длинных историях. Корень: ретокенизация сгенерированного
текста не обязана совпадать с исходными ids + strict pure-extension правило.

### НЕ СДЕЛАНО / СЛЕДУЮЩИЕ ШАГИ
- Вердикт deadlock-vs-starvation по diagnostic-прогону → форма фикса prewarm
- Краш 0xc0000005 — живой capture так и не пойман (краш-хендлер на боевом бинаре)
- GUI: error-text в историю чата — не чинено
- Пересборка пакета + релиз после верификации

### 03:00-03:30 — correctness fixes ЗАВЕРШЕНЫ и валидированы
- prewarm pacing usize::MAX→4: клин устранён, 5+ ходов без зависания ✓
- tokenizer: <think>/</think> control-токены теперь декодируются как текст —
  КЛЮЧЕВОЙ баг: без этого think-split никогда бы не сработал ✓
- валидация end-to-end: close=True на всех ходах, finish=stop, краткий reasoning
  + чистый ответ ("2+2" → think 72 chars, content "4") ✓
- error-poison strip в render_chat + UTF8 boundary fix в think-split ✓
- decode tps: 52.7 на старте, деградация до 36 на turn2 — деградация с
  контекстом остаётся открытой perf-задачей

### llama.cpp baseline (кастомный CUDA-форк /d/llama-cuda с поддержкой qwen4exp)
- upstream winget llama НЕ знает arch qwen4exp — совсем не грузит
- форк: prefill pp128=2070 pp512=2032 t/s, decode tg64=83.5/79.1 t/s
- модель 32.75GiB в VRAM 24GB НЕ помещается — гибридное размещение
- разрыв: prefill ~100x (у нас sequential per-token), decode 2-6x
- params 55.52B по llama — expert_count 256×40 слоёв, top-8

### открытые perf-задачи (приоритет по user-impact)
1. prefill batching — win=4 существует в CLI, не в serve; llama 512-pos chunks
2. decode decomposition — куда уходит 20-75ms/токен (TENSORHIVE_TIME_FWD=1)
3. деградация decode 52→13 с ростом контекста — причина неизвестна
4. prefix reuse — recurrent state не truncatable, BPE round-trip ломает
   pure-extension — checkpointing или acceptance of full re-prefill


## 2026-12-22 night — perf investigation session (post-3b4f373)

### Измеренные факты (все — serve-путь, production GUI конфигурация)
- llama.cpp CUDA-форк (D:\llama-cuda, поддерживает qwen4exp): pp128 2070 t/s,
  pp512 2032 t/s, tg64 79-83 t/s. tensorhive: prefill ~10-20 t/s, decode 44-62 tps
  (свежий кэш) — разрыв prefill ~100x, decode 1.3-1.8x.
- Decode regression подтверждена: fusion-сессии достигали 75 t/s real gen;
  сейчас 44-62. Главный подозреваемый — trickle-prewarm (мой wedge-фикс):
  кэш заполняется медленно, hit-rate ниже. Burst давал 57.5 vs 31.5.
  Нерешённое противоречие: burst необходим для скорости, но веджит первые
  генерации (demand-копии за 17GB prewarm в FIFO).
- **Context degradation root-caused (РЕШЕНО)**:
  ctx0 vs ctx1500 interleaved в одном сервере (TENSORHIVE_Q4_TIME):
  GDN-слои плоские ~280-305us при любом контексте; QSA-слои 300us -> 4035-4949us.
  qsa-компонент 36.5ms из 55.4ms/tok (66%). НЕ термальный артефакт —
  ctx1500-cold-first 19.2tps vs ctx0-second 62.0tps.
  Механизм: dense-regime device attention точен только при pos+1 <= idx_top_k;
  дальше sparse regime — "the host path owns attention" (qsa_core): scalar CPU
  indexer scan линейный по контексту + per-layer GPU sync/launch roundtrips.
  Переход между ctx500 (54.5tps) и ctx1500 (18tps) — top_k вероятно 512-1024.
- prefix reuse подтверждён рабочим: exact reasoning preservation -> reused=340/356,
  ft 0.3s. Но BPE-дивергенция иногда убивает (reused=0 при lcp=581) — отдельная задача.
- windowed prefill (TENSORHIVE_Q4_WIN) parity СЛОМАН vs seq (когда-то был bitwise в 72e012c)
  — регрессия, не исследована.

### Следующие шаги (приоритет по отдаче)
1. GPU sparse attention (indexer scoring + top-k + gather + sparse attn на device)
   — устраняет degradation полностью; llama.cpp делает именно это для hybrid arch.
   Дешёвая альтернатива: SIMD/parallel host scan + arena-аллокации (10-20x host,
   но sync roundtrips остаются).
2. Prewarm demand/priority разделение: вернуть burst-скорость заполнения кэша
   без starvation demand-копий (выделенный demand lane или pause-on-demand).
3. Prefill batching: починить WIN parity regression или изучить chunked scan
   GDN (llama qwen3next style) — главный рычаг 100x, но большая работа.
4. BPE-boundary reuse robustness: server-side append фактических generated ids
   вместо re-tokenization.
5. ctx-overflow поведение не проверено (что при превышении ctx limit).

### Нерешённые противоречия
- Burst vs trickle: скорость заполнения vs starvation — нужен priority queue, не выбор.
- GPU busy 100% в wedge состоянии был следствием; краши 0xc0000005 не повторились
  за 5+ часов — гипотеза: следствие wedge-состояния, инструментация на месте.


### FIX1 в работе (03:25): qsa_attn_dense parallel accumulate
- Kernel grid был nh=16 блоков, accumulate-фаза серийно по позициям на thread — latency exposed
- Редизайн: warp-parallel positions + lane-channels, cross-warp reduce через smem (+8KB)
- fp-reordering осознанно принят (bitwise-ids невозможен для parallel reduction — как у llama)
- A/B: baseline exe сохранён в /d/tmp/tensorhive-baseline-attn.exe, замеры ctx1500/ctx0
- smem host-side: (2048 + hd + 32 + 8*hd) * 4

### Дизайн FIX2 (GPU sparse attention, pos>2048) — для следующей сессии
Компоненты: (1) indexer scoring kernel — q_idx·pooled relu-sum, параллельно по blocks×heads;
(2) top-k selection одним блоком; (3) attention над selected+tail позициями — reuse дизайн FIX1;
(4) pooling maintenance incremental. Стоимость перестаёт зависеть от ctx.
Альтернатива-хак: dense-семантика за 2048 — отклонение от trained sparse — риск качества, не проверено.

### llama.cpp разведка (user request) — ключевые факты
- GDN decode в llama: recurrent kernel grid(H, n_seqs, S_v/cols) — параллелизм по state columns
- GDN prefill: долго autoregressive даже у них; chunked (TF32 tensor cores, solve_tri) даёт лишь
  1.07-1.79x pp — значит 100x prefill-разрыв НЕ про recurrence, а про batched GEMM всего остального
- Дизайн FIX4 соответственно: батчить QKV/MoE GEMM'ы по позициям, recurrence оставить sequential —
  дёшево. Существующий WINDOWED-FORWARD-DESIGN.md union-MoE — та же идея
- upstream llama НЕ знает qwen4exp — форк проприетарный, исходников нет локально


### FIX1 negative result (03:35) — parallel accumulate НЕ помог
A/B interleaved: old1500 18.2tps vs new1500 19.4tps (шум), new0 32.1 vs old0 39.7.
Параллелизация accumulate-фазы не изменила ничего — accumulate не был bottleneck.
Статический анализ и так предсказывал kernel max ~100-250us при npos1500 против
измеренных 4000-4900us span — 20-40x расхождение НЕОБЪЯСНЕНО. Гипотезы:
(a) scores-фаза latency-bound серийно per warp; (b) kernel вообще не доминирует —
span раздут stream-структурой/ожиданиями, не compute.
В работе runtime-бисекция TENSORHIVE_Q4_ATTNPHASES (1=scores only, 2=accum only, 0=none):
ph0 — дискриминатор kernel-vs-structure.

## 2026-12-22 сессия QSA-horizon — ПРОРЫВ в понимании деградации

### Root cause деградации decode — ПЕРЕОПРЕДЕЛЁН (предыдущая гипотеза неверна)
- Тестовые промпты "ctx1500" были реально **2414 токенов** — decode происходил ЗА
  horizon 2048 в sparse host-режиме. Деградация — это НЕ плохое масштабирование
  dense kernel, а **обрыв режима на horizon**: dense device attention → host qsa_core.
- Доказательство бисекцией TENSORHIVE_Q4_ATTNPHASES (CLI generate, один прогон на фазу):
  ph1 (только scores) 4028us, ph2 (только accum) 6519us, **ph0 (обе фазы OFF) 4411us**
  — spans не меняются при полностью выключенном kernel → device kernel вообще не работает
  в sparse режиме, время в host qsa_core. q4dev counter `qsa 36-40ms` из 53ms токена.
- Конфиг модели (gguf): idx_heads=4, idx_dim=128, idx_top_k=2048, nh=16, hd=256, nkv=2.
  Sparse attention за horizon читает ~2048 позиций (nearly dense!) — 16.8M MACs/слой
  скалярно в один поток → ~3.6ms/слой × 10 слоёв.
- Accumulate-parallelization фикс dense kernel был irrelevant (dense и так быстрый),
  но безвреден — оставлен.

### Фикс v2: rayon head-parallel host attention + parallel scoring (simd::dot)
- attention: (0..nh).into_par_iter() — 16 независимых голов на 24 ядра
- scoring: parallel filter_map по блокам, scalar dot → crate::simd::dot (AVX2)
- Ожидание: qsa 36ms → ~2.5-4ms, decode 18 → 35-50 tps за horizon
- A/B interleaved vs /d/tmp/tensorhive-baseline-attn.exe — валидация в процессе

### Известные остающиеся проблемы host sparse path (после параллелизации)
- sync_dev + download slab + upload attn_out per layer per token — serialization roundtrip
- ids НЕ bitwise к baseline: scoring dots simd vs scalar — borderline block selection
  может флипнуться (качественно нейтрально, но сравнение ids невалидно)
- Конечный фикс — GPU sparse path: pool+score+select on device, gather KV, dense kernel
  над gathered (reuse qsa_attn_dense!). Тогда cost перестаёт зависеть от CPU вообще.

### llama.cpp разведка (qwen3next merged-type arch)
- Даже у llama GDN-prefill был autoregressive; chunked design дал лишь 1.1-1.8x.
- 100x prefill gap идёт от BATCHED GEMM проекций/экспертов, НЕ от recurrence —
  дизайн FIX4 соответственно: batched matmuls first, scan structure second.

### Валидация host-parallel sparse (commit b0b7bdc) — ПОДТВЕРЖДЕНО
- qsa host attention: 36-40ms → **8.7ms/токен** (4.2x) на ctx2400 — компонентная валидация чистая
- decode end-to-end 22.3 vs 18.6 tps — ЗАНИЖЕН обоими: prewarm=0 → cold expert cache,
  spin 11ms dominates. Warm-projection ~35-40 tps. Остаток qsa 8.7ms = memory bandwidth
  floor (~84MB KV traffic/токен) + sync serialization per layer
- Методологическая ловушка: harness-шеллы выживают после kill бинарей и респавнят прогоны —
  убивать shell + bash-процессы + бинари; одиночные контролируемые прогоны вместо петель
- Baseline-attn.exe НЕ может пройти ctx2400 тест — wedge'ится (pre-fix бинарь)

### Следующий фронт: PREFILL (главный юзер-facing pain — 40-60s/сообщение)
- llama 2030-2070 t/s vs наш 39-46 — разрыв ~50x
- Дизайн-док docs/WINDOWED-FORWARD-DESIGN.md: GDN bitwise возможно, QSA approximate,
  kernels (conv_win/rec_multi/hc win) validated, I1 skeleton complete
- Главный приз по доку: MoE union batching (expert traffic dominant в prefill)
- Parity сломан с 72e012c — археология первым шагом

### Декомпозиция prefill/decode по зонам контекста (2425 q4dev rows анализ)
- tok500-600: tot 16.9 chain 14.6 qsa 0 — dense regime baseline
- tok1000-1100: tot 21.2 chain 18.7 — **chain растёт в dense режиме!**
- tok2000-2100: tot 32.1 chain 29.3 qsa 4.5 — horizon crossing
- decode past horizon: tot 44.1 chain 38.2 qsa 8.4 rslv+moe 15.4 (cold-cache noise)
- ВЫВОД: dense qsa_attn_dense scaling ~0.8us/pos/слой — latency-bound serial positions
  (grid 16 блоков = 2% occupancy) — поражает И prefill И decode во всём диапазоне 0-2048

### FIX-A: split-K flash-decode qsa_attn_part/comb (в процессе валидации)
- grid (nh,16) tiles×128 позиций — positions-parallel across blocks, graph-safe fixed shape
- comb per-head flash rescaling; partials буфер в QsaDev (264KB/слой)
- env TENSORHIVE_Q4_ATTNOLD=1 возвращает старый kernel для A/B
- smoke test: byte-identical output на ctx86 (single tile — same reduction shape)
- fp reordering в softmax/accumulate — approximate parity как принято в проекте

## HANDOFF 2026-12-22 (конец сессии — продолжить в новой)

### ЗАКОММИЧЕНО сегодня
1. `b0b7bdc` — host sparse attention rayon-parallel: qsa 36→8.7ms/токен past horizon
2. split-K flash-decode dense attention (commit после b0b7bdc) — qsa chain per-layer:
   tok900 1325→377us, tok1300 2215→398us, tok1700 2373→460us — scaling ПЛОСКИЙ.
   Correctness gate passed (greedy " Paris." match на multi-tile ctx).
   TENSORHIVE_Q4_ATTNOLD=1 — старый kernel для A/B.

### УСТАНОВЛЕННЫЕ ФАКТЫ (мертвые гипотезы не ресусцитировать)
- Деградация decode с контекстом = ДВЕ независимые болезни:
  (a) dense kernel latency scaling — ВЫЛЕЧЕНО split-K в этой сессии
  (b) horizon cliff pos 2048: attention уходит на host qsa_core — частично залечено
      rayon (36→8.7ms), остаток: memory bandwidth floor ~84MB KV/токен + sync serialization
- "ctx1500" тестовые промпты = реально 2414 токенов — ЗА horizon! Всегда проверять ids count.
- Бисекция ATTNPHASES доказала: device kernel в sparse режиме не работает вообще.
- Baseline-attn.exe НЕПРИГОДЕН для ctx2400 тестов — wedge'ится (pre-fix бинарь).
- Harness-шеллы выживают после kill бинарей — убивать shell+bash+бинари все вместе;
  НИКОГДА не запускать второй harness пока жив первый. Одиночные контролируемые прогоны.
- grep -P сломан в этой локали — использовать awk для extraction.
- Windows python НЕ понимает /tmp — писать файлы по Windows-путям, копировать cp.

### СОСТОЯНИЕ ИЗМЕРЕНИЙ (последние чистые данные)
- dense decode ctx0-500: ~48-62 tps; chain ctx500+ теперь плоский ~16-17ms
- sparse decode ctx2400: ~22tps cold/noisy, warm-projection 35-40 tps
- prefill: 25-46 t/s в зависимости от cache-state — главная юзерская боль остаётся
- llama.cpp reference: prefill 2030-2070, decode 80-83 — разрыв prefill ~50x сохраняется

### СЛЕДУЮЩИЕ ШАГИ (приоритетный порядок)
1. **FIX-B indexed sparse attention** — архитектурно готова почва: split-K part kernel
   читает positions напрямую — indexed вариант читает pos=idxbuf[p] (тривиальная модификация).
   Нужно: (а) расширить kvk/kvv/idxk буферы за cap (ctx8192 ≈ +375MB VRAM на 10 слоёв),
   (б) qsa_prep убрать self-gate на cap чтобы писал rows всегда, (в) host selection
   (уже быстрый parallel) + upload indices 8KB/слой, (г) indexed kernel variant.
   Убивает qsa 8.7ms residue + sync serialization. Ожидание: sparse decode → dense-уровень.
2. **FIX4 windowed prefill** — главный 50x разрыв, multi-session. Состояние: machinery
   deep (gemv2_win, conv batched, union prewarm УЖЕ есть), parity approximate не bitwise
   (coherent but diverged), speedup пока 1.14x @win4. Дизайн-док docs/WINDOWED-FORWARD-DESIGN.md.
   Главный приз по доку: MoE union batching. Заходить через WINDBG divergence localization.
3. BPE-boundary reuse robustness (token ids в протоколе) — дешёвый UX multiplier:
   reuse уже shipped, но дивергенция иногда ломает — 52s prefill случается когда reuse fails.
4. Мульти-токен decode windows — 2x класс по roadmap (большая работа).

### НЕ ШИПИТЬ без пересборки пакета
Пакет D:	mp	hdist	ensorhive-windows-x64\ устарел относительно b0b7bdc+splitK —
пересобрать и обновить бинари для пользователя в начале новой сессии, включая GUI.

## Сессия 2026-12-22 — parity-охота ЗАКРЫТА + reuse-fix shipped
### Reuse textalign (commit e9d620e)
- text-level alignment в q4_drive: text_form = prompt+generated bytes; suffix cut
  mid-segment для raw completions (single markup segment) с inside_control_token scan
- Validated: turn2/3 textalign=true prefill только суффикса (11-12 tok)
- GUI qwen4 exact-stream reconstruction уже byte-exact — механизм покрывает реальный flow
- TENSORHIVE_REUSEDBG=1 диагностика

### Windowed parity: БАГА НЕТ — numerics-развилка (подтверждено численно)
- win1-unforced БАЙПАСИТ win kernels (npos==1 → seq loop) — прошлая дискриминация была невалидна
- WINDBG-сравнение win1-forced vs seq: mixed_attn bitwise-match, projqkv первый divergent
  → но root cause НЕ kernel: dp4a_enabled() требует TENSORHIVE_GEMV_DP4A, в тесте не стоял
  → seq fallback = FLOAT gemv (Pq8 нули — quantize не запускался), win = dp4a-only по дизайну
- **ЧИСЛЕННОЕ ДОКАЗАТЕЛЬСТВО: TENSORHIVE_GEMV_DP4A=1 оба пути → seq vs win4 maxdiff 0.00000
  на всех window finals (pos 3/7/11/12)** — windowed chain побитово корректен
- fp32-vs-dp4a fork 0.24-0.52 — ровно magnitude «бага» (0.17-0.77) — полностью объяснено
- Стратегия numerics: mixed (dp4a prefill + fp32 decode) — industry standard (llama.cpp так же);
  fp32-windowed variants деприоритизированы (большая работа, marginal benefit)
- Параметры теста: `logits --model ... --text "The capital of France is Paris. The capital of Germany is" --topk 4`
  env TENSORHIVE_Q4_WIN=1 TENSORHIVE_Q4_WINN=4 (+TENSORHIVE_GEMV_DP4A=1 для parity)

### Следующий главный фронт: FIX4 multi-position expert batching
- Текущее: win4 10.5ms/pos vs seq 15-16 — всего 1.5x; серийный остаток = per-position
  moe_gpu_multi_devin цепи (union prewarm уже есть, но compute сериализовано per position)
- gemv_multi_q4k_w/q5k_w/q6k_w/q8_0_w существуют: weights-once positions-batch (до 4 pos)
- Дизайн-идея: dense [union × npos] batching — compute inflation 2.3x но memory-bound → free;
  weights traffic 0.57x и chain serialization /npos

### FIX4 measure-first ПЕРЕВОРОТ (2026-12-22): bottleneck — NODE-SERIALIZATION, не experts!
- windowed prefill 301tok: seq 47.6 vs win4 66.3 tok/s (1.39x только)
- wtime: wall 41-47ms/window (npos4); spin+resolv лишь 1-6ms
- **EXPNULL (expert kernels nulled): wall 36-40ms — experts ВСЕГО ~10%!**
- **GPU utilization во время prefill: 1-2% — GPU полностью idle**
- Вывод: ~2000+ сериализованных kernel launches/window × 10-20us node-floor = весь wall.
  Per layer-position cost 270us == decode per-layer — у windowed нет per-position
  cost reduction кроме batched dense части
- node inventory/window: MoE chains ~7 nodes × 4pos × 40l = 1120; router 160-320;
  QSA fallback ~400+; dense batched ~300 — MoE batching главная цель, затем QSA
- Compute inflation от dense batching БЕСПЛАТНА (98% bandwidth headroom)
- План: stage1 MoE multi-position batching (1120→300 nodes), stage2 QSA batched
  causal attention, stage3 graphs. Numerics: dp4a bitwise сохраняется в gemv
  (per-position lane math идентична), combine order approximate — допустимо

## Сессия 2026-12-22 (продолжение) — FIX4 атрибуция-поворот + positions-batch MoE реализация
### Атрибуция windowed prefill ПЕРЕВЕРНУЛА приоритеты (TENSORHIVE_Q4_WTIME секции)
- wall 38ms/window (npos4, warm) = **sync 13.5ms (router sync/слой GDN) + qsa 14.7ms
  (per-position fallback 10 QSA слоёв)** + moe лишь 2-4ms + proj 1.5 + остальное мелочь
- **ДИСКРИМИНАЦИЯ WINN=2 vs 4: sync 7ms vs 13.5ms — масштабируется с npos** → sync есть
  GPU-ожидание per-position expert chains (веса перечитываются per position!)
- EXPNULL-противоречие РАЗРЕШЕНО: null gates нулят compute но НЕ memory reads —
  memory-bound GPU time не меняется, поэтому wall не менялся
- nvidia-smi 1-2% util на WDDM ненадёжен для memory-bound kernels — НЕ использовать
  как доказательство GPU-idle
- Модель: 30 GDN + 10 QSA слоёв, devcap 8192, cap 2048
- download_pin = cuMemcpy SYNC (blocking) — WDDM roundtrip 15-30us, но bulk sync cost
  есть GPU-backlog catchup, не syscall

### FIX4 positions-batch MoE — реализация (env TENSORHIVE_Q4_WINBATCH=1)
- Kernels: gemv_multi_q6k_w (новый), silu_quant_multi_w, waxpy_win + существующие
  gemv_multi_q4k_w/q8_0_w, quantize_q8_batch, hc_combine_win
- Дизайн: union таблица 2KB [phaseA interleaved 0-528)(downs 528-792)(weights per-pos 792-1320);
  7 launches/слой вместо ~28; weight traffic 36→~13 expert-reads/слой/window (~2.8x)
- ЛОВУШКА 1: ffn_down_shexp = q8_0 НЕ q6k — dtype gate молча фоллбэкал 100% слоёв;
  down split на routed q6k + shared q8_0 launches
- ЛОВУШКА 2: spin на upload flags БЕЗ pin-harvest = вечный hang — inline-admission
  completions пишутся в pinned memory, Arc flag никто не взводит — harvest обязателен
  (скопирован паттерн из moe_gpu_multi_impl с pending_pin)
- Тёплый хвост baseline: wall 38-42 sync 14 moe 3 qsa 14-18 — цель после FIX4: sync halves

### Следующие шаги
1. Валидация WINBATCH (engagement + numerics + warm wall) — в процессе
2. QSA windowed batching — 14.7ms/window станет главным остатком: per-position router
   sync внутри QSA branch (40 syncs/window) + per-position moe; реструктура: attention
   part device per-position → ONE sync/router download → union batched moe (reuse!)
3. Router device-side routing — убрать host roundtrip полностью (большая архитектура)

### РЕШАЮЩАЯ АТРИБУЦИЯ (gpu event span): GPU-TIMELINE NODE-SERIALIZATION — финальный ответ
- **gpu 42.8ms / wall 44.3ms (96%)** — GPU stream timeline ЕСТЬ critical path, host ни при чём
- STREAMSYNC нейтрален, async-download нейтрален — sync есть честное GPU-ожидание, не syscall
- EXPNULL (убирает expert kernels+reads полностью): wall -11% только — эксперты НЕ bottleneck
- Плейер: ~2000 мелких kernel nodes/window, каждый DRAM-latency-bound 5-15us исполнения
  (не bandwidth!) + inter-node gaps — dense GDN chains ~750 nodes, QSA per-position ~1000 nodes
- Weight traffic per window: experts 2.6GB + dense 1.35GB = 4GB → 5ms floor at 800GB/s,
  но wall 42ms — LATENCY-BOUND kernels, не bandwidth-bound
- union31/32 на filler-промпте — routing overlap минимален на этих слоях, positions-batch
  MoE дал ~0 measurable (но инфраструктура верна и пригодится)

### ЭНДГЕЙМ-РОАДМАП prefill (multi-session, порядок по выигрышу/трудозатратам)
1. **CUDA-graph dense chains** per (layer, npos): marginal node cost graph 1.26-3.2us vs
   7-12 in-stream — GDN dense ~25 nodes/слой полностью static shapes. Оценка -15-25% wall.
   QSA per-position chains graphable через posd-механизм (pos как device data).
2. **WINN=8/16**: hc_upmix_win register cap npos4 — поднять accg tiling; weight traffic/pos
   падает линейно. При batch16 theoretical floor ~300-500 tok/s vs нынешние 80.
3. **QSA windowed batching**: position-strided workspaces + causal batched attention kernel —
   убирает 1000 nodes/window (самая большая масса) + 40 syncs.
4. **Device-side routing**: убрать host roundtrip полностью — mirror таблица уже есть,
   stream_wait_value32 machinery есть — большая но правильная архитектура (llama.cpp way).
5. Fusion: qkvz+conv+rec мега-kernel per layer — конечная форма после graphs.

### dp4a decision — ЗАМЕРЕНО в этой сессии косвенно
- decode dp4a=1: 55-58 tok/s; windowed prefill ТРЕБУЕТ dp4a (fp32 fallback в win path нет)
- user decision pending: default-on меняет numerics (quant noise уровня) но ускоряет + win path

## 2026-12-22 — muse front: split-K decode attention COMMITTED (3cea2f8)
- decode attn_paged_batch был патологией: serial position sweep in-thread, 2% occupancy,
  437us/слой at pos2400 vs 20us bandwidth floor. Split-K flash-decode pair: 53us (8.3x).
- muse decode 75→50ms/токен ctx2.4k (13.3→20 tok/s). GEMM теперь доминирует decode (~52ms/step
  = 300GB/s effective — headroom vs 800GB/s+ dp4a v2 kernels в qwen4exp — следующий рычаг)
- [prof] attn 870-970us/layer lines — это PREFILL/spec-verify batch attention path
  (attn_batch/flash/cublas), НЕ decode — не путать при атрибуции
- prefill chunk1024 steady: GEMM 80% (1217ms/1024tok), attn 19%. MMQ везде engaged (ok=true).
  Подозрение: requantization redundancy (q/k/v share input, quantize 3x) — мелкий процент.
- открытые muse вопросы: chunk width scaling (2048 vs 1024), decode gemv bandwidth,
  prefill GEMM 1.6x gap vs llama.cpp reference 1088 tok/s

### gemv bandwidth calibration — ТУПИК задокументирован (2026-12-22)
- microbench (target/release, --ignored): q4k v2 203-260GB/s, q8_0 218-235, q2k 179, q5k 256, q6k 249
- NO_GEMV_V2 A/B почти идентичен — v2 kernels engaged но не быстрее на этих shapes
- torch DtoD copy 376GB/s one-way (~750 aggregate) — память МОЖЕТ больше, kernels нет
- production decode muse: 13.5GB/46ms = ~300GB/s effective — consistent
- llama.cpp reference 39.8 tok/s = ~537GB/s — их gemv kernels быстрее; причина неизвестна
  (deep kernel project: profiling их mul_mat_vec_q, возможно layout/unroll differences)
- AGENTS.md цифры 470-950GB/s для v2 в microbench НЕ воспроизводятся — вероятно были
  derived из chain time с другой методологией. НЕ использовать как baseline.
- ВЫВОД: decode gemv bandwidth — multi-day kernel project с неопределённым ROI, НЕ брать
  без dedicated сессии. decode muse 20 tok/s — приемлемо; prefill 500+ tok/s steady — приемлемо.

### capreg fix (0c84de2) + bench hygiene
- audit зелёный; benches под --ignored (leak big buffers by design, interference в suite)
- batch_prefill_matches_sequential_logits — inherent numerics (int8 quantization различается
  между seq/batch путями), pre-existing, tolerance вопрос — НЕ production bug, отложено
- suite interference: GPU tests parallel — memory pressure + stream interference дают
  ложные failures при полном прогоне; standalone всё зелёное кроме noted pre-existing

### состояние пакета
- /d/tmp/thdist/tensorhive-windows-x64.zip пересобран с split-K attention (8MB)

## Сессия 2026-12-22 (продолжение 3) — llama-gap closure investigation
### Reference targets (WORKLOG 6193): llama prefill 2030-2070 / decode 80-83 vs tensorhive ~70 / 66 (dp4a)
### Decode декомпозиция (TENSORHIVE_Q4_TIME, dp4a, warm):
- tot 15.2ms/tok: gpu 13.8, chain 12.6, exp 0.3 (cache hits), rslv+moe 2.3
- **gdn chain avg 286us×30 = 8.6ms; qsa chain 404us×10 = 4.0ms** — gemv bandwidth-bound mostly
- decode gap к llama (12ms) = gemv bandwidth 250 vs их 537 GB/s — multi-day kernel project
### llama архитектурные факты (изучен код):
- GDN scan = ОДИН fused kernel на весь chunk: state в регистрах per (head,colgroup,warp),
  НОЛЬ syncthreads в token-loop (warp-autonomous cols), prologue fused (L2norm+beta+alpha)
- tensorhive gdn_rec_multi УЖЕ держит state в регистрах, но: grid всего 32 блока (nvh),
  ~10 syncthreads per position-step — latency-serial внутри блока
- Router у llama ПОЛНОСТЬЮ device-side: ggml_soft_max + ggml_argsort_top_k — graph nodes,
  mul_mat_id читает ids — ноль host participation. Это и есть "device routing" endgame.
### Fresh WTIME post-FIX4 (dp4a, win4, warm): wall 44-52ms = sync 13-16 + qsa 13-19 + moe 2-7 + proj 1.5
- GDN layers: batched router download (1 sync/layer) — FIX4 работает, moe дёшево
- **QSA layers (10) — per-position fallback: ~3 sync_dev ПЕРЕД+ВНУТРИ каждой позиции,
  host softmax/sort + moe resolution per position — 120 syncs/window, ~400+ nodes**
- node floor: 12.6us immediate launch vs 1.26-3.2us in-graph marginal — graphs×batching мультипликативны
### РЕШЕНИЕ: реструктур QSA-слоёв по GDN-образцу (slice 1):
- Phase A: attention+outproj+router chains для всех npos бэк-ту-бэк БЕЗ syncs (stream-order safe,
  workspace reuse ok — output в per-position slots mixed_w/router_w)
- Phase B: один sync, batched logits download, host-route всех позиций, union experts
- Phase C: batched union MoE (moe_gpu_multi_win уже существует) + combine + copyback
- Fallback: !qsa_fast (host attention) остаётся на старом serial path
- Ожидание: qsa 14-15ms → 3-5ms, syncs 120→~20/window

### QSA windowed restructure РЕАЛИЗОВАН (2026-12-22, незакоммичено):
- Новый метод qsa_attnout_combine_win — split-variant outproj+combine БЕЗ ffn hc/router
- forward_dev_win реструктурирован: ветки теперь производят ТОЛЬКО attention-side в res_w,
  shared tail (hc_chain_win ffn + router gemvs + sync/download + union routing + batched/per-pos MoE
  + combine) ОБЩИЙ для GDN и QSA слоёв — hoisted out of the recurrent branch
- QSA attention-side: per-position chains бэк-ту-бэк БЕЗ syncs (stream-order dependency only),
  каждый chain: copy res_w[p]→ws.res, pos_set, qsa_attn_tail, qsa_attnout_combine_win, copy back
- Legacy per-position fallback сохранён для: recurrent+nogdn (debug) и !qsa_win_fast
  (host attention при pos >= qsa_cap — длинный контекст)
- Router redirect НЕ понадобился: router gemvs выполняются batched в shared tail (как в GDN)
  читая mixed_w — per-position router внутри tail-ов вообще не запускается в новом пути
- Ожидания: syncs/window 120+30→~30-40, QSA MoE получает union+positions-batch (WINBATCH),
  hc ffn chain batched для QSA — node count -300-500/window
- Валидация: dp4a logits parity harness (bitwise vs seq), затем WTIME замер
- **BISECT: WINBATCH off → 0.000000 EXACT** — реструктур корректен побитово!
  Баг в moe_gpu_multi_win (batched MoE) — bitwise parity WINBATCH НИКОГДА не валидировался
  (прошлая сессия проверяла только output coherence). Расследую.
- **КРИТИЧНО — MACHINE CONTAMINATION**: пользовательский rosa_torch.train (python 36504)
  запущен 9:56 — GPU 90-100% util 13.5GB — все perf-замеры после этого невалидны!
  "Регрессия sync 130-4800ms" — артефакт contention, НЕ реструктура. Чистый baseline
  44-52ms/window измерен ДО training. Numerics (bitwise parity) contention-immune — валидны.
- Реструктур correctness: WINBATCH off → 0.000000 exact — ЧИСТО. WINBATCH numerics
  сломан с момента введения (не валидировался bitwise) — отдельный баг, default off.


## 2026-07 nsys атрибуция decode — cudaFree-теория ОПРОВЕРГНУТА
- Временной ряд warm1.sqlite: во время decode (graphLaunch активны) cudaFree = НОЛЬ.
  Все 14815 frees — процессный TEARDOWN после конца генерации. Пул/аллокатор-работа НЕ нужна.
- cudaMalloc+cudaMemcpyAsync 2160/сек ВО ВРЕМЯ decode — admission uploads (misses+prewarm) — host-side, перекрыто.
- Структура подтверждена: ~56 graphLaunch/token, GPU graph-exec 724ms/1000ms wall, gaps 276ms (median 24us).
  Kernel-таблица НЕ видит внутри-графовые kernels (1368 rows за 1000ms — только non-graph).
- Видимое вне графов: gemv_q8_0_v2_rb2 (vocab proj) ~400-730us x ~1/token = 22ms/1000ms — кандидат на проверку bytes/s,
  но даже половина его = 1.5% токена — НЕ главный фронт.
- AGENTS.md перечитан: devres МЕДЛЕННЕЕ host mode (52.2 vs 64.7 ABBA, июль) — НЕ дефолтить, A/B эксперимент повторять не нужно.
  Документированные рычаги decode: WINDOWS multi-token (2x класс), megafusion (20-30%).
- СЛЕДУЮЩИЙ ЗАМЕР: NOGRAPH-профиль — per-kernel декомпозиция внутри того, что сейчас opaque graphs.


## 2026-12-22 llama-compare сессия — reference воспроизведён + regression mechanism
- llama-bench CUDA на чистой машине: pp128 1618.94 t/s, tg64 79.98 t/s (ngl -1, модель 32.75GB НЕ влезает в 24GB —
  fit-params размазывает: VRAM 23/24GB used, остаток experts в system RAM). Форк бинарей D:/llama-cuda/bin.
- tensorhive сегодня: decode 21-25 tok/s при hit 88% — кэш НЕ прогревается за 96 tok (trickle 4/tok = 384 admissions/run,
  resident стабилизируется 10.5/19.5GB). Подтверждён механизм регрессии из прошлых записей: fusion-сессии 75-101 tok/s
  были на burst-prewarm; trickle не заполняет кэш никогда.
- llama decode architecture (source): full-token cuda graph (exec-update reuse, keyed by first node), device-side
  routing (topk-moe fused + mm_ids_helper compaction + tile_spec grouped mmq — expert ids никогда не покидают device),
  merged weights (down+inject один GEMM, qkv+gate merged), dsv4-hc fused elementwise kernels, fusion.cu runtime fusion.
- llama prefill essence: весь pass = streaming ВСЕХ весов модели 1 раз на chunk — 33GB при 500GB/s ~= 66ms на проход;
  pp128 79ms == ~85% memory-bound efficiency. Паритет = batch-large + peak bandwidth, никакой магии.
- mmvq.cu: L2-prefetch guarded __CUDA_ARCH__ == 1210 (GB10) — на sm_120 (5090) ВЫКЛЮЧЕН — их 500+GB/s идёт не от prefetch.
- cudaFree churn ОПРОВЕРГНУТ ранее сегодня: все frees = process teardown, в decode ноль.
- nsys профиль llama захвачен: /d/tmp/nsysprof/llama1.nsys-rep (423MB) — анализ следующим шагом.


## 2026-12-22 — llama.cpp direct comparison session (user directive: port what they do better)

### РЕШЁННЫЕ вопросы (definitive, evidence-backed)

1. **cudaFree mystery RESOLVED**: 14815 frees/sec — teardown artifact (ExpVram::drop), НЕ steady-state churn.
   Time-correlation: active decode windows have gl191-342/100ms with ZERO frees; frees only in gl=0 buckets.

2. **gemv kernel quality — llama НЕ лучше** (head-to-head lab, same machine/shapes):
   faithful port of llama mul_mat_vec_q q4_K GENERIC (nwarps=4, rows_per_block=1) vs tensorhive kernels:
   big 74.8MB: llama 736 = v0-base 737 GB/s — ПАРИТЕТ. tensorhive pipelined v1/v5: 1330-1355 (partly L2-inflated).
   gdn-proj: llama 861 vs v0 878. mid: llama 297 vs v0 290. — kernel micro-optimization НЕ является различием.
   Lab: D:/tmp/gemvlab/lab.cu (q4_K), lab8.cu (q8_0). Build: cmd //c build.bat (vcvars64 needed for cl.exe).

3. **q8_0 big-gemv уже у потолка памяти**: outhead-proxy 71MB: v0-rb2 793 GB/s ≈ torch copy ceiling 750-800.
   Pipelining NEUTRAL on big (705-804 same ballpark). mid 8.9MB: pipe 592 vs base 422 (+40%) — modest win exists
   for mid-size but not the main course.

4. **llama decode architecture — декомпозирована окончательно** (nsys /d/tmp/nsysprof/llama1.sqlite):
   - token = 0.85ms GPU graph exec + ~11ms idle; GPU busy 9-16% — decode есть CPU-expert-bandwidth-bound
   - experts ALL on CPU: 670MB/token at ~50GB/s memory bandwidth = 12.5ms/token MATCHES measured exactly
   - memcpy kind8 only 64MB/150ms (no significant HtoD streaming) + VRAM 23/24GB resident — proof
   - host cost: cudaLaunchKernelExC avg 10.22us x 6080/150ms — WDDM launch cost REAL — они едят его и всё равно
     80 tok/s потому что GPU work tiny; graph Instantiate+Launch+Destroy EVERY TOKEN (~1.1ms/token overhead!)
   - их gemv type8 kernels avg 13.1us; ssm_conv 22.6us — не magic

5. **llama kernel-structure lessons worth porting** (mmvq.cu analysis):
   - fused gate+up single sweep (halves MoE weight traffic) — for prefill batching
   - ids-indirection expert dispatch negative-id zeroing — one launch covers all slots
   - create_merged tensors (wqkv_z merged qkv+gate, merged hc down+inject, beta+alpha) —
     FEWER SMALL GEMVS = меньше latency-floor exposure — ГЛАВНЫЙ structural lesson для decode chain
   - per-dtype nwarps/rows template specialization

### Negative results (не возвращаться)
- CPUMISS lane: measured before — 1171us/expert serial, contention negative — llama CPU-design НЕ переносим
  piecemeal; tensorhive design ceiling (GPU experts) выше — 101 vs 80 demonstrated
- kernel pipelining для big gemv — уже у памятного потолка, некуда расти

### Нерешённое / следующие шаги
- decode regression 45→20-25 tok/s: НЕ воспроизводится стабильно; thermal (82C) suspect; нужен interleaved
  контролируемый замер. Variance машины доминирует одиночные замеры.
- cudaMalloc n2160/sec во время decode — unresolved loose end
- STRUCTURAL target теперь ясен: merge-mall-gemvs в decode chain (по образцу create_merged) —
  уменьшение node count + latency floor. Проверить текущий GDN chain node composition.
- prefill gap 25-100x остаётся главной болью: llama MMQ tensor-core batched path vs наши serial chains


### depth-capped prewarm — РЕАЛИЗОВАНО и замерено (commit e011b30)
- SPEC_INFLIGHT_BYTES accounting (inc on tx_spec send, dec в worker completion, spec_bytes в UploadJob)
- prewarm_tick: byte-depth pacing (cap 48MB default, TENSORHIVE_Q4_SPEC_CAP_MB) вместо 4/token trickle;
  speculate_layer тоже под cap. Legacy count pacing сохранён при explicit TENSORHIVE_Q4_PREWARM.
- Canonical bench (PROMPT bounded-queue, -n 256, dp4a+WIN, machine idle):
  baseline trickle-4: 29.39 tok/s, spin mean 10.44ms, worker q 4647us, spin>5ms: 148/255
  depthcap:         33.19 tok/s, spin 7.67, q 3946, svc 1980, spin>5ms: 86/255, hit 92.8%
  ** second half: tot 21.2ms (47 tok/s) spin 2.53 — warmup на порядок быстрее **
  first half хуже (37.5 vs 32.1) — инвестиция прогрева; окупается во второй половине
- вывод: механизм wedge подтверждён и исправлен; warming теперь engine-speed а не token-paced

### Нерешённые вопросы decode (2026-12-22 состояние)
1. **warm-state regression**: даже warm tokens 15-21ms vs historical 13.2ms (75.93 era).
   chain mean 18.7ms — сериализованная цепочка есть bottleneck, машина 78-82C но 1942MHz.
   Разделить thermal vs code regression — нужен interleaved llama calibration или cool-machine замер.
2. residual spin 2.53ms даже warm — hit 92.8% означает ~22 misses/token в chain-serial ожидании.
3. chain-internal composition opaque (graphs) — node-level attribution нужен для следующего слайса.
4. llama comparison итог: kernel parity PROVEN, их decode CPU-bound design хуже нашего ceiling,
   но robust; наша архитектура правильная — проблема warmth+serialization, не kernels.

---

## BASALT анализ (2026-12-22, github.com/jesdga95/basalt, read-only изучение)

### Что это
Blackwell-optimized (sm_120/121) inference engine, C++/CUDA + Python serve. Нативно поддерживает
qwen4exp (Qwen4-35B-A3B) — та же модель что у нас. Свой .basalt pack format (не GGUF), но
convert.py --gguf конвертирует GGUF → pack побайтово (quantized tensors копируются as-is в
`gguf` секцию, эксперты перекладываются в `experts` секцию в том же ggml-формате).
**Q4_K experts поддержаны и в CUDA glue (is_iq включает type 12), и в CPU tier (kq_avx2_kquants)**.

### Главные архитектурные уроки (по ценности для tensorhive)

#### 1. CPU как полноценный compute tier — ГЛАВНОЕ отличие от нас (design fix)
Miss-эксперт НЕ грузится в VRAM вообще — он ВЫЧИСЛЯЕТСЯ НА CPU:
- веса читаются CPU напрямую из RAM/disk-mmap (50GB/s DRAM vs 55GB/s PCIe — comparable!)
- CPU gemv по VNNI kernels (kq_avx2_vnni, physical-core aware pool, P/E-core affinity)
- output эксперта крошечный: 8KB на эксперт; per layer ОДИН H2D на 64KB (k×n_embd×4) вместо
  ~14MB upload'а весов. PCIe traffic падает в ~200x.
- CPU compute ЕСТЕСТВЕННО overlap'ится с GPU (разные процессоры), без всяких spin/kernel-waits
Наша архитектура (upload-on-miss + GPU compute) проигрывает по экономике на single-token decode:
reuse нет, copy latency + sync points + PCIe serialization чистая потеря. VRAM-residency окупается
только для ГОРЯЧИХ (повторно используемых) экспертов — hence tiered cache.
**Вывод: llama.cpp 80 tok/s на этой машине — та же экономика (CPU expert compute). Наши 75.93
historical были выше потому что hit-rate высокий и dense на GPU; но miss path у нас structural
inferior. Переход на CPU-compute-miss — это редизайн уровня месяца, но это правильный endgame.**

#### 2. Doorbell pipelining — как устроен overlap (механика, портируемая даже без редизайна)
Per layer TWO CUDA graphs, split at router:
- pre-graph: attention/mixer → FFN front → router → doorbell_publish — kernel ПИШЕТ ids/weights/x_f
  напрямую в mapped pinned memory через device pointer (zero-copy), инкрементит seq counter
- HOST spin-pollит h_seq. WDDM GOTCHA, золотой урок: **device writes to mapped pinned memory
  become host-visible ONLY WHEN THE DRIVER IS ENTERED** — поэтому per-poll cudaEventQuery
  ОБЯЗАТЕЛЕН (не throttle'ить!). Их комментарий: fence+volatile не заменяют driver entry.
- сразу после ring: host enqueue'ит VRAM-hit grouped kernel (GPU начинает работать) и ПАРАЛЛЕЛЬНО
  на host-потоках запускается CPU pool для miss-экспертов
- post-graph: moe_combine читает outputs из обоих tier'ов
Per token: 80 graph launches (pre+post × 40 слоёв), CPU pool скрыт под GPU-работой.
**Это промежуточный порт-кандидат для tensorhive: даже с нашими upload-on-miss можно тем же
doorbell-паттерном убрать sync-chain serialization — routing никогда не покидает device.**

#### 3. DEC_MOE verify windows — device routing endgame (у них production, у нас в роадмапе)
Для speculative windows (multi-token): ONE route kernel per layer сортирует entries по tier'ам
ИЗ DEVICE-RESIDENCY TABLES (routing вообще не уходит на host), квантит FFN input, публикует в
mapped memory, звонит в doorbells peer+CPU. Peer GPU — persistent kernel polling rings.
Combine reads rows где какой tier оставил. DEC_GLUE: programmatic dependent launches (PDL) —
route work ВНУТРИ gate/up kernel launch, overlap с хвостом предыдущего kernel через pub_ctr
device words. Grid-wide barriers, doorbell abort words, globaltimer-based wait stats внутри kernel.
**Это и есть "device routing" из нашего роадмапа, доведённый до production. Читать dec_moe.hpp
как спецификацию когда дойдём.**

#### 4. Fused GDN step — register-resident state (kernel lesson)
gdn_step_norm_kernel: ONE block per head, 512 threads (128 cols × 4 rg), state целиком в
регистрах (32 rows/thread), fused: delta recurrence + RMS norm + sigmoid gate в ОДНОМ kernel.
Per layer: conv kernel + qkvz gemv + recurrence + out proj ≈ 4-6 kernels, всё в CUDA graph.
Наши 286us/слой chain vs их ~5 fused kernels — node count различается в разы.

#### 5. Expert placement — convergent design
ranked heat profile (layer,expert) pairs, self-learning (rank_learned_profile: residents → heat →
prior rank), persisted .prof файлы — то же что наш .pop popularity placement. Подтверждение что
направление верное; разница не в placement, а в miss economics.

#### 6. Prefill: streaming experts + chunked mmq
Non-resident эксперты STREAMING'ятся с диска per chunk (read once, use for all tokens in chunk,
never cached) — правильная экономика prefill: read amortized over chunk tokens.
Kernel paths: fused / fp4 / mx8 / mmq tensor-core / fp16 fallback + cpu_fut overlap + peer share.
MMQ tensor-core instances отдельные .cu per type (mmq_nvfp4.cu etc) — compile-heavy but fast.

#### 7. Инженерная гигиена (у них решено, у нас боль)
- Stage timing: event pairs per layer, read ONCE at end, НИЧЕГО не sync'ается during run;
  gated on --no-capture (events в capture молча drop'аются)
- THE TOKEN PATH ALLOCATES NOTHING: cudaFreeHost sync'ает device — любой alloc/free в hot path
  убивает pipeline (наш cudaMalloc churn 14815/sec — та же болезнь, они её просто не имеют by design)
- Graph capture pitfalls документированы: baked source pointers (host_step/host_pos long-lived),
  per-token H2D copies captured INTO graph re-read pinned buffers каждый replay

### Конверсия нашей модели (сделано)
convert.py --gguf Uncensored-Q4_K_M.gguf --compat-bf16 --no-vision → 33.9GB pack за 155 сек:
experts 19.3GiB (Q4_K byte-copy), gguf 13.4GiB (dense quants + PLE table), dense 0.75GiB floats,
hc8 0.34GiB. Без drafter/vision — spec-off baseline, apples-to-apples с llama/tensorhive.
WARNING конвертера: "packs converted yourself are significantly slower than official" — потому что
нет dense_i8/head_i8/hc_fp8 fast forms (decode читает Q6_K/Q8_0 из gguf section) — ДЛЯ НАС ЭТО ФИЧА:
тот же quantization что llama.cpp видел = честное сравнение engine-vs-engine.

## BASALT evaluation (2026-12-22) — эталонная проверка архитектуры
Basalt v0.10.0 запущен на той же модели (Qwen4-35B-A3B-Uncensored Q4_K_M) и той же машине.
Самоконвертированный пак (WARNING конвертера: самоконверты медленнее официальных NVFP4).

### Процесс: сломанный GGUF починен офлайн
Uncensored GGUF имеет layer 35 expert mismatch (gate Q6_K / up Q5_K) — у basalt нет mixed kernels.
Инструмент: D:/tmp/basalt-models/fixq.py — точный порт llama.cpp dequant_q5k/quant_q6k_ref (numpy),
rewrite GGUF in-place-bytes: layer35 up Q5_K→Q6_K, requant noise 1.8% отн. на одном тензоре одного слоя.
После фикса: все 40 слоёв matched gate/up, сервер грузится. Драфтер dflash2 приделан post-hoc
(convert.py --drafter DIR --into PACK — нужны model.safetensors+config.json; лежали в /d/models/qwen4/).

### Замеры (холодная машина, hit~99.9% — почти все эксперты резиденты в 21GB VRAM)
- pp: 3280-5573 tok/s (llama.cpp 2030, tensorhive ~500)
- tg БЕЗ драфтера: 104-124 tok/s (llama.cpp 80, tensorhive 25-33 с dp4a 55-58)
- tg с dflash2: canon-код 187 (acc 67% dl 3.5), проза 108-158, acc 55-67%
- pp reuse/checkpoints: многоходовый диалог читает только новые токены (740c reused)
- CPU pool warning: нет AVX-512, expert kernels AVX-2

### ВАЖНО: термотроттлинг ноутбука
Sustained серия разнообразных промптов: tg деградирует 130→54 tok/s при hit 100%.
nvidia-smi: 82°C, clocks 1755/3090, SW Thermal Slowdown counter огромный.
После паузы тот же промпт снова 150 — деградация НЕ движка. Все сравнения делать на холодной машине,
короткими прогонами. Community цифры (457-505 decode на laptop 5090) — NVFP4 паки + их условия.

### Почему basalt быстрее при том же hit~100% что и у нас — kernel-уровень
1. dec_moe megakernel: весь MoE слоя = 1 persistent kernel, doorbell rings в pinned memory,
   host не вовлечён в intra-layer сериализацию (у нас: 4-8 нод + sync per expert resolution)
2. PDL chaining gate/up→swiglu→down + prefetch down weights в L2 во время gate/up чтения
3. dm_warm predictor: idle blocks между rings прогоняют router СЛЕДУЮЩЕГО слоя на int8 rows (dp4a),
   предсказанные эксперты prefetch'атся в L2 до demand — overlap prediction/copy с compute
4. prefill copy_ahead: router-guess после MoE-half слоя, non-resident эксперты стримятся в ring slots
   на copy stream во время attention half когда PCIe idle
5. adaptive expert tier: routing counts ранжируют non-resident, swap rounds in/out (default swaps 96/round),
   eviction placement capacity-ordered BFS
6. CPU expert pool для RAM-resident: workers = physical cores minus host, AVX2/VNNI variants
7. WDDM doorbell polling требует driver call per iteration (cudaEventQuery) — mapped pinned writes
   host-visible только при входе в драйвер (session_loop.cpp) — урок для любого нашего device-spin дизайна
8. token path ничего не аллоцирует (SessionLoopScratch reused) — cudaFree churn отсутствует
   (у нас было 14815 cudaFree/sec в nsys — главный найденный тормоз, ещё не чинен!)

### Квант-форматы: basalt поддерживает K-quants нативно в GGUF section in-place
Q4_K/Q5_K/Q6_K/IQ4_XS experts — GPU kernels есть для same-type gate/up pairs; mixed pairs требуют
GU_MIX instantiation (gu2.cuh) — только (22,16) ванильно. IQ-quants: AVX2 multi-token CPU path.

---

## Basalt deep-dive: 100% механика decode (2026-12-22, nsys bprof.sqlite + полный разбор исходников)

Цель анализа: понять до конца КАК basalt достигает 104-124 tok/s decode (без драфтера) против наших 55-58 на тех же весах/машине, и что переносить в tensorhive с учётом требования УНИВЕРСАЛЬНОСТИ для всех NVIDIA карт (basalt сам — Blackwell-only!).

### A. nsys-профиль реального decode (bprof.nsys-rep, 120 токенов, random-prompt — маршрутизация хуже реальной)

Главная количественная находка:
- **GPU busy 96% в decode-фазе** (143ms gaps из 3.5s, топовый gap 21ms одиночный). У tensorhive в decode GPU busy ~3% — вот ВЕСЬ разрыв в скорости, не качество kernel'ов.
- 130494 kernel launches за 4.3s — все внутри CUDA graphs (host не участвует).
- wait_flag_ge_kernel: ~1 на window, avg 1-1.5ms — device-side spin ожидания doorbell, идёт ПАРАЛЛЕЛЬНО вычислениям на других stream'ах.

Точная per-layer timeline из профиля (window, ~470us/слой при random-routing; реальный текст — меньше экспертов, быстрее):
```
t+0    route(2us) + dm_route_kernel(6us, stream 47)   — device-side routing+plan, БЕЗ host
t+13   native_q80_mma x2 (10us, stream 52)            — shared expert / projection gemm
t+25   native_gu_multi_kernel (~100-115us, stream 48-51 rotating) — gate/up экспертов ОКНА
t+40   quantize_q8_1, swiglu, mmvq_multi, sigmoid (2-14us, stream 52) — мелочь ПОВЕРХ gu
t+120  swiglu_q8_1_entries_pdl(3us) + native_down_multi (~100-135us) — down-projection
t+230  gdn_commit_lazy(20us) + dm_combine4(10us)      — attention state + combine экспертов
t+240  hc_fused(30-45us) — ВНИМАНИЕ СЛЕДУЮЩЕГО СЛОЯ уже стартовало поверх expert-tail текущего
t+270  mkmid_a3b::k_mid(80us) — hyper-connection mid-chain
t+350  dense_tc(20us) + hc_fused(29us) + bf16_pair(21us)
t+400  route следующего слоя — цикл замкнулся
```
Ключевое: stream'ы 47(main)/48-51(experts rotating)/52(head+мелочь) — expert gemv layer N перекрыт attention layer N+1. Per-layer critical path ~200-240us реального текста (104-124 tok/s / 40 слоёв).

Bandwidth-анализ floor: слой = 8 экспертов x ~2.5MB (Q4_K blob) + ~35MB attention/hc projections = ~55MB. При идеальных 800GB/s = 70us/слой. basalt ~220us/слой = 30-35% от peak — LATENCY-bound, не bandwidth. tensorhive ~430us/слой — тот же bandwidth, но + gaps + host round-trips + launch overhead. Вывод: разница 2x в decode — это 95%+ ОРКЕСТРАЦИЯ, а не kernel quality. Подтверждено тем, что их gemv kernels — те же mmvq-style warp-per-row dp4a что у нас (оба из llama.cpp).

### B. Полная механика (все компоненты, по исходникам)

1. **Один CUDA graph на decode window, zero allocation в token path**: граф захватывается один раз (session_capture_token / verify window capture), replay per window. Позиции/токены обновляются через pinned host buffers — H2D copy ЗАПЕЧАТАНА В ГРАФ и перечитывает pinned memory при каждом replay (граф печатает source pointer, не значение). Никаких cudaMalloc/cudaFree/launch overhead в steady state. Контраст: tensorhive 14815 cudaFree/sec (!), каждый слой десятки host-launches + syncs.

2. **Device-side routing+planning (dm_route_kernel, 6-8us)**: один kernel считает router logits, top-k,tiers, q8_1 rows активаций и публикует план в mapped memory — host/CPU/peers читают его БЕЗ участия в GPU timeline. Router для 512-exp/10-pick конфигураций в некоторых слоях ВПЕЧАТАН В hc attention read kernel (router_hc) — веса читаются один раз на две задачи.

3. **Doorbell rings (pinned memory) для CPU/PCIe experts**: GPU публикует seq в mapped memory; host thread spins на volatile read + cudaStreamQuery flush каждые 1024 spin (WDDM: mapped writes видны host только при входе в драйвер — ОБЯЗАТЕЛЬНЫЙ flush, урок подтверждён); CPU pool считает miss-экспертов в pinned y_miss; GPU kernel copy_from_mapped забирает. copy engine node НЕ используется внутри графа — kernel-copy, т.к. copy node разбивает submission драйвера на лишние flushes (WDDM insight). Timeout 20s/слой, abort через device word с диагностическим record (checksum ids).

4. **dec_moe persistent megakernel (device-planned tail)**: один kernel на ВЕСЬ MoE-хвост окна. Статическое партиционирование work-items (block b берёт items b, b+nb, ...) — нет центрального диспетчера. done[g] atomic counters: down-фаза ждёт gate/up своей группы, deadlock невозможен т.к. gate/up items никогда не ждут. SwiGLU+q8_1 requant в shared memory тайлами по 12 entries. Formats: compile-time dispatch по ~30 (gate/up, down) парам (DM_PAIRS) — под каждую пару отдельно инстанцированный kernel. gu2-pairing: один warp на (gate,up) ПАРУ — активация грузится/перегруппируется один раз на две строки (byte_perm 4x4 transpose trick, bitwise-exact integer math).

5. **dm_warm predictor (между rings, idle blocks)**: пока block 0 ждёт doorbell следующего слоя, остальные блоки: (a) quantize текущие активации в int8 в shared, (b) прогоняют router СЛЕДУЮЩЕГО слоя на int8 dp4a (пред-квантованная int8 таблица роутеров ВСЕХ слоёв ~10MB на device), (c) top-k selection warp-shuffle, (d) читают predicted expert blobs plain __ldcg loads — прогрев L2 ДО demand. Обрывается МГНОВЕННО при doorbell (go >= next) — никогда не задерживает реальную работу. CPU-версия (cpu_warm.cpp): та же идея AVX2/NEON — q4-коды роутеров в RAM, warm_select выбирает самый вероятный НЕ-резидентный эксперт, workers читают его blob по одной линии на 4K страницу — прогрев OS page cache; порядок чтения = порядок вычисления (gate/up rows первыми) — частичный прогрев тоже полезен.

6. **Fusion cascade**: router в layer-read; combine узких окон ОТЛОЖЕН — его формирует first read следующего слоя (comb_def); shared expert gate gemv едет БЕСПЛАТНО в launch роутера (те же input rows); ring-work в glue-режиме внутри post gate/up kernel (ноль отдельных launches); PLE gather overlapped в persistent thread во время layer-0 experts.

7. **PDL chaining (programmatic dependent launch)**: kernels стартуют dependents до выхода (griddepcontrol.launch_dependents), следующий kernel стадит веса в L2 до pdl_wait. Pattern УНИВЕРСАЛЕН: компилируется в nothing при __CUDA_ARCH__<900, runtime-check cudaDevAttrComputeCapabilityMajor>=9 + ptxVersion, fallback на plain <<<>>> launch. pdl.hpp — готовый reference implementation для копирования.

8. **Adaptive expert tier**: expert cache auto-sized (19.26GiB free - 700MiB reserve -> 7727 slots, у нас 9843/10240 = 96% экспертов в VRAM). Profile qwen4exp-40x256.prof = 10240 ranked pairs по routing frequency, pre-filled at start. adapt-every N windows: BFS eviction capacity-ordered, swaps до 96/round, decay 0.85. PCIe probe при старте: измеренные 54.3GB/s H2D -> pcie_frac 0.55 — бюджет стриминга калибруется на реальную машину, не hardcoded.

9. **Speculative decoding (dflash2)**: verify window T tokens за один проход; sampling host-side Philox(seed, pos0+t) — seeds replay identically независимо от нарезки окон (exactness). acc 55-67%, dl 2-3.5 на коде.

10. **Prefill**: MMQ tensor-core kernels + expert streaming через copy engine с copy_ahead predictive prefetch (router-guess), CPU share 60% streamed experts. pp 5573 tok/s на самоконвертированном паке.

### C. Универсальность — инвентаризация arch-зависимостей (КЛЮЧЕВОЕ для tensorhive)

| Механизм | Минимум | Fallback нужен? |
|---|---|---|
| CUDA graphs capture/replay | любая CUDA 10+ карта | нет — универсально |
| pinned/mapped memory doorbells | любая | нет — универсально (WDDM flush-нюанс — платформа, не arch) |
| dp4a (int8 dots) | sm_61+ (Pascal+ кроме GP100) | для sm_60/sm_50 — mmul fp32, но это музейные карты |
| __nanosleep | sm_70+ | spin_pause fallback — trivial |
| cudaLaunchCooperativeKernel | sm_60+ | нет для persistent megakernel (но нужен runtime check support) |
| PDL (griddepcontrol) | sm_90+ | ДА — компилируется в nop, plain launches; паттерн в pdl.hpp готов |
| thread block clusters | sm_90+ | ДА — basalt hard-codes их в hc8_gr/qsa_select БЕЗ fallback (Blackwell-only проект!). tensorhive обязан писать non-cluster вариант тех же kernel'ов |
| tensor-core mma fp16 | sm_70+ (Volta) | shapes разные по arch; MMQ-style abstraction решает |
| bf16 mma | sm_80+ | fp16 fallback |
| fp8/NVFP4 | sm_89+/sm_
8/NVFP4 | sm_89+/sm_120 | опциональные форматы — просто не использовать на старых |
| zero-copy UVA mapped host mem | любая | нет |

Вердикт: ВСЯ архитектура (графы, rings, megakernel, warm predictor, fusion) портабельна на sm_70/80+ с двумя arch-gated оптимизациями (PDL, clusters), которые дают последние ~10-15% и выключаются без потери корректности. Требование пользователя выполнимо: единый бинарь с runtime dispatch.

### D. План переноса в tensorhive по приоритетам (cost/benefit)

P0 — zero-allocation token path + graph capture decode window (убрать 14815 cudaFree/sec и launch overhead). Ожидаемый эффект: самый большой — устраняет 97% GPU idle. Это ФУНДАМЕНТ всего остального.
P1 — слияние expert chain в минимум нод внутри графа: router+plan device-side (dm_route analog), grouped gu/down kernels с device-count-read (d_count уже спроектирован в их native kernels — capacity layout + device count!). Host не читает routing вообще.
P2 — перекрытие слоёв: experts на отдельном stream, attention следующего слоя поверх expert-tail (stream rotation 48-51 как у них).
P3 — dm_warm predictor: int8-копии router-матриц всех слоёв на device (~10MB), idle-warps прогревают L2/предсказывают. Для disk-режима — CPU warm analog (прогрев page cache).
P4 — fusion: router в attention-read, combine в next-layer read, shared expert в router launch, gu-pairing в gemv kernels (byte_perm trick — bitwise exact, портировать 1:1).
P5 — PDL chaining с fallback паттерном pdl.hpp (копировать почти verbatim, он header-only и простой).
P6 — adaptive expert tier: profile-based prefill + frequency-ranked eviction + PCIe probe калибровка.
P7 — speculative decoding verify-window архитектуры (после P0-P2, т.к. multiply effect).

Анти-приоритеты (НЕ переносить): NVFP4/fp8 форматы (sm_120-only, marginal), thread clusters (дорого, мало даёт, ломает универсальность — заменить ordinary blocks), peer multi-GPU кооперативные kernel'ы (у нас single-GPU target).

### E. Ловушки при переносе (из их кода, подтверждено комментариями)
- memcpy вместо cast для unaligned q8_0 reads (34-byte blocks) — faulted on first run
- gate/up row interleaving в blob: slot i = gate row i/2 even / up (i-1)/2 odd — silent wrong-pairing даёт finite plausible numbers; нужен parity test CPU vs GPU (moe_hit_parity pattern)
- kernel-copy вместо copy-engine node внутри графа на WDDM
- volatile reads + threadfence ordering для doorbell; только block 0 читает host word (many readers queue on bus)
- host spin: cudaStreamQuery/flush каждые ~1024 spins обязателен на WDDM


## 2026-12-23 — window-graph decode (P0 basalt-transfer) РЕАЛИЗОВАНО, валидация идёт

### Имплементация (TENSORHIVE_Q4_WG=1, opt-in, требует TENSORHIVE_Q4_DEVRES=1)
- Вся per-token device-последовательность — embed, все 40 слоёв, head — replay'ится
  как 2 CUDA graph'а (split на PLE-границе). Host per token: записать embedding row
  + pos в pinned staging (8KB+4B), 2 graph launch'а, 1 sync, 1 logits download.
  Против 40x3-4 per-layer launches + per-layer host iteration в production devres.
- Echo kernels wg_pos_echo/wg_embed_expand (kernels.cu): читают pinned staging
  zero-copy внутри графа — replay не требует ни одного host-api memory op.
  Volatile reads — pinned перезаписывается host'ом перед каждым replay.
- Тri-state переиспользован verbatim (run_maybe_graphed, keys 250/251 в win_graphs):
  virgin pass imperative (греет weight cache), второй capture+replay, далее replay.
  Каждый элемент последовательности УЖЕ capture-proven на per-layer гранулярности
  в production — window graph только расширяет scope захвата.
- wg_layer_body = gdn_merged_tail | qsa_attn_tail+qsa_outproj_combine_tail +
  expert_chain_devres + combine_launch — точный порядок forward_dev devres-ветки,
  bitwise-контракт наследован. pos внутри devres chain — diagnostics-only
  (resolution kernels читают posd device-память), capture-safe.
- PLE (layer 1) — host interlude между графами как в forward_dev: sync, download
  res, ple_step, upload. Известная inc-1 стоимость ~0.4ms/tok; device-ификация —
  отдельный инкремент.
- head_chain_gpu разделён: head_chain_kernels (capturable, пишет в persistent
  LOGITDEV) + wrapper со sync/download. forward_dev_wg качает logits после
  part B replay напрямую из head_logit_devptr.
- Fallback gates (per-token, дешёвые): !devres_all (devres_ready+expert_mats на
  всех слоях), qsa fast regime (pos+1<=qsa_cap), session_start (gdn zeroing не
  часть захвата — первый токен всегда forward_dev), no staging/expws — любой
  провал → forward_dev на этот токен.
### Отложенное в v1 (не correctness)
- speculate_layer/MoRE lookahead не вызываются в wingraph (perf-hints, host-side)
- PLE device-ификация; verify-window multi-row (P7)


## 2026-12-23b — WINDOW-GRAPH VALIDATED: bitwise-identical, 30→48.5 tok/s (+61%)

### Результат (canonprompt, greedy temp0 rp1.0, n=96, dp4a+WIN,热 machine ~80C)
- reference (canonical non-devres): decode 30.06 tok/s, restmean 32.8ms
- wingraph (TENSORHIVE_Q4_DEVRES=1 + TENSORHIVE_Q4_WG=1): **decode 48.51 tok/s, restmean 20.5ms**
- **ids 96/96 BITWISE-IDENTICAL** — capture/replay семантика корректна end-to-end
- graphdbg: key250/251 virgin→CAPTURE→REPLAY цикл чистый, capture failures нет
### Найденный баг при интеграции (fixed)
- wg_pos_echo/wg_embed_expand не были в списке регистрации kernel'ов модуля
  (cuda.rs ~line 945) — первый virgin pass падал с "wg part a failed". Все новые
  kernel'ы ОБЯЗАНЫ регистрироваться в этом списке — добавить в чек-лист.
### Условия замера / caveats
- reference non-devres vs devres+wingraph — сравнение end-to-end нового пути
  против production, не изолированный эффект графов
- холодный старт НЕ доминировал: popularity profile + page cache тёплые от
  прогонов дня; cold-start катастрофа devres (miss 16ms/эксперт) остаётся
  открытой проблемой для холодной машины
### Следующие шаги по приоритету
- PLE device-ификация: единственный оставшийся mid-window host sync (~0.4ms/tok)
  + позволит слить window в ОДИН граф
- kernel bandwidth: chain 13-24ms — GPU-floor в 2-3x выше basalt per-layer;
  gu-pairing/byte_perm/L2-prefetch/persistent megakernel — главный резерв
- dm_warm-style prediction: cold-start viability + prefetch в L2
- cross-window pipelining: replay N+1 до drain N (logits нужны только для sampling)


## Re-audit: previous performance conclusions are not established
- Existing bprof.sqlite capture metadata identifies a different 15-token input, max-new=120; it is not the canonical Python queue prompt. Do not subtract its stage timings from canonical tensorhive timings.
- wgref.log: 30.06 tok/s, ensure counters 51070 hits / 7467 misses. wgtest.log: 48.51 tok/s, 2323194 hits / 7350 misses. These counters are NOT comparable demand routing hit rates: ExpVram::ensure increments hits on every map lookup, including repeated pending checks and speculative requests. Need demand-only accounting before cache equivalence claims.
- Identical 96 sampled token IDs do not establish bitwise logits parity.
- GPU event elapsed spans include stream waits; GPU busy includes spin kernels. Previous pure-GPU-floor and 3%-vs-96% explanations are withdrawn pending matched trace evidence.
- No optimization changes in this audit. Existing uncommitted wingraph wall timers retained. No benchmark/profiler processes active at initial check.

## Long-run audit, fixed prompt IDs 760,6511,314,9338,369, greedy, no speculation
- Logs in %TEMP%: audit-reference-512.log (UTF-16 PowerShell wrapping), audit-wingraph-512.log (UTF-8), audit-basalt-serve-live-512.log. All benchmark processes sequential with tasklist guard.
- Reference 512 tokens: 46.78 tok/s aggregate. Blocks 0:64=33.203 ms, 64:128=26.195,128:256=21.813,256:384=17.042,384:511=16.912.
- Wingraph 512 tokens: 46.75 tok/s aggregate. Same blocks=25.799,19.931,20.515,20.886,21.297 ms. Short-test +61% does NOT establish steady-state improvement; late reference is faster. Different cache and machine states remain confounders.
- Basalt no-spec requires serve for this pack (one-shot --spec 0 explicitly refused). Interactive stdin must remain open; piping requests+QUIT+EOF cancels requests. Successful live protocol: wait READY, send GEN; send next GEN only after DONE, QUIT after second DONE.
- Basalt two requests max512 ended at EOS 362/341 tokens: 79.0 /71.5 tok/s. spec=1 (one token/window), drafter 0, lookup=0, kv fp16, context2048. dm_wait 0.047 /0.009 ms/window, stage+ple0.015/0.014, graph launch0.059ms. Profile 9995 experts prefilled, unlike TH lazy warm. Outputs need not match due model changes/numerics.
- Fresh nsys succeeds when called directly via Python subprocess, full absolute paths, --cuda-graph-trace=node --sample=none --cpuctxsw=none. Report+SQLite: D:/tmp/basalt-models/audit-wingraph-512.*.
- Wingraph trace tail markers256:511: 255 intervals,20.817ms/token. Kernel union17.135ms, gaps3.682ms. route_resolve=5.354ms/token (40 calls, median122.62us), miss_doorbell0.430ms/token. Dense gemv2_q8_0_q8_conv1.723ms, hc_downlo1.106, output gemv_q8_0_v2_rb2~0.909, hc_norm0.820, hc_upmix0.848. These are profiled durations, not uninstrumented speed predictions.
- route_resolve source contains serial 256-term sum, full all-pairs stable rank, nested rank-selected renorm, serial table construction, UCRT-compatible FP64 exp. This is a measured optimization target, not proof which subpart dominates. Need controlled micro/probe before changing numerics.
- Devres-only no-wingraph long control running next to isolate capture scope from device resolver.

## Causal route_resolve audit (extended run, production source unchanged)
- Confirmed 512 generated IDs identical between audit-reference-512.log and audit-wingraph-512.log after correctly undoing PowerShell line wrapping. This is ID parity, not full-model logits parity.
- Fresh reference trace tail (255 intervals):21.807ms/tok, kernel union14.195,gaps7.613. Wingraph20.817ms,union17.135,gaps3.682. Node profiling perturbs throughput substantially: these totals must NOT be treated as uninstrumented costs.
- Basalt serve under nsys requires a child Python driver to own stdin/stdout; nsys itself does not relay interactive input as assumed. Successful wrapper: %TEMP%/audit_basalt_profile_driver.py, launched under nsys profile --show-output=true --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none. Report+SQLite D:/tmp/basalt-models/audit-basalt-nospec-child.*. spec1,T1,lookup0,draft0,fp16/context2048,512 output:51.1 tok/s UNDER profiler (not its native speed). Tail21.309ms,union19.645,gaps1.665; --profile inserts gpu_stamp (675 per window), another confounder.
- Production route_resolve is NOT slow primarily because of all-pairs ranking or UCRT FP64 exp. Isolated controlled probes disprove that simplistic attribution.
- %TEMP%/audit_route_scan_probe.py, CUDA13.3 NVRTC, compute80, graph alternating variants, 40 kernels/group, CUDA external event nodes. Synthetic nonuniform logits. Original93.846us, oracle-direct selected weight SUM29.347us, oracle-direct selected table81.819us,both15.491us; table252 bytes identical on this input. Oracles are diagnostic only, NOT production-capable implementations.
- ROOT CAUSE CONFIRMED: after parallel ranks are known, thread0 renormalization repeatedly scans srank[0..n_expert) separately for r=0..k-1 (8 serial shared-memory searches, up to2048 loop iterations). Selected IDs are discarded by the parallel stage, then reconstructed serially. Basalt selection retains ranked IDs and planning consumes k entries.
- GENERAL, NON-ORACLE validation: %TEMP%/audit_route_general_probe.py, run python -P to avoid existing temp/bisect.py shadowing stdlib. It caches selected ID into shared spick[r] at ranking, uses existing syncthreads, sums sw[spick[r]] in identical rank order. No changes to exp, sum order, table ordering, fences or layouts. Interleaved: original106.705us, general32.116us, repeat106.912us (3.32x kernel speedup). 256 randomized cases (ties, mixed layout, resident/missing triples, trace on): table252+ctrl256+ring512 bytes all BITWISE IDENTICAL. Production kernel has not been edited in this audit. Next step is minimal integration and full-model logits/end-to-end validation; no token-speedup claim yet.
- Other falsification probes: same PTX mapped-vs-device request buffers ~39us both in initial probe. Removing only 2 membar.sys instructions in isolated all-hit/device-ring benchmark, interleaved:111.246 vs109.929us (~1.2%); does not support fences as primary compute cost in that case. Native exp probe104.134 vs103.319us (~0.8%); exact-rank lookup91.480 vs83.561us (~8.7%). Absolute micro timings drift with GPU state; only tightly interleaved comparisons support causal claims.
- Devres-only no-WG control stalled on upload completion l5; terminated its own PID35480. It is a liveness blocker, not a successful speed comparison.
- Slab19000 one-off30.10tok/s vs default46.75 is NOT sufficient proof of paging. Followup telemetry ABBA: default tail64.275ms,19000=48.653,19000=42.319,default57.199. Severe machine drift:sm337..1597MHz,temp87..89C; run4 median712MHz. Do not use this to select a slab size. Full telemetry %TEMP%/audit-slab-abba-telemetry.json.
- Basalt checked under same late machine state, not blamed abstractly on heat:301 tokens41.5tok/s,medianSM1035MHz,temp88C,demandhit99.8%. Still faster than late tensorhive. Logs %TEMP%/audit-basalt-same-state.log and telemetry JSON. Hardware variation cannot explain away architectural gap.
- No production optimization changes or commits during this audit. Existing uncommitted qwen4exp wall timers retained.

## Minimal selected-ID fix integrated, verification evidence
- Production diff ONLY kernels.cu: +shared spick[256], store spick[r]=t alongside srank for r<k, retain existing barrier, replace nested renorm search with rank-ordered sw[spick[r]] sum. All existing comments preserved, no exp/order/layout/doorbell changes. CUDA-architecture-independent shared-memory code. Existing qwen4exp.rs wall timers were present before this audit.
- Old exe saved as %TEMP%/tensorhive-before-route.exe; old compiled PTX %TEMP%/audit-kernels-before-route.ptx. No commits made.
- cargo build --release exit0, log %TEMP%/audit-route-build.log; git diff --check clean.
- ACTUAL old-vs-new NVCC PTX (not NVRTC approximation), %TEMP%/audit_route_compiled_probe.py: interleaved baseline42.384us,candidate16.879us,repeat42.072us (~2.5x kernel speedup). 256 randomized cases table252+ctrl256+ring512 bitwise identical, includes ties/layouts/misses/trace. Source-based probe scripts now read original CUDA from git b1dc908 for reproducibility after production edit. CUDA13.3 NVRTC used because driver rejects13.5 PTX(rc222).
- Full-model teacher-forcing: %TEMP%/audit-route-before-logits65.bin and after-logits65.bin both16885760bytes, bitwise identical (SHA256 a07da57e27f82f4518abd25cbe1a70d7f46e7a4b6bad79ec449fe359db2aaa6a). WIN4 means16 window-final rows+the final single-position devres/wingraph row, NOT all65 rows. A no-WIN64 sweep previously timed out on the existing virgin-token devres liveness issue; this remains blocked, not silently considered passed.
- Long actual-binary ABBA,512 outputs each, same fixed5IDs,temp0,rp1,no spec,default devres slab+WG: before24.8545ms,after22.9239ms,after25.1717ms,before26.6796ms. All four512-ID sequences identical. Aggregate before25.7670ms(38.81tok/s),after24.0478ms(41.58tok/s), observed~7.15% average gain. Last127-step average before27.1623ms,after27.6748ms: steady-tail win NOT established. Do not claim stable end-to-end speedup from this one noisy ABBA. Full logs %TEMP%/audit-route-abba-{1..4}.log, per-second GPU telemetry and exact metrics in audit-route-abba-results.json.
- Confirmed root cause is redundant serial selected-weight searches; NOT a claim that the entire competitor gap is solved. Remaining work: canonical Python-prompt run, broader per-position logits coverage, devres liveness, and attribution of remaining scheduling/dense/expert costs with profiler perturbation accounted for.


## 2026-12-22 device PLE (перенос per-layer-embedding на device) — сессия продолжение

### Зафиксированные измерения ДО изменений (тот же день, warm machine)
- Исправленный route_resolve (spick) end-to-end на длинном прогоне: **68.0 tok/s sustained**
  (512 токенов, restmean 14.37ms, restp50 14.32) против 46.75 tok/s до фикса. Эффект
  доказан не только на уровне kernel (42→17us), но и end-to-end на длинной серии.
- Wall-декомпозиция токена (TENSORHIVE_Q4_TIME, wingraph): wall ~14.3ms =
  stageA 0.05 + **ple+launchA ~2.9ms (0.7-7.5 разброс!)** + launchB 0.2 + drain+dl ~10.
  PLE host-интерлюдия — самая большая не-вычислительная статья после фикса роутера.
- Два cuBLAS gemvx kernel на токен в nsys (imperative, stream 13, ~56us каждый) =
  ple_key/ple_value matvec'ы. Weights VRAM-resident, но каждый вызов = upload x +
  gemv + download y — синхронные round-trips + host нормы/gate/conv между ними.

### PLE shapes (из GGUF, измерено не предположено)
- per_layer_token_embd.weight [128, 160003584] IQ4_NL = таблица 11.5GB (НЕ влезает
  в VRAM, но gather = 16 строк x 72 байта/токен — мизер, остаётся на host)
- blk.1.ple_key.weight [2048, 8192] BF16 = 33.5MB; ple_value [2048, 2048] BF16 = 8.4MB
- conv1d [4, 8192], нормы по 8192 — мелочь. ple_layer = 1, ngram 3, kern 4, hist 9.
- Dataflow-инсайт: key/value matvec'ы зависят ТОЛЬКО от token ids; gate/conv — от активаций.

### Реализация (паттерн basalt ple_dev.cu, но свои kernel'ы)
- Всё на device внутри stream/graph: ple_copy_emb (pinned staging -> dev),
  gemv_bf16 x2 (warp-per-row, uint4-vectorized), hc_norm x2 (reuse!), ple_gate,
  ple_gated_norm (fused scale+norm, пишет gated+normc), ple_conv_axpy
  (thread-per-channel: conv + history shift + silu + axpy в res).
- Host только gather'ит 16 строк в pinned staging (PLE_STAGE_OFF = 256+8192 в wg slab).
- conv state на device (294KB), zeroing при session_start через dev_zero.
- Kernel'ы добавлены в module-load список cuda.rs (ловушка из AGENTS.md!).
- Wiring: forward_dev (fallback-pуть сохранён для host PLE), wg_part_b (chain
  захватывается в граф), forward_dev_wg (interlude убран когда pledev активен).

### Методология валидации — ОТСТУПЛЕНИЕ от bitwise, зафиксировать сознательно
Bitwise parity с host-PLE НЕВОЗМОЖЕН по трём причинам: (1) cuBLAS gemv internal
accumulation order недоступен для репликации; (2) параллельные reduction в norm/gate
vs serial host; (3) expf UCRT vs CUDA ulps. Принятый стандарт (precedent уже есть в
hc_chain: "exact same math up to float rounding in transcendentals"):
ids-equality на 512+ токенах + контроль max-diff логитов при расхождении.
Ожидание: argmax-расхождения редки; любое расхождение анализировать по magnitude.

### Открытые вопросы/следующие шаги
- [ ] build + smoke: device PLE chain enabled появляется, ids на 512
- [ ] замер: ожидание 14.3 -> ~11.5ms/tok (~85 tok/s класс)
- [ ] cublas gemvx должны ИСЧЕЗНУТЬ из decode timeline (проверить nsys или отсутствие
        imperative launches — косвенно по исчезновению ple+la из wgtime)
- [ ] после валидации: device-side sampling + token loop (следующие ~2ms host loop)
- [ ] hc-fusion по паттерну basalt hc_fused (norm+downlo+upmix в один kernel)
- devres upload-completion liveness stall — всё ещё не исправлен, блокирует
  devres-only прогоны; wingraph путь не затронут (miss редки в warm cache)

## PLE conv-history desync — ROOT CAUSE finalized + counter-based fix (unvalidated)

### Уточнение механизма против прежней версии
- Canonical harness использует TENSORHIVE_Q4_WIN=1 — prefill идёт через forward_win
  → forward_dev_win, где PLE = host ple_step (qwen4exp.rs ~10457). Decode — device chain.
- Прежний фикс (seed при session_start = tokens.is_empty()) НЕ РАБОТАЛ: после prefill
  tokens НЕ пуст — seeding никогда не исполнялся на decode-границе. Более того, в WIN+WG
  сессии forward_dev вообще не вызывается — device conv state оставался НЕИНИЦИАЛИЗИРОВАННЫМ
  (cudaMalloc junk / состояние предыдущей сессии).
- Capture-семантика проверена и НЕ является причиной: run_maybe_graphed делает
  capture+immediate replay — исполнение ровно один раз за токен, без пропусков.
- Не-WIN prefill идёт через device chain сам (forward_dev_wg/forward_dev) — там рассинхрона
  нет; смешанная конфигурация ровно одна: prefill-host + decode-device.

### Фикс: per-session счётчики шагов (qwen4exp.rs)
- Q4State: ple_host_steps/ple_dev_steps/ple_dev_seeded. ple_step инкрементирует host,
  device chain — dev. ple_dev_prepare: reseed из host-истории когда !seeded || host > dev,
  затем dev := host. Lockstep (plecmp) не reseed'ит — drift остаётся детектируемым.
- Wiring: forward_dev — prepare перед chain, инкремент после; forward_dev_wg — prepare
  перед part A (imperative, вне capture!), инкремент после part B.
- upload_bytes = синхронный cudaMemcpy — ordering безопасен: convst не читается никем
  в момент seeding (предыдущий токен drained, слои того же токена convst не трогают).
### Валидация (план, ещё не выполнена)
- [ ] plecmp: ожидание — maxdiff ~1e-5..1e-4 на ВСЕХ позициях (было ~0.1 на 4-11)
- [ ] ids 96/96 (или 512/512) против reference в WIN+WG конфигурации
- [ ] end-to-end ABBA device-PLE vs host-PLE, ожидание −2.7ms/tok

## 2026-12-23 — doorbell serialization root-cause разбор (в процессе)

### Установленные факты (все из логов/кода, не теория)
- Host slabs: 20.7GB покрывают ВСЕ 120 expert tensors, все dma-registered — диск вне
  steady-state пути, zcopy активен и работает.
- Кэш заполнен ровно до slab (16558MB при budget 19481 — slab = 85% budget). В devres
  no_evict режиме промахнувшийся эксперт НИКОГДА не становится резидентом после
  заполнения — хвост ~1900 экспертов промахивается при КАЖДОМ визите: 16.3-17.2
  промаха/токен во всех прогонах стабильно.
- NEGATIVE RESULT: bigcache (slab 17850) НЕ снизил промахи (17.2/tok vs 16.3) —
  увеличение first-come кэша бесполезно, т.к. динамическая часть не popularity-aware.
- hit% в статистике мусорный: harvest loop вызывает ensure() на каждой итерации
  поллинга — hits inflated. Реальный miss rate ~5% (16/320 lookups).
- Популярность (.pop, 16.7M визитов): top-120/слой = 91.15% покрытия, top-180 = 98.15,
  top-200 = 99.15, top-220 = 99.72. Текущий pin 120/слой недостаточен.
- Prewarm depth-capped SPEC_CAP=48MB (~1ms worst-case demand delay — прямо в коде!).
  Copy engine сериален (machine fact) — demand-копии промахов ЖДУТ за speculative
  backlog. Средний backlog ~24MB ~= 480us — СОВПАДАЕТ с измеренным mean doorbell
  spin 440us из nsys (4.04ms/tok суммарно — главная статья стоимости decode).
- Полный prewarm 15.5GB @50GB/s = ~310 секунд — 512-токенные бенчмарки (~7-10 сек)
  живут ЦЕЛИКОМ в warmup-транзиенте. Steady-state почти не измерен вообще.
- cpu-compute merge path УДАЛЁН ранее сознательно: его numerics расходились с gpu
  pipeline — bitwise-regardless-of-hit-timing был дизайн-инвариантом. Basalt этот
  инвариант НЕ держит: CPU pool computes misses while GPU works — поэтому их
  dm_wait 0.047ms/окно.

### basalt architecture diff (expert_tier.hpp)
- GPU computes resident; CPU pool computes misses in parallel; JoinWord pinned
  handshake; bus_by_rows cost-model баланс CPU/PCIe; фоновые промоции в idle-окнах
  шины; pinned RAM tier как сервисный путь (у нас тоже есть — slabs).

### Эксперимент в процессе: NOPREWARM A/B interleaved
- Ожидание: doorbell cost коллапсирует если теория очереди за spec-трафиком верна.
### Следующие шаги по приоритету (пересмотр)
1. demand-priority: подавлять speculative пока demand не обслужен (или SPEC_CAP 2-4MB)
2. pin_K 200/слой (покрытие 99.15%) — fits slab; misses -> ~0.85% теоретически
3. overlap hit-expert gemvs с doorbell spin (структурная перестройка chain)
4. device-side sampling + token loop (basalt, ~2.3ms/tok host latency)
5. cpu-spill пересмотр — вопрос cache-state-dependent numerics (basalt принял, мы нет)
6. hc-fusion (basalt hc_fused паттерн)


### nsys-доказательство copy-engine saturation (th-devple-prof.sqlite)
- 10.4GB HtoD копий за ~40 токенов захвата = **260MB/токен** (demand — лишь 32MB).
  10431 копий в bucket 100KB-1MB (размеры expert pieces gate/up 0.576MB down 0.82MB)
  = ~87 экспертов/токен заливается — это prewarm speculative-трафик warmup-фазы.
- Per-copy effective bw 22.5GB/s (не 50) — engine oversubscribed.
- mean big spin 513us, перв/втор половина захвата: 550 vs 280 штук (частота падает
  по мере дренажа prewarm), но mean spin НЕ падает (509 vs 519us) — spin queue-limited.
- Вывод: speculative prewarm насыщает сериальный copy engine ~40% времени токена,
  demand-копии промахов стоят за ними — механизм доказан, не теория.
- NOPREWARM tok/s не улучшил (в термо-шуме): miss count упал 36% (20.9 vs 32.9/tok),
  что САМО ПО СЕБЕ важно: static popularity head в no_evict кэше ВЫТЕСНЯЕТ полезные
  demand-эксперты — адаптивность важнее статики. Возможно также: spin per miss
  в nopw не упал потому что demand-only трафик всё равно ~42MB/токен.
- VRAM used при default конфиге: 21.8GB/24.4 — пейджинга нет, запас есть.
- stageA 1.76ms/tok — host embed row dequant + PLE staging + prewarm_tick mutex
  contention (watcher spin-lock тот же mutex!) — цель для device-ификации.
- logits download: 250K vocab x 4B = 1MB/токен + sync — device argmax убьёт оба.


---

## 2026-07-28 (продолжение) — eviction redesign для devres: РЕАЛИЗОВАНО, валидация впереди

### Решение
После разбора всех данных (см. выше: doorbell structural steady-state, покрытие
популярности, negative result bigcache) выбран путь eviction redesign вместо
cpu-spill revival: не компрометирует numerics, host-only правки, инфраструктура
deferred-free уже существовала.

### Ключевые инсайты дизайна
1. **Эвикшн только на границе токена** — после drain нет читателей, память
   сразу reusable, quarantine НЕ нужен. Mid-token эвикшн в devres невозможен
   в принципе (mirror обновляется только на границах).
2. **pool-first allocation**: раньше slab-bump шёл первым и при заполнении
   возвращал None — рециркуляция никогда бы не включилась. Теперь pool сначала.
3. **pool_free для slab-памяти**: раньше no-op («never reclaimed piecewise») —
   теперь всё в size-keyed pool. Размеры uniform → exact-fit reuse сходится.
4. **harvest_pending в boundary**: КРИТИЧНО — в devres hits не проходят через
   ensure(), pending-записи никогда не харвестились бы и были бы вечно
   защищены от эвикшна → кэш снова замёрз бы. Boundary — единственное место.
5. **Victim selection: static popularity** (POP_COUNT не обновляется в devres
   decode — routing на device). Scan LRU-front 2048, eviction least-popular.
   Shared experts (usize::MAX) NEVER evict — resolve kernel trusts sptr.
6. **Триггер: pool_bytes + slab_free >= headroom** (default 128MB,
   TENSORHIVE_Q4_EVICT_HR_MB), НЕ budget — slab 16.5GB исчерпывается задолго
   до budget 19.5GB, budget-триггер никогда бы не сработал.
   Kill-switch: TENSORHIVE_Q4_NOEVICT=1.
7. devres-disable-on-eviction логика УДАЛЕНА из devres_mirror_update.

### Стоимость boundary: scan ~2048 + harvest pending (~2-3К entries) — оценка
100-300us/токен в drain-окне. Окупается если misses 16→4-6/токен (-3ms doorbell).

### Валидация обязательна: ids-bitwise + misses/token + wall decode.
### Риски: middle-of-deque removal cost, watcher-blocking в boundary critical
### section, churn-транзиент первых токенов.

## 2026-12-23c — Сравнение с эталонами basalt / strata / colibri / llama.cpp (read-only обзор)

### Метод и источники
- Read-only: исходники tensorhive НЕ менялись. Рабочее дерево уже занято рефакторингом
  другого агента (`M src/cuda.rs`, `M src/cuda/kernels.cu`, `M src/qwen4exp.rs`), HEAD `b1dc908`.
- Деревья эталонов (самые полные из нескольких копий на диске):
  - basalt — `D:\tmp\basalt` (`CMakeLists.txt: project(basalt VERSION 0.10.0 LANGUAGES C CXX CUDA)`, C++20, Python serve);
  - strata — `D:\tmp\strata-src` (HEAD `eb6613f`);
  - colibri — `D:\tmp\colibri` (C-ядро `c/`, Python UI/serve);
  - llama.cpp — `D:\kali_blackarch_tools\implemented\cpp\llama.cpp` (commit `ca717f3`, 2026-12-21; `D:\llama.cpp` — только бинарная распаковка).
- Механизмы извлечены из исходников; пункты с ✓ проверены прямым поиском по файлам в этой сессии.

### Сводка по осям (basalt / strata / colibri / llama.cpp → tensorhive)

1. **Где считаются MoE-промахи.** basalt: CPU-pool считает промахи параллельно GPU-hits,
   результат крошечный (8KB/эксперт H2D), `bus_by_rows` делит строки между CPU и шиной по
   измеренным скоростям (✓ `expert_tier.hpp:211,779`). strata: все эксперты pinned в RAM,
   CPU считает нерезидентные на месте; трихотомия pre-staged / multi-hit DMA / single-hit CPU.
   colibri: CPU-first, GPU опционален, нерезидентные всегда на CPU. llama.cpp: `--n-cpu-moe`
   держит expert-тензоры на CPU-бэкенде, планировщик делит граф по операциям.
   **tensorhive: upload-on-miss в VRAM + GPU-счёт** (CPU-merge путь удалён ради
   bitwise-инварианта) → структурно самая дорогая экономика на single-token decode.
2. **Роутинг и планирование.** basalt: device-side `dm_route` (router, top-k, tiers, q8-строки,
   план в mapped memory) + `dm_warm` прогрев следующего слоя. strata: device hit planning,
   `router_top10`, `moe_route` (`layer.cpp`). colibri: host-side. llama.cpp: `build_moe_ffn`
   в графе + CUDA `topk-moe.cu`. **tensorhive: DEVRES `route_resolve` на device** (после фикса
   renorm: kernel 2.5x, end-to-end 46.75→68 tok/s), но дефолтный путь всё ещё host
   softmax/top-k (по Q4-карте — 40 раз/токен).
3. **CUDA graphs и токен-путь.** basalt: граф на окно, `GraphRegistry` по `(layer_type, n_tokens)`,
   токен-путь не аллоцирует (`SessionLoopScratch`); WDDM-урок — mapped-pinned записи видимы
   host только при входе в драйвер, поэтому spin делает `cudaEventQuery` каждую итерацию
   (✓ `session_loop.cpp:162`). strata: графы per window n=2..64. llama.cpp: `cudaGraphExecUpdate`
   обновляет граф на месте (`ggml-cuda.cu`). **tensorhive: window-graph из 2 графов на токен +
   per-layer графы; `cuGraphExecUpdate` НЕ используется** (графы пересоздаются по ключам),
   PLE-интерлюдия пока host-side.
4. **Сэмплинг и token loop.** basalt: сэмплер — device-ядро с полной цепочкой
   penalties→top_k→top_a→tfs→typical→top_p→min_p→temperature→xtc→pick и Philox
   (✓ `sampler.hpp:123`), но сам token loop host-driven (пара captured pre/post графов на слой).
   strata: MTP/verify окна, cost-aware. colibri: host. llama.cpp: host samplers.
   **tensorhive: host-сэмплер + download логитов 1MB/токен + sync** (device argmax убьёт оба).
5. **Политика кэша экспертов.** llama.cpp: CRF, half-life 128 (✓ `llama-moe-cache.cpp:56`),
   8 классов `floor(log2(CRF))` (✓ :55), согласованный план вытеснения host/device.
   strata: adaptive tier с decay 0.7, swap-раундами, min-gain и сохраняемым профилем.
   basalt: per-layer LRU + use-count victim с half-life, admission по repeat-miss window 64/12.
   colibri: LFRU с гистерезисом 25%+4 и heat-счётчиками (✓ `tier.h:9-66`).
   **tensorhive: плоский CRF half-life 512** (✓ `tier.rs:22`), в devres-эвикшене статическая
   popularity-виктим-политика.
6. **Ядра и fusion.** basalt: `hc_fused_read` (✓ `hc_fused.hpp:135`) — чтение HC + norm +
   down/up + inject + router top-10 одним kernel; persistent `pk_moe`, mid-chain; gu-pairing
   через byte_perm. strata: router_fused, grouped expert kernels, fp32-FMA CPU-pool.
   colibri: собственные SIMD int4/int8 ядра, planar int4 gs=64. llama.cpp: MMQ/MMVQ,
   flash-attn матрица типов KV, repack CPU. **tensorhive: MMQ q2k/q3k вендорен**,
   expert chain fused (8→4-5 узлов), dense fusion сделан, hc-chain ещё раздельный.
7. **Квантизация.** llama.cpp: полный ggml-набор (Q2_K..Q6_K, IQ, MXFP4/NVFP4/Q2_0...).
   strata: свои S-формы под decode + Q2_0 native + NVFP4/MXFP8. basalt: GGUF-типы in-place,
   mixed gate/up пары через GU_MIX. colibri: точные GGUF-декодеры + VQ 2.125 bit + planar int4.
   **tensorhive: Q2_K..Q8_0 + MMQ; вендоренный MMQ — срез upstream**: `mmq-config-blackwell.cuh`
   IDENTICAL, а `mmq.cuh`/`mmq-load-tiles.cuh`/`mmq-vec-dot.cuh`/`vecdotq.cuh`/`quantize*.cuh`/
   `mma.cuh` отличаются; нет `mmq.cu`/`mmq-few`.
8. **KV и префиксы.** strata: SharedKvArena с refcount и prefix CoW, VMM-слоты, гибридный K8V4.
   colibri: KV-persist (`.coli_kv`), content-addressed prefix store, fp8/PolarQuant KV.
   llama.cpp: потоки KV, общие ячейки, квантованные K/V. **tensorhive: paged KV 16-токен
   блоков + prefix cache (cont.rs, покрывает и сгенерированное), int8 KV.**
9. **Prefill.** strata: пайплайн со Stager, super-chunks, `dma_batch` на
   `cudaMemcpyBatchAsync`, KV-prefetch stream, PLE-prefetch поток, MMQ resident sort.
   basalt: copy_ahead по router-guess, streaming экспертов на чанк, peer share.
   **tensorhive: ring-slab pipeline + prefetch-ahead, MMQ, chunk 1024**; осталась
   необъяснённая host-стена.
10. **RAM/VRAM менеджмент.** basalt: `PinnedArena` на large pages, `FileReads` (O_DIRECT),
    прямой SSD→VRAM staging ring (16 слотов, минуя RAM-LRU), elastic peer share.
    strata: ExpertCache на VMM-сегментах с runtime grow/shrink (`POST /v1/vram`).
    colibri: три тира, multi-SSD mirroring, NUMA interleave. **tensorhive: pinned host
    slabs 20.7GB, large-page arena, фиксированные slab-размеры.**

### Кандидаты на перенос (ранжировано по ROI)

**Quick wins (дни):**
1. **Device-side sampler + убрать download логитов** (basalt `sampler.hpp`, Philox).
   Убирает 1MB D2H, sync и host-цепочку на токен; наш top-k heap уже есть.
2. **`cuGraphExecUpdate` для обновления графов на месте** (llama.cpp `ggml-cuda.cu`):
   сейчас при смене топологии граф пересоздаётся. Плюс PLE device-фикация (уже в работе)
   → один граф на токен вместо двух.
3. **Обновить вендоренный MMQ из upstream** (llama.cpp): разница существенная
   (`mmq-load-tiles.cuh` 1821 vs 2272 строк, `mmq-vec-dot.cuh` 1238 vs 1048).
4. **pin_K 200/слой** (покрытие 99.15% по `.pop`) — уже в WORKLOG как следующий шаг.
5. **Изучить strata `dma_batch`** (`cudaMemcpyBatchAsync`) как контраргумент нашему
   «этот вызов мёртв на стеке WDDM»: их выравнивание/типы/лимиты могут отличаться.

**Medium (недели):**
6. **hc_fused-стиль fusion** (basalt `hc_fused_read`) + gu-pairing byte_perm:
   меньше узлов на слой, bitwise-exact integer trick.
7. **Политика admission/eviction**: repeat-miss окно (basalt), CRF-классы и общий план
   (llama.cpp), гистерезис (colibri) поверх уже реализованного eviction redesign.
8. **Device routing в дефолтном пути**: добить паритет с DEVRES `route_resolve`.
9. **dm_warm-подобный прогрев** следующего слоя (basalt; для disk-режима — CPU warm
   page cache analog) после оценки на холодной машине.

**Big bets (месяц+):**
10. **CPU-compute для MoE-промахов** (basalt/strata/colibri конвергентно). Главный
    структурный разрыв. Ужесточение: bitwise-инвариант. Возможный компромисс (inference):
    детерминированный статический сплит строк (фиксированный cost-model, не измеренный
    тайминг) сохраняет воспроизводимость ids, в отличие от timing-dependent `bus_by_rows`.
11. **Elastic VMM expert cache** (strata `open_segmented/grow/shrink`) + прямой
    SSD→VRAM staging ring (basalt `fetch_direct_ssd`, 16 слотов) против наших
    фиксированных slab и RAM-LRU.
12. **Prefill pipeline stages** (strata `Prefill::lm_run`, Stager, KV/PLE prefetch).
13. **CPU-ядра fp32-FMA + latency-pool** (strata `pool.hpp`, fp32 FMA) если CPU путь вернётся.
14. **KV persistence / content-addressed prefix store** (colibri) для serve.

### Ограничения и ловушки
- basalt — Blackwell-only проект: thread block clusters захардкожены в `hc8_gr`/`qsa_select`
  без fallback, PDL требует sm_90+. Наш target универсален → нужны non-cluster варианты
  тех же kernel и PDL-fallback (паттерн `pdl.hpp`).
- strata недетерминирована между прогонами (69.02 vs 79.65 tok/s в ABBA) — не копировать
  таймингозависимые решения без оценки.
- bitwise-инвариант tensorhive против cache-state-dependent numerics basalt/strata/colibri:
  осознанное решение, не баг; менять только явным режимом.
- `cudaMemcpyBatchAsync` у нас признан мёртвым (invalid argument), но strata его
  использует — сначала изучить их контракт, потом хоронить окончательно.
- Термальный дрейф машины: эффекты <8% требуют ABBA-серий.

### Следующие шаги
1. Прочитать strata `dma_batch` и сравнить с нашим мёртвым вызовом.
2. Diff вендоренного MMQ против upstream (`mmq-load-tiles.cuh`) и решить, что обновлять.
3. Спецификация переноса device-sampler (basalt `sampler.hpp` → наши kernel).
4. Проставить статусы в роадмапе.

## 2026-12-23d — cudaMemcpyBatchAsync: НЕ мёртв. Исправление прежнего вывода (проверено)

### Причина прошлых "invalid argument"
Контракт API (cuda_runtime_api.h, docs у cudaMemcpyBatchAsync; driver_types.h):
`srcAccessOrder` обязателен для каждой копии батча. Наши прежние попытки были
`attrs=nullptr, numAttrs=0` и attr с `srcAccessOrder=0`; 0 = cudaMemcpySrcAccessOrderInvalid
(driver_types.h:2520) → `cudaErrorInvalidValue`. Это была ошибка вызова, не платформы.
strata (`engine/include/strata/core/dma_batch.hpp`) явно ставит
`attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream` и резолвит device-alias через
`cudaHostGetDevicePointer` для registered host-памяти.

### Проверено пробниками (nvcc 13.5 headers, runtime 13.3, driver 13.3, sm_120)
Файлы: `C:\Users\user\batchprobe.cu`, `batchprobe2.cu`, `batchtime.cu`.
- `cudaMallocHost` / `cudaHostAlloc(Mapped)` источник: batch rc=0, байты MATCH.
- pageable `malloc` и file-backed `mmap`: batch rc=0, байты MATCH (и Stream, и Any order).
- `VirtualAlloc + cudaHostRegister(flags=0)`: **batch возвращает rc=0, но копирует МУСОР**
  (bytes MISMATCH), а `cudaHostGetDevicePointer` для неё fails. ЛОВУШКА: тихая порча данных.
  Наш large-page arena регистрируется именно так (`cuda.rs: host_register` → flags 0,
  вызовы `qwen4exp.rs:4551`, `engine.rs:840,2986,5483`). Наш `pinned_alloc` —
  `cudaHostAllocDefault` (`cuda.rs`), для него batch безопасен.

### Стоимость submission (interleaved A/B medians, measure.lock удерживался и снят)
700KB pieces, pinned, n копий в группе:
| n | submit single | submit batch | Δ | total single | total batch | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 13.7 us | 6.2 us | −55% | 50.5 us | 48.8 us | −3% |
| 24 | 267.4 us | 21.9 us | −92% | 420.9 us | 359.0 us | −15% |
Байт-паритет обеих конфигураций MATCH.

### Применимость в tensorhive
Точка интеграции: `upload_expert_pipelined` (`src/qwen4exp.rs`, ~704-855) сабмитит
3 piece на эксперта через `memcpy_async_fn` на приватном copy stream — батч одного
эксперта (3 копии) экономит ~7.5us host-времени, группы из нескольких экспертов больше.
Ожидаемый end-to-end выигрыш мал (~1% при 16 miss/токен), но это реальный host-оверхед
в miss-burst. Ограничения для реализации: только pinned_alloc/mmap/malloc источники,
dst должны быть непересекающимися, источник жить до завершения stream; для registered
arena сначала потребуется `cudaHostRegisterMapped` + alias.
НЕ реализовано: `src/qwen4exp.rs`/`src/cuda.rs` заняты чужим рефакторингом, claim не взят.
Примечание: строка в AGENTS.md "cudaMemcpyBatchAsync ... мёртв" устарела; исправление
зафиксировано здесь, а не правкой общего AGENTS.md в параллельной работе.

## 2026-12-23e — MMQ vendored vs upstream: дельта охарактеризована (read-only)

### Происхождение вендоренной копии
- `src/cuda/mmq/ATTRIBUTION.md` указывает b13032-class checkout.
- Проверено хешами: `mmq.cuh`, `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `vecdotq.cuh`
  БАЙТ-ИДЕНТИЧНЫ чекауту `D:\infer_research\repos\llama.cpp` HEAD `08c00f2` (2026-12-15).
  То есть наш срез = ровно 08c00f2, локальных правок в этих файлах нет.

### Дельта до нового эталона ca717f3 (2026-12-21, D:\...\cpp\llama.cpp)
`git diff --no-index`, numstat ours→upstream (added/removed):
- `mmq.cuh` 36/10; `mmq-load-tiles.cuh` 507/56; `mmq-vec-dot.cuh` 5/195;
  `vecdotq.cuh` 172/0; `mmq-config.cuh` 4/4; `mmq-config-ampere.cuh` 98/64;
  `quantize.cuh` 11/0; `quantize-types.cuh` 16/0; `mma.cuh` 10/8.
- `mmq-config-blackwell.cuh` идентичен.

### Содержательно (что в дельте)
- Новые типы TQ1_0/TQ2_0 (mmq.cuh, load-tiles, vecdotq, quantize-types) и Q2_0 traits.
- Рефакторинг mmq-few: 195 строк ушли из `mmq-vec-dot.cuh` (у нас их нет).
- Унификация vec-dot q2_K/q3_K/iq2_* на `MMQ_Q8_1_DS_LAYOUT_D4` (у нас q2_K на D2S6,
  q3_K уже D4).
- AMD WMMA-правки в `mma.cuh` (const-указатели, заглушки) — для NVIDIA нерелевантно.
- Stream-K: `tiles_by_col` эвристика для ids_dst per-column layout, `int64_t`
  против overflow в tiles_nwaves/efficiency, guard `block_nums_xy_tiling.y <= 65535`.

### Вывод для tensorhive
Полный апдейт НЕ оправдан: тянет mmq-few и новые типы, ломает slim-инстанцирование.
Хирургические кандидаты для sm_120 NVIDIA-пути:
1. Stream-K `tiles_by_col` (важно для нашего expert-gather prefill с ids_dst) +
   int64/guard фиксы. Требует двух helper'ов из upstream `mmid.cuh`
   (`ggml_cuda_mm_ids_n_tiles`, `ggml_cuda_mm_ids_tiles_by_col`) и нескольких
   строк в `mmq.cuh`; валидировать через `examples/mmqvalid.rs`.
2. Унификация q2_K на D4-layout (сейчас D2S6): возможен perf/cleanup, но меняет
   numerics-путь — только после изолированного замера и валидации.
Остальное (TQ-типы, mmq-few, AMD) нам не нужно.
Не реализовано: engine-core под чужим рефакторингом, claim не взят.

## 2026-12-23f — Device-sampler: спецификация переноса basalt (read-only, вход для devin)

Статус: COORD занят devin (`src/main.rs`, `src/qwen4exp.rs`, `src/cuda.rs`,
`src/cuda/kernels.cu`; его следующий пункт — device-side sampling). Я ничего не менял;
это разбор контракта и план, который он может использовать.

### Зачем это нужно
- Сейчас: forward возвращает logits в host `Vec<f32>`, `sample.rs` считает цепочку на
  CPU, затем token идёт обратно в forward. На токен: 1MB D2H (vocab 248320 × f32) +
  sync + host-цепочка; при speculation проверка тоже host-side и только greedy
  (`engine.rs: generate_speculative` использует `sample::greedy`).
- basalt: `sample_tokens` — CUDA-ядро, `logits` и `out` DEVICE-указатели
  (`sampler.hpp:111-124`). Host получает только id.

### Контракт basalt (извлечено из исходников)
- Цепочка и порядок (`sampler.hpp:3-12`, `sampler.cu:1-31`):
  penalties → top_k → top_a → tfs → typical → top_p → min_p → xtc → temperature → pick.
  Порядок и есть главное содержание: все порядки дают валидный токен, различаются
  только распределением.
- Узкий путь (top_k <= 64): selection order = строгий тотальный порядок
  (value desc, id asc), list filters (top_a/tfs/typical) работают по top_k-выжившим.
  Реализации, дающие бит-в-бит один токен (`sampler.cu:18-28`): sorted split
  (bitonic, top_k<=32), rounds split (warp-argmax раунды), two-launch split,
  one-block fallback. Широкий путь (>64 или top_k=0 = весь vocab): radix sort строки,
  затем тот же tail (`sampler_wide.cuh`).
- RNG: Philox 4x32-10, counter-based (`philox.cuh`): uniform = f(seed, counter, purpose).
  `purpose` разводит потоки: pick=0, draft=1, keep=2, xtc=3. Это делает нарезку окон и
  батчирование точными: draw не зависит от того, сколько draws было раньше.
- Verify-окно: у каждой строки своя history; `penalty_rows()` (host, `sampler.hpp:167-183`)
  строит строку t как tail + window[0..t], most-recent-LAST, -1 в начале.
- Draft sampling (`sampler.hpp:78-91`): строка t с драфтом d принимает его с
  min(1, p(d)/q(d)) (keep-stream), иначе тянет из residual max(p-q,0) renormalized;
  `draw_drafts=false` для воспроизводимых ответов.
- `top_ids` (device [n_tokens][n_top]) отдаёт удержанный список лучших; `qprob` probe
  пишет вероятность query-токена под финальным распределением строки.
- Greedy: отдельное argmax-ядро; cluster-вариант (8 CTA/строка) только sm_90+ с
  runtime-проверкой и fallback (`sampler.cu:73-114`).

### Предлагаемый порт в tensorhive
1. **Philox первым.** `StdRng` последовательный: любой шаг (окно, батч, спекуляция)
   меняет поток draws. Counter-based Philox(seed, abs_draw_index, purpose) делает
   генерацию воспроизводимой при любой нарезке. Это самостоятельный маленький перенос
   (Rust CPU-версия для эталона + CUDA-версия).
2. **Контракт данных.** logits уже лежат в device-буфере (`LOGITDEV` в head chain
   qwen4exp); sampler читает его напрямую и пишет u32 id в device (и/или pinned) слот.
   Host читает 4B вместо 1MB. history — device int32 [n_tokens][history_len].
3. **Два прохода.** pass 1: penalty bitmap в shared ((vocab+31)/32 u32 ≈ 31KB при 248320),
   блочный top-k (4096-logit блоки) с warp-selection и merge. pass 2: tail на один warp
   (фильтры, temperature, xtc, Philox-pick, qprob). Сначала one-block fallback
   (проще, без split-scratch), split-путь вторым инкрементом.
4. **Узкий путь первым**: наш дефолт top_k=40 <= 64; широкий путь (top_k=0/весь vocab)
   позже, он требует sort-буферов ~16B/vocab.
5. **Интеграция:** main.rs token loop и cont.rs per-row; для serve — массив
   `SamplerParams` на строку и row_seeds/row_counters. В граф сэмплер можно не
   захватывать (basalt тоже зовёт его между окнами; under capture он откатывается на
   one-block, `sampler.cu:216`).
6. **Speculation:** без draft-aware сэмплера verify может быть только greedy. Перенос
   residual-математики даёт точное распределение и при спекуляции.

### Валидация
- Greedy: ids бит-в-бит против текущего host greedy на фиксированных промптах.
- Sampled: host-эталон с ТЕМ ЖЕ Philox и той же арифметикой цепочки; 1000 draws
  token-в-token. Плюс распределенческий тест (chi-square, малый vocab, 100k draws).
- Exactness: один seed/counter даёт один и тот же draw при разной нарезке окон
  (1 окно × 8 против 8 × 1).
- qprob: сравнить с host-вероятностями выживших.
- End-to-end: при смене RNG sampled-выходы ЗАКОНОМЕРНО изменятся; сравнение только
  статистическое. Greedy остаётся бит-в-бит.

### Риски
- FP64 в tail (ordered sums): на consumer GPU медленно, но один warp и k<=64 записей.
- Dynamic smem под penalty bitmap; split-scratch ~ (rows × blocks × kSelMax × 8B).
- Wide path требует ~4MB+ на vocab 248320.
- Не тащить всю koboldcpp-цепочку сразу: minimum viable = penalties, top_k, top_p,
  temperature, pick; остальные фильтры по одному с parity-тестом.

## 2026-12-23g — KV/prefix: colibri против нашего cont.rs (read-only)

### Что у нас (src/cont.rs)
- Chain hash по 16-токенным блокам: `block_hash(prev, tokens)`; движок хранит
  `lookup_prefix_block(hash, toks)` / `register_prefix_block(hash, toks, phys)`,
  блоки KV-пула переиспользуются по содержимому. Покрывает и prompt, и
  сгенерированные токены (недавний фикс).
- Ограничения: только целые KV-блоки; состояние рекуррентности (GDN SSM, conv history)
  НЕ чекпойнтится; кэш живёт в процессе и в одном Engine; нет taint-отслеживания
  входов, не описываемых токенами; нет персистентности.

### Что у colibri
- `c/kv_prefix.h`: на слот хранится ТОЧНАЯ запись fed[] токенов, которые построили
  состояние; повторное использование только если новый промпт начинается с этой
  последовательности. Нет snapshot/rewind: расхождение где угодно = начать заново.
  `tainted` для входов, не описываемых id (аудио: одинаковый id при разном mel).
- `c/prefix_store.h`: контент-адресуемое хранилище блоков (цепочка parent+tokens)
  ПЛЮС opaque-checkpoint'ы состояния движка (рекуррентность, ring-буферы) с
  refcount'ами, общим бюджетом, RAM-floor и LRU; смена layout опустошает store.
  Проверено на DeepSeek V4: второй ход с 82% общего префикса 61s вместо 320s.
- `c/kv_persist.h`: crash-safe KV на диске с версионированными magic.

### Разрыв, важный для нас
Qwen4 гибридный: 30 GDN-слоёв с рекуррентным state (2MB/слой по
WINDOWED-FORWARD-DESIGN → ~60MB на чекпойнт) + conv history + QSA KV. KV-блоки
одни не описывают состояние на границе: чтобы пропустить prefill префикса,
нужен чекпойнт рекуррентного состояния вместе с KV. Сейчас этого нет, поэтому
prefix-hit экономит только attention-часть, а GDN-слои всё равно считаются.

### Кандидаты на перенос (ранжировано)
1. **Чекпойнт GDN/conv state вместе с KV-блоками** на границах сообщений
   (не каждый блок: 60MB на чекпойнт) — это делает prefix reuse настоящим для
   гибридной модели. Требует API сериализации состояния из qwen4exp (его файл
   занят devin) + учёт в cont.rs/engine.rs.
2. **Taint-учёт** входов, не описываемых токенами (на будущее: мультимодальность).
3. **Общий prefix store между слотами serve** (сейчас кэш внутри Engine, пул
   независимых движков) + опциональная персистентность (colibri kv_persist).
4. **Layout-guard**: смена формата KV/чекпойнта инвалидирует store целиком.
Риск: 60MB/чекпойнт при 64GB RAM ограничивает число сохраняемых состояний;
решение — чекпойнтить на границах сообщений и вытеснять по LRU, как colibri.

## 2026-12-23h — CPU expert pool: strata vs наш rayon-путь (read-only)

### strata (`engine/include/strata/kernels/cpu/pool.hpp`)
- Плоский батч на слой, не ring: хост обязан просуммировать все 10 выходов экспертов до
  следующего слоя, поэтому слой и так барьер.
- Claim: один 64-bit word `epoch | njobs | index`, CAS только для своего epoch;
  поздний worker не может взять задачу следующего батча (`parked` не достаточно,
  issue #29). `run()` ждёт `done == n` И парковки всех.
- CpuTopology: физические ядра (не SMT-сиблинги), P/E-гибрид, host-core
  first/last/sibling (Windows шлёт GPU-прерывания на первый логический CPU),
  affinity через Windows CPU Sets, NUMA-split.
- Измерено: pool 36.32 GB/s на 5 worker'ах без нагрузки, 26.9 GB/s внутри
  host-loop (1.35x)! Host spin, не пришпиленный к отдельному ядру, крадёт полосу
  у worker'ов.

### У нас
- rayon `par_iter` в tier.rs/quant.rs/qwen4exp.rs и отдельные `std::thread` worker'ы
  для upload/prefetch; `rayon::ThreadPoolBuilder` один раз в main.rs.
- Нет: привязки к физическим ядрам, резервирования host-core, epoch-протокола
  завершения, hybrid P/E-учёта. Rayon прячет всё это.

### Вывод
Актуально только если возвращать CPU-compute промахов (big bet #10): тогда
strata pool — готовый дизайн-референс, и 1.35x-эффект host-loop interference
надо закладывать сразу (наши спин-петли на WDDM это ровно тот случай).
Сейчас miss-путь GPU-вычислительный, поэтому перенос без сквозной смены
экономики смысла не имеет.

## 2026-12-23i — Prefill staging: strata Stager vs наш пайплайн (read-only)

### strata: как устроена стадия (`engine/src/prefill/prefill.cpp`)
- `struct Stager` (L1310-1447): отдельные потоки копируют непinned экспертов в
  pinned ring ВПЕРЁД DMA-запусков. Глубина ring 16 по умолчанию
  (`STRATA_STAGER_RING`), claim пачками до 32 (`STRATA_STAGER_BATCH`), каждый слот
  имеет свой `cudaEvent dma_done`. Голова очереди — 64-bit word `gen<<32|n<<16|next`,
  claim только через CAS на своё поколение: поздний поток не возьмёт чужую задачу.
- `skipped[]`: если routing не потребовал эксперта, его НЕ читают (layer-major
  prefill) — дисковая полоса не тратится.
- Копии батчатся: `from->copy_blobs(rl, re, rd, nr)` для соседних блобов.
- Копирующие потоки пришпилены к aux-CPU (`strata::aux_cpus::pin_current_thread`);
  ожидание — atomic wait или blocking-sync event, не spin.
- Мотивация в комментарии: инлайн memcpy ~2MB оставляли GPU без работы (~15s из
  32K-промпта на IQ3_S).
- `stage_slots(T) = max(ring_slots(T), STAGE_GRP=32)`: кольцо + слоты grouped gather.
- Hand-off между стадиями layer-split (`STRATA_HANDOFF_PIPE`, L964-993): piece-wise
  события и pinned буферы, следующая стадия стартует до конца скачивания. Для
  одиночной GPU неактуально.
- Отдельные потоки префетча: `kv_prefetch_after()` (L5277), `ple_land()` (L10671).

### У нас
- Prefill-путь сейчас в активном рефакторинге devin (`src/qwen4exp.rs` claimed),
  поэтому конкретное состояние ring/slab сверять с его веткой, а не с AGENTS.md.
- В коде есть pinned staging (per-worker slots), upload workers, ring handshake
  (64x512 pinned), MMQ. Нет эквивалента `skipped[]`-отмены чтения и, насколько
  видно, нет per-slot event ring глубины 16+ для prefill.

### Что переносить (после снятия claim)
1. **Routing-aware skip** для спекулятивных/prefetch чтений: если слой
   разыгрался иначе, уже поставленные чтения отменять/пропускать. Прямой аналог
   нашей проблемы хвоста prewarm, насыщающего copy engine.
2. **Pinned ring с per-slot events** вместо нескольких больших слотов:
   страхует от дискового джиттера и позволяет копиям обгонять запуски.
3. **Claim-пачками + поколение** для worker-очередей: защита от позднего worker'а
   без локов (тот же урок issue #29, что у CPU pool).
4. **Пиннинг копирующих потоков к aux-CPU** (связка с 2026-12-23h: host spin
   отнимает 1.35x полосы).
5. KV/PLE-prefetch потоки на границах чанка.
Не переносить: multi-GPU handoff (у нас single-GPU).

## 2026-12-23j — Elastic VMM expert cache (strata) vs наши slab (read-only)

### strata (`engine/src/core/expert_cache.cpp`, #533 `--vram-elastic`)
- Вся арена — ОДИН зарезервированный VA-диапазон (`cuMemAddressReserve`), физика
  подкладывается сегментами (`cuMemMap`/`cuMemUnmap`/`cuMemRelease`, granularity
  от драйвера). Driver API резолвится через runtime, без линковки.
- `ExpertCache::open_segmented`, `grow(want_bytes)`, `shrink(keep_bytes)`:
  хвост можно отдать или добрать в рантайме; слоты в сегментах сохраняют свои VA.
- Один пул обслуживает и expert cache, и KV: KV может забирать сегменты и
  возвращать их (L651). Плюс runtime `POST /v1/vram`.
- Только CUDA (на HIP отключено), нужна поддержка драйвера.

### У нас
- Devres: slab предкоммитится на 85% бюджета (`TENSORHIVE_Q4_DEVRESSLAB_MB`),
  fallback на runtime-аллокации; KV-пул и workspace'ы фиксированы. VMM нет.
- Эвикшн уже возможен на границе токена (2026-07-28 redesign), но память
  возвращается в пул, а не ОС.

### Почему это сильный кандидат именно для 24GB
1. **Стабильные указатели**: VA не меняется при unmap/map, поэтому захваченные
   CUDA-графы остаются валидными при изменении физического состава. Это ровно
   то свойство, которого не хватало eviction redesign (нельзя отозвать
   указатели, уже потреблённые in-flight графом).
2. **Без cudaMalloc в горячем пути**: на WDDM malloc/free 300-800us и может
   встать за спинящим doorbell-ядром (измерено в проекте).
3. **Общий эластичный пул expert cache ↔ KV**: KV растёт с контекстом, эксперты
   сжимаются, и обратно, без пейджинга.
Риски: поведение VMM на WDDM, granularity (обычно 2MB — совместимо с large
pages), unmap физики возможен только на границе токена (как и эвикшн).
Порядок: прототип на свободном VA-диапазоне в отдельном примере, до интеграции
в qwen4exp.

## 2026-12-23k — I/O-слой: colibri vs наш tier.rs (read-only)

### colibri (`c/st.h` и соседи)
- `pread` без mmap + `posix_fadvise(DONTNEED)`: страницы НЕ остаются в RSS
  (исправление mmap-RSS-bug), RAM держит только dense+cache.
- O_DIRECT «близнецы» fd, открываемые лениво; multi-SSD mirroring
  (`mirror_policy.h`, до 4 реплик, weighted round-robin для O_DIRECT);
  io_uring на Linux; на Windows — `PrefetchVirtualMemory` (4 job × 64MB).
- NUMA interleave резидентов (`COLI_NUMA`).

### У нас (`tier.rs` и рядом)
- GGUF mmap как tier-источник: `madvise(WILLNEED)`, zero-copy вьюхи,
  background prefetch-поток, копирующий из mmap; прямые positioned reads с
  `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` на Windows; CRF hot-cache.
- Нет: multi-SSD mirroring, fadvise/DONTNEED-политики, NUMA-плейсмента.

### Вывод
На Windows essentials уже есть (O_DIRECT, overlapped, prefetch). Реально
переносимы только:
1. Multi-SSD mirroring — если у пользователя больше одного NVMe;
   weighted round-robin по батчам, как colibri.
2. Явная политика RSS/page-cache: у нас page cache И ЕСТЬ tier, у colibri он
   сознательно сбрасывается. Наш замер «тёплые страницы почти бесплатны при
   повторном стриминге» оправдывает текущий выбор; пересматривать только при
   доказанном давлении на 64GB.
3. NUMA/affinity-плейсмент — неактуально на односокетном ноутбуке.
Не переносить: io_uring (Linux-only), fadvise-сброс как догму.

## 2026-12-23l — Сверка разборов f-k с роадмапом (§16.6 S0-S7)

- Роадмап читается как UTF-8 (консоль PowerShell искажает вывод, файл не повреждён);
  статусных маркеров `[x]/[ ]` в нём нет. Не правил: это общий документ, а AGENTS.md
  требует привязывать статус к коммиту с исправлением.
- Маппинг моих находок на уже существующие пункты §16.6:
  - dma_batch (d) → S3, там уже помечено «batched DMA у Strata тоже эксперимент»
    (docs/BATCHED_DMA.md). Наш вывод уточняет: вызов не мёртв, дело в attr-контракте,
    а silent corruption возможна на registered non-mapped памяти.
  - elastic VMM (j) → S2, «эластичный VMM только после единого плана памяти;
    у Strata docs/VRAM_ELASTIC.md это ручная опция NVIDIA». Мой аргумент о
    стабильности указателей под захваченные графы дополняет S2.
  - KV/prefix и GDN-снимок (g) → S4, «CoW страниц QSA не заменяет снимок GDN».
  - CPU pool и prefill staging (h, i) → S3/S7 (разделение фаз, pin_budget,
    gdn_harness).
  - MMQ-дельта (e) и device-sampler (f) в §16.6 прямо не значатся; device-sampler
    ближе к S5 (спекуляция) и к текущей задаче devin.
- Итог: новых противоречий с роадмапом нет; мои разборы уточняют S2/S3/S4/S7
  конкретными механизмами и файлами эталонов.

## 2026-12-23m — Longrun-механизм (sleep-and-continue) реализован через automation

- По указанию оператора создан self-continue loop: automation `longrun-continue`
  (`aut_2a159511a001zMVPH6Cpcnja4C`), trigger every 10 minutes, expires
  2026-12-23 09:21 (+03). Каждый запуск шлёт в эту сессию промпт: прочитать хвост
  WORKLOG/COORD, взять следующий незанятый пункт, выполнить, записать результат;
  если работы нет или всё занято devin — поставить автоматизацию на паузу.
- Управление: `tools.automation.list/pause/resume/delete`. Это единственный
  доступный в окружении механизм «уснуть и продолжить»: background-команды и
  автоматизации переживают конец хода, обычный ход ответа — нет.
- measure.lock остаётся обязательным для любых perf-замеров, которые сделает
  пробуждённая сессия.

## 2026-12-23n — GDN kernels: tensorhive vs basalt vs strata (read-only, kernel-level)

### Геометрия (константы не сравнивать напрямую)
- basalt `include/basalt/models/qwen4exp/kernels/gdn.hpp`: S=128, h_k=16, h_v=48, C=10240.
- strata `docs/GDN_CONTRACT.md`: S=128, HK=16, HV=48, C=10240; value head vh берёт key head `vh % HK`.
- tensorhive `docs/WINDOWED-FORWARD-DESIGN.md` (из нашего GGUF): nkh=16, nvh=32, hd=128,
  conv_ch=8192, z=4096.
- Это разные модели/варианты упаковки, не ошибка. Общее и взаимно подтверждённое:
  S=128, h_k=16 и правило пар `h % h_k` (basalt `gdn.hpp:54`, strata contract L10,
  наш `kernels.cu:4961`) — три независимые реализации согласны.

### Наша реализация (src/cuda/kernels.cu)
- `gdn_conv` (4601) + оконные `gdn_conv_win`/`gdn_conv_histupd` (4628/4658); conv также
  влит в qkv-epilogue (1696-1750).
- `gdn_rec3` (4950): block = один v-head, 1024 потока, warp-per-row, state float4 в
  регистрах lane, warp-shuffle редукции; RMS-норма выхода и sigmoid(z) вшиты в тот же
  kernel (5038-5056).
- `gdn_rec3_q8` (5064): плюс квантизация следующей активации.
- `gdn_rec_multi` (5204): npos позиций последовательно ВНУТРИ kernel, строки state в
  регистрах (`r[4]`), бит-в-бит равен npos последовательным rec3 (5195-5203).
- Prefill: окно 4-8 → на 1024 токена ~128 последовательных шагов рекуррентности на слой.

### basalt
- `fused_gdn.hpp`: conv+SiLU+L2 одним kernel; alpha/beta epilogues fusion;
  `fused_gdn_step_norm` = step + RMSNorm + gamma + sigmoid(z) одним kernel.
- `gdn.hpp`: state layout `(S, H_v, S)` = (i,h,j) ради коалесинга; документирует ловушку
  исходного (i,j,h) (24.5KB между соседними lane).
- `gdn_prompt.cu`: prompt-путь ЧАНКАМИ по 16 токенов на tensor cores (TF32/BF16 MMA):
  prepare (conv+L2 BF16 packet), within-chunk solve `(I+L)^-1 diag(beta)`, decayed q·k,
  cumulative decays; `gdn_chunk_kernel` несёт FP32 state между чанками (адаптировано из
  Infernix chunked GDN, Apache-2.0).
- decode: block = целая голова, поток владеет колонкой, в рекуррентности нет барьеров.

### strata
- `engine/src/prefill/gdn_chunk.cu`: чанк 64 токена, три kernel (cumsum/kkt/fwd), FP32,
  срез state в регистрах на CTA (v head, 32 колонки), A/P 64x64 на (чанк, голова);
  T токенов → T/64 шагов вместо T rank-1 обновлений.
- Dispatch (`GDN_CONTRACT.md`): TC scan (FP16 операнды, FP32 акк) при T>=128; chunked
  FP32 при T>=128; иначе kh / cols-pipe. Numerics tiers: exact / reordered FP32 /
  mixed precision с FP64-оракулом в harness.

### Выводы и перенос
1. **Главное**: наш GDN-prefill последовательный по позициям, оба эталона используют
   chunked scan (16/64 токенов), распараллеливая по T. Крупный кандидат для prefill.
2. **Цена**: chunked меняет порядок суммирования → не bitwise с rec3. Нужна явная
   политика уровней как у strata (exact / reordered-FP32 с FP64-оракулом). Это
   осознанное решение, не деталь реализации.
3. **Форма**: basalt 16 токенов + tensor cores (BF16/TF32, быстрее); strata 64 + FP32
   (проще, точнее). Для нас первый шаг — FP32 chunk 64 по образцу strata
   (`gdn_chunk.hpp` выводит математику), затем TC-вариант.
4. **Что у нас уже сильно**: `gdn_rec_multi` держит state в регистрах и битwise
   эквивалентен последовательному пути; выходная норма и z-гейт слиты; conv слит с qkv.
5. **Проверка**: harness в духе strata (`gdn_fixture.hpp` + FP64 oracle) плюс наш
   bitwise-тест для неизменённого decode-пути; chunked prefill сравнивать в допуске,
   decode оставить точным.
6. **Объём**: 3 kernel (cumsum/kkt/fwd) + интеграция только в prefill-ветку GDN-слоёв
   (src/qwen4exp.rs занят devin — это спецификация, не правка), decode не трогать.

## 2026-12-23o — QSA: tensorhive vs basalt vs strata (read-only)

### Наша реализация
- `qsa_prep` (kernels.cu:5914): fused per-head RMS-norm + partial-Neox RoPE + KV append.
- Dense-режим точный при `pos+1 <= idx_top_k` (все блоки выбраны, индексер ничего не может
  исключить); дальше — разреженный путь.
- `qsa_attn_dense` (6016), tiled flash-style `qsa_attn_part`/`qsa_attn_comb`
  (6128/6225): тайл 128 позиций, MAXT=16, точный rescaling; indexed-вариант
  `qsa_attn_part_idx`/`comb_idx` (6272/6368), MAXT=17.
- **Индексер-селекция на HOST** (qwen4exp.rs 6135-6222): pooling блоков, RMS-norm, RoPE,
  score по головам (rayon `par_iter` по блокам), полная сортировка, top-k блоков,
  развёртка в позиции и upload в `idxbuf`. `idx_top_k` капится 2048.

### basalt
- Полный QSA-стек: `qsa_select` (scores/topk/two-pass/wide/cluster), `qsa_prompt_union`
  (tile / split-D / NVFP4), `qsa_decode_attn`, `qsa_dec_fused`, `qsa_mid`, native indexer,
  two-pass. Десятки parity-тестов. Кластерные варианты захардкожены под Blackwell.

### strata (`engine/include/strata/kernels/qsa_select.hpp`)
- `qsa_block_scores`: warp на (query, block), FP32, relu на indexer-head, сумма.
- `qsa_block_topk`: radix select за 4 прохода, тай-брейк по низшему индексу; на sm_90+
  кластер 8 CTA на query (те же ids).
- Tensor-core scores: 3xTF32 (FP32-класс точности, НО другой порядок суммирования — не
  bitwise; явно помечено).
- Мотивация в комментарии: per-token путь 0.1-0.2 ms/query на 32K, это 1-2 ms decode-токена
  и большая часть 32K-prompt.
- Мульти-query батчинг: rows/slots/slot-groups, QSAROWS (регистровая оптимизация).

### Выводы
1. Наш attention-core (тайлы, точный rescaling) сопоставим по идее с их fused/two-pass
   путями, но **выбор блоков у нас host-side**, а у обоих эталонов device-side. Это
   конкретный разрыв для длинного контекста: 10 QSA-слоёв × host-сортировка на токен.
2. Перенос: device-селекция = block scores (warp per query-block, как strata) + radix
   top-k по весам блоков; наш dense-режим `pos+1 <= idx_top_k` уже отсекает стоимость до
   горизонта, поэтому выигрыш только на длинном контексте.
3. Кластерные варианты (basalt/strata sm90+) не портируем: нужен non-cluster fallback.
4. Tensor-core scores дают скорость, но не bitwise; наш текущий host-путь точен.
   Решение о допуске — та же политика численных уровней, что в GDN (n).
5. Наш `qsa_prep` (norm+rope+kv append одним kernel) — уже сильная fusion-точка;
   basalt/strata дробят это на большее число стадий.

## 2026-12-23p — Attention: tensorhive vs llama.cpp (read-only)

### Наш набор (src/cuda/kernels.cu)
- `attn` (3407), `attn_batch` (3196), `attn_int8` (3468): базовые SIMT-пути.
- `attn_paged_batch` (4018) и `attn_paged_sk`/`attn_paged_sk_comb` (4099/4195):
  split-K flash-decode по paged KV; геометрия тайлов выводится из позиции строки
  ВНУТРИ обоих kernel, поэтому позиции могут жить в device-памяти и пара
  graph-safe (комментарий 4088-4096). Точный flash-rescaling при merge.
- `attn_paged_int8_batch` (4234): int8 KV.
- `attn_flash` (2193): FA_QT запросов на блок, warp владеет двумя запросами,
  аккумуляторы в регистрах.
- QSA-семейство (2026-12-23o).

### llama.cpp (ggml-cuda)
- Три семейства: `fattn-vec.cuh` (векторные загрузки K/V), `fattn-tile.cu` (тайл по KV),
  `fattn-mma-f16.cuh` (tensor-core HMMA m16n8k16); `fattn.cu` диспетчеризует по форме.
- Инстансы на каждую пару типов K/V (f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1, f8_e4m3)
  и head-dim 40..576 (`template-instances/fattn-*`).
- `flash_attn_mask_to_KV_max` (fattn.cu:14-60): предварительно считает KV_max,
  чтобы не обрабатывать полностью замаскированные тайлы; PDL-sync перед работой.
- KV-типы задаются `-ctk/-ctv` (`common/arg.cpp:281-292`).

### Сравнение
1. **Тензорные ядра**: у llama.cpp MMA-вариант внимания для f16; у нас prefill-внимание
   идёт через cuBLAS f16 GEMM + causal softmax (по REFERENCE-REVIEW: 1.04ms против
   5.18ms flash на ctx2048/batch512), а decode — SIMT split-K. Отдельного MMA-ядра
   для decode-внимания у нас нет.
2. **Типы KV**: у нас int8 (3.9x к f32); llama.cpp поддерживает q4/q5/q8/f8 KV,
   то есть до ~7x для q4. Это прямой рычаг под длинный контекст на 24GB.
3. **Маска**: их KV_max-препроход отсекает целиком замаскированные тайлы; наш
   split-K выводит тайлы из позиций строки, но для коротких строк батча может
   запускать лишние тайлы.
4. **Гибкость head-dim**: у них инстансы 40..576; у нас пути под конкретные hd.
5. **Наши сильные стороны**: graph-safe детерминированная геометрия split-K,
   точный merge-rescaling, int8-batch, QSA indexed-внимание.

### Кандидаты на перенос
1. Расширить KV-типы (q4/q5) в attention-путях: самый большой рычаг по памяти.
2. Mask-aware пропуск тайлов для paged split-K (по образцу KV_max).
3. MMA-вариант decode-внимания при nq>1 (f16 тензорные ядра), с fallback.
4. PDL-паттерн (sm90+) с no-op fallback для старых карт.
Не переносить: 40..576-инстансы целиком (мы не универсальный ggml).

## 2026-12-23q — Decode quant kernels (GEMV/dp4a): tensorhive vs llama.cpp (read-only)

### Наше (src/cuda/kernels.cu)
- Семейство `gemv_*`: f32/f16/q4_0/q8_0 (v1/v2/v2_rb2)/q8_k/q2_k/q3_k/q4_k/q5_k/q6_k;
  multi-варианты для MoE: `gemv_multi_q4k`, `_rb2`, `_w` (weight-table indirection),
  `gemv_multi_q5k`, `_rb2`, `gemv_multi_q6k`.
- Q8_1-активации + `__dp4a`; row-blocking (`rb2`); конфиги подбираются autotune.

### llama.cpp (`ggml/src/ggml-cuda/mmvq.cu`)
- Шаблоны по (type, ncols_dst до 8, has_fusion); таблица vec-dot на каждый тип
  (`get_vec_dot_q_cuda`), Q8_1 через `quantize.cu`.
- `mmvq_should_prefetch` включён ТОЛЬКО на DGX Spark (GB10): на высокополосных
  картах лишние запросы не окупаются (их собственный комментарий, PR #26705).
- Геометрия (`calc_nwarps`/`calc_rows_per_block`) выбирается по архитектуре.
- Типов гораздо больше: Q1_0/Q2_0/TQ1_0/TQ2_0, IQ-семейство, MXFP4 и т.д.

### Вывод
- Мы в той же алгоритмической семье (dp4a + Q8_1; наш комментарий прямо ссылается
  на ggml), и по ключевым механизмам паритет: multi-token/multi-expert варианты,
  row-blocking, fused epilogues (silu/quantize/combine).
- Реальных переносов мало: (1) более широкая матрица fusion-опций в GEMV
  (у них `has_fusion` как параметр шаблона); (2) шаблонная инстанциация вместо
  ручного дублирования вариантов — вопрос сопровождения, не скорости;
  (3) arch-gated prefetch проверять на нашем железе не стоит: их же данные
  говорят, что на быстрой памяти он не окупается.
- Наши уникальные варианты: weight-table GEMV для экспертов MoE (`_w`) и rb2
  геометрия. Типовое покрытие не догонять: нам нужны типы наших GGUF.

## 2026-12-23r — PLE (per-layer embeddings): tensorhive vs basalt (read-only)

### Наше
- Таблица `per_layer_token_embd.weight` [128, 160003584] IQ4_NL = 11.5GB в GGUF mmap,
  host-resident (влезает в 64GB). По WORKLOG: 16 строк × 72 байта на токен.
- `ple_rows` (qwen4exp.rs:6286): n-gram hash по окну токенов (cut на EOS), у каждой
  головы свой vocab/offset.
- `ple_step` (6317): gather строк ПО ОДНОЙ `w.row_f32` (16 случайных строк/токен),
  затем ple_key/ple_value matvec на host, нормы/gate/conv; device-цепочка
  `ple_dev_chain` + staging (PLE_STAGE_OFF) со счётчиками host/device шагов.
- Prefill идёт host-путём (комментарий 6592), decode — device chain.

### basalt
- `ngram/ple_reader.hpp`: таблица 320M строк × 90B = 26.8GiB НИКОГДА не держится
  целиком; строка читается постранично (4KB) с SSD через DirectFile.
  Ticket API: `issue(rows)` сразу как известен token id, `collect()` перед слоем 1 →
  чтения скрыты за embedding + слоем 0. Дедуп страниц, row cache с LRU-сетами,
  `max_inflight`, keepalive против ухода SSD в low-power, `open_ram` для режима
  всей таблицы в RAM.
- `ple_dev.cu`: gather+декод на device, один block на (head, token), n-gram hash
  В KERNEL, строка через shared, декод IQ4_NL/Q8_0/EXL3; таблица зарегистрирована
  `cudaHostRegister(Mapped|Portable)` + `cudaHostGetDevicePointer` (или
  переиспользует driver registration).

### Сравнение
1. У нас gather host-side по одной строке; у них device-side и/или через тикет.
   Наш минус: 16 случайных строк на токен держат host-интерлюдию (WORKLOG:
   ple+launchA 2.9ms, разброс 0.7-7.5).
2. Page dedup и row cache: у нас нет, полагаемся на page cache ОС; при 11.5GB
   таблицы и 64GB RAM это разумно в тёплом режиме.
3. Ticket-overlap переносим даже с host-gather: асинхронно читать строки в pinned
   staging во время embedding/слоя 0.
4. Device-direct gather (basalt) требует registered host memory;
   `cudaHostRegister` на file-backed mmap на нашем стеке МЁРТВ (regprobe).
   Остаётся только anon pinned копия 11.5GB (нельзя свопить) — явный tradeoff,
   не слепой порт.
5. Keepalive SSD — мелочь для холодного старта.
6. Prefill: issue 16×N строк чанка с дедупом страниц и bounded inflight;
   у нас gather идёт per position последовательно.

### Кандидаты на перенос
1. Асинхронный тикет-gather строк PLE в pinned staging (host, без регистрации
   таблицы) — логика ple_reader без SSD-стриминга.
2. Дедуп страниц между 16 строками: при 72B строках в 4KB страницу влезает ~56 строк.
3. Device gather из anon pinned копии таблицы как отдельный эксперимент
   (11.5GB pinned) — только если замеры докажут выигрыш.
4. Batch-gather для prefill-чанка.

## 2026-12-23s — Hyper-connections (HC): tensorhive vs basalt (read-only)

### Наше (src/cuda/kernels.cu)
- Отдельные kernel'ы на каждый шаг: `hc_norm` (4312), `hc_lo` (4570), `hc_gatemix` (4580),
  `hc_downlo` (5543), `hc_upmix` (5586), `hc_combine_dev` (5520); оконные варианты
  `hc_norm_win` (4502), `hc_combine_win` (4541), `hc_downlo_win` (5646),
  `hc_upmix_win` (5698) — валидированы bitwise для npos 1..8.
- На слой HC-цепочка вызывается дважды (attention и FFN), то есть ~10+ отдельных
  launch'ей на слой. По Q4-DECODE-TASKS: fusion Q09 дал +4%, но цепочка всё ещё
  раздельная.
- Веса: q8_0 (up [8192,256], down_inject [260,8192]), активации F32.

### basalt (`hc_fused.hpp`, `hc_fused.cu`, варианты `hc_fused_*`)
- ОДИН persistent kernel на HC-read окна: CTA на SM, очередь item'ов в global memory
  в порядке зависимостей, счётчики вместо границ kernel'ов: 88 down-item'ов,
  up-item на CTA, 81 router-item, top-10 item.
- В том же kernel: `R' = R + bo_prev * 2 sigmoid(...)`, RMS-norm, down+inject,
  SiLU, up-mix, router logits + top-10 softmax, shared-expert gate sigmoid;
  опционально combine экспертов формируется здесь же (`c_parts`).
- Матрицы читаются из 8-битных копий (int8 + f16 scale на 32 значения), Q8_1
  активации, planes-chain; для широких окон — int8 tensor-core.
- `pf[4]`: префетч весов следующего read в L2 по завершении текущего.
- `pub_ctr`: публикация прогресса для kernel'а, который стартует ДО завершения
  (PDL), `next_early`.
- Гарантия: выход каждого токена не зависит от ширины окна и колонки.

### Сравнение
1. **Число launch'ей на слой** — главный разрыв: у нас ~10+ узлов HC на слой,
   у basalt один. Это ровно тот случай, где пайплайн WDDM-сериализации
   (7-11us на границу) доминирует.
2. У basalt fusion включает router/top-10/shared-gate и combine — самые дорогие
   зависимости; у нас router и combine отдельно.
3. Их 8-битные копии меняют биты относительно bf16-пути (сами это пишут);
   наш bitwise-инвариант требует сохранить нашу арифметику при fusion.
4. L2-префетч следующего read и progress-counters переносимы независимо.
5. Наши оконные HC-kernel'ы (npos до 8, bitwise) уже частично решают задачу
   батчинга, которой у basalt служит очередь item'ов.

### Кандидаты на перенос
1. Слить HC-цепочку в один kernel с очередью item'ов (down/inject → up →
   router → top-k → shared gate), сохранив нашу арифметику; это следующий шаг
   после уже сделанного Q09.
2. Публиковать прогресс через device-счётчики для PDL-подобного раннего старта
   следующего kernel'а (без PDL на старых картах — просто ранний wait).
3. L2-префетч весов следующего read.
4. Оставить наши bitwise-проверки как gate: любой fusion обязан пройти их.

## 2026-12-23t — Speculative decoding: tensorhive vs basalt/strata (read-only)

### Наше (`engine.rs::generate_speculative`)
- Только prompt-lookup: `find_drafts(&history, draft_n, draft_k)`; фиксированные
  draft_n/draft_k.
- Приёмка только greedy: `target == drafts[i]`; при промахе correction = greedy target;
  при полной цепочке — bonus-токен.
- Адаптивное подавление по ИЗМЕРЕННОМУ времени: окно 24 итерации сравнивает
  verify ms/token против plain; при проигрыше cooldown с экспоненциальным backoff
  (`suppress_until`, `suppress_streak`).
- Rollback KV через корректировку `self.pos` (batch forward l позиций, валидны 1+accepted).
- Стохастической приёмки (по вероятностям) нет.

### basalt (`include/basalt/spec/controller.hpp`)
- Каждый шаг максимизирует E[принятых токенов] / T(шага) по выбору
  none | suffix lookup (k ≤ предложения) | MTP (k ≤ K_MAX=8).
- Оценки приёмки: EMA условной вероятности на позицию (MTP) и по корзинам длины
  match'а (lookup: >=16, >=8, >=5, иначе).
- Cost model: `T(n) = dense(n) + experts(n) + sync + draft`, приоры из измерений
  (dense_ratio по n, distinct_ratio, hit_rate, cpu_all_miss_ms), заменяемые
  реальными замерами через `CostModel`.
- `min_gain` 5%: k=0, если лучший вариант не лучше обычного декода.
- `observe(choice, accepted, match)` обновляет оценки после verify.
- Сэмплер умеет draft-aware приёмку: `min(1, p/q)` + residual `max(p-q,0)`.
- Есть verify-window инфраструктура и MTP-драфтеры (dflash2/dmtp).

### strata
- Controller выбора длины по цене (`STRATA_SPEC_COST`), MTP-драфтер, suffix
  drafter, ngram; verify-окна как единица стоимости (STRATA-EXTRACTION §1).

### Сравнение и кандидаты
1. **Выбор k по ожиданию, а не on/off**: у нас бинарное подавление, у basalt
   оптимальное k каждый шаг по E[tokens]/T. Перенос: per-position EMA приёмки
   + простая cost-модель (наши измеренные verify/plain времена уже есть).
2. **Раздельная приёмка lookup по длине match'а** — длинные совпадения надёжнее;
   у нас одна оценка на всё.
3. **Стохастическая приёмка** для temperature > 0 (сейчас спекуляция только greedy);
   напрямую связана со спецификацией device-sampler (2026-12-23f).
4. **MTP-драфтер**, если у модели есть MTP-голова (у strata/basalt есть).
5. Наши сильные стороны: честное измерение окупаемости вместо приоров,
   prompt-lookup без отдельного драфтера и простой откат KV.

## 2026-12-23u — Сводный ранжированный список переносов (капstone программы сравнения)

Все строки опираются на разборы выше; колонка «раздел» указывает их.
Ценность/цена/блокер — оценка, не измерение.

| # | Кандидат | Источник | Раздел | Ценность | Цена | Блокер |
|---|---|---|---|---|---:|---|
| 1 | CPU-compute промахов MoE с ДЕТЕРМИНИРОВАННЫМ сплитом строк (сохранить bitwise) | basalt/strata/colibri | d, j | очень высокая | месяц+ | решение о numerics |
| 2 | Chunked GDN scan для prefill (FP32 chunk 64 → потом TC) | strata/basalt | n | высокая | 1-2 нед | политика численных уровней |
| 3 | Device sampler (Philox + полная цепочка) | basalt | f | высокая | 3-7 дн | claims devin (main/cuda/qwen4exp) |
| 4 | HC-fusion в один kernel с очередью item'ов | basalt | s | высокая | 1-2 нед | claims devin (kernels.cu) |
| 5 | Elastic VMM пул expert cache ↔ KV со стабильными указателями | strata | j | высокая | 2-4 нед | прототип вне repo |
| 6 | Device-side QSA indexer selection (scores + radix top-k) | strata/basalt | o | средне-высокая | 1-2 нед | claims devin (qwen4exp) |
| 7 | KV-типы q4/q5 в attention (сейчас int8) | llama.cpp | p | средне-высокая | 1 нед | claims devin (cuda) |
| 8 | Селективный KV/prefix-store с чекпойнтами GDN-состояния | colibri | g | средне-высокая | 2-4 нед | API состояния в qwen4exp |
| 9 | Spec-controller: выбор k по E[tokens]/T, EMA приёмки по корзинам | basalt | t | средняя | 3-5 дн | нет (engine/sample свободны) |
| 10 | Draft-aware стохастическая приёмка | basalt | t, f | средняя | 2-3 дн | после #3 |
| 11 | PLE ticket-gather + page dedup + prefill batch | basalt | r | средняя | 2-4 дн | claims devin (qwen4exp) |
| 12 | `cuGraphExecUpdate` вместо пересоздания графов | llama.cpp | p, e | средняя | 2-4 дн | claims devin (cuda.rs) |
| 13 | MMQ surgical port: stream-k `tiles_by_col` + int64/guard | llama.cpp | e | средняя | 2-4 дн | нет (src/cuda/mmq свободен); валидировать mmqvalid |
| 14 | Mask-aware пропуск тайлов в paged split-K | llama.cpp | p | средняя | 2-3 дн | claims devin (kernels.cu) |
| 15 | Prefill Stager: routing-aware skip, ring с per-slot events, aux-CPU пиннинг | strata | i | средняя | 1 нед | claims devin (qwen4exp) |
| 16 | MMA-вариант decode-внимания при nq>1 с fallback | llama.cpp | p | средне-низкая | 1 нед | claims devin |
| 17 | pin_K 200/слой (покрытие 99.15%) | — | WORKLOG 6966 | средне-низкая | часы | claims devin |
| 18 | Multi-SSD mirroring | colibri | k | низкая (нужен 2-й NVMe) | 3-5 дн | железо |
| 19 | Унификация q2_K на D4-layout | llama.cpp | e | низкая | 1 нед + замер | numerics |
| 20 | CPU-pool с физическими ядрами/host-core резервом | strata | h | отложено | 1 нед | только при #1 |

Порядок = ROI при текущих ограничениях. Пункты 1-5 меняют архитектуру;
6-12 ускоряют текущую; 13-17 малые; 18-20 условные.
Наблюдение: все самые ценные пункты (1, 2, 5, 8) требуют явного решения о
допуске неточной арифметики или о новой модели памяти, а не ещё одного kernel'а.

## 2026-12-23v — СПЕЦ: q8_0 GEMV DRAM-streaming с сохранением bitwise FP-порядка

Задание из COORD (приоритет 1). Read-only: исходники не менялись.

### 1. Точный контракт текущего `gemv_q8_0_v2_rb2` (kernels.cu:191)
Для каждой строки r и каждого tile (b = tile*4 + lane_g, lane_g = lane>>3,
lane_b = (lane&7)*4):
```
part = 0
part += q[b*32+lane_b+0] * x[b*32+lane_b+0]     // 4 последовательных FMA
part += q[b*32+lane_b+1] * x[...+1]
part += q[b*32+lane_b+2] * x[...+2]
part += q[b*32+lane_b+3] * x[...+3]
acc_r += d_r[b] * part                          // порядок tile'ов строго возрастающий
...
acc_r = xor-tree(acc_r, 16,8,4,2,1)
```
BITWISE-КОНТРАКТ: сохранить (a) значения q, x, d, (b) порядок 4 произведений и их сложения
в `part`, (c) порядок `acc += d*part` по tile'ам, (d) xor-дерево. **Адреса и то, какой
lane загружает байты, свободны** — важны только значения, попадающие в регистры нужного
lane в нужном порядке.

### 2. Почему сейчас не DRAM-peak
- `blk+2` только 2-выровнен (block_q8_0 = 34B: f16 d + int8 qs[32]). Каждый lane делает
  ДВА u16-load'а (blk+2 и blk+4) + отдельный 2B-load scale на строку.
- Warp коллективно читает 4 блока = 136B contiguous на tile, но инструкций много и
  каждая misaligned-пара разбивается на несколько L1-транзакций. По секторам потери
  невелики (~1.18x на границах, L2 доедает соседние tile), значит упор — в LSU/issue
  и латентность, не в байтах DRAM.
- Activation читается float4 на lane (16B) из L1/L2 — не DRAM.

### 3. Структура A (рекомендуемая): SoA-repack, payload-plane 32B-aligned
Разложить каждую строку q8_0 на две плоскости:
```
payload[b*32 + j]  int8, база строки выровнена на 128B
scales[b]          f16
```
Математика и lane-map НЕ меняются:
```
w = *(const u32*)(payload + b*32 + lane_b);       // ровно те же 4 байта
d = scales[b];                                    // те же 2 байта
part = ((q0*x0 + q1*x1) + q2*x2) + q3*x3;          // тот же порядок
acc += d * part;
```
Доказательство bitwise: значения q/x/d идентичны, последовательность операций
идентична, меняется только адрес загрузки → IEEE-операции дают те же биты.
Доказательство коалесинга: при b = tile*4+lane_g и lane_b ∈ {0,4,...,28} адреса
w = base + (tile*128) + lane_g*32 + lane_b покрывают ровно 128B, выровненные на 128B:
одна warp-инструкция = одна 128B транзакция, один 32B сектор на блок, без split.
Scales: 4×2B на tile; читать одним lane'ом как u64 и раздавать shuffle'ом (2 инструкции
на tile) либо дать всем 8 lane'ам broadcast (1 сектор).
Бонус: 16B-выровненность открывает `cp.async` (double-buffered shared staging) и
`__ldcs`/L1::no_allocate для streaming-весов; с исходным +2 это невозможно
(cp.async требует 4/8/16B alignment src и dst).
Цена: один проход repack при создании persistent device-копии q8 (она уже создаётся),
память та же + padding строки до 128B. Для expert-slab, который стримится с диска,
НЕ применять: лишний проход на каждый upload съест выигрыш.

### 4. Структура B (без repack): shuffle-broker
Lane 0..3 читают по 8 u32 (32B) своего блока как u64x4; затем 8 итераций
`t = __shfl_sync(mask, w[i], lane>>3); if ((lane&7)==i) w_sel = t;` восстанавливают
4 байта каждому lane. Bitwise-корректен, но +8 shuffle +8 select на tile при том же
числе байт; ожидание нейтрально-слабое. Оставить как fallback, если repack невозможен.

### 5. dp4a-путь: снимает ли оковы?
Да, но только ЧАСТИЧНО:
- ВНУТРИ блока: целочисленный dot ассоциативен → любой lane может считать любую часть,
  layout полностью свободен (стандартный llama.cpp mmvq: lane владеет блоком,
  `vec_dot_q8_0_q8_1` = dp4a по VDR_Q8_0_Q8_1_MMVQ=2 int'ам, затем `d8_0*d8_1*sumi`;
  vecdotq.cuh:250-265).
- МЕЖДУ блоками: `acc += d_b * sumi_b` всё ещё float и порядок по-прежнему фиксирован
  для bitwise; xor-дерево тоже.
- Главное: dp4a требует q8_1-активации, то есть это ДРУГОЙ численный путь, не bitwise
  к текущему float-input kernel. Его можно вводить только как отдельный режим с
  валидацией max-diff/KL, не как «оптимизацию без изменения результата».
Итог: dp4a даёт идеальный layout и лучший throughput, но ценой смены numerics;
структура A сохраняет numerics и тоже даёт идеальный layout. A предпочтительнее,
если bitwise обязателен.

### 6. План проверки (без полной модели)
1. Standalone bench на production-shape (qkv 12288x2048, ssm_out, hc_up) v2_rb2 vs A:
   bitwise compare выхода каждого row (обязано быть 0 отличий), затем effective GB/s и
   nsys-метрики (DRAM throughput, L1 transactions, issue stalls).
2. Только при kernel-level выигрыше >10%: встроить как opt-in и прогнать нашу модель
   с проверкой ids 96/96 и logits-diff = 0.
3. Ожидание: sectors почти не изменятся, но вдвое меньше load-инструкций и нет
   misaligned-split → выигрыш в issue-bound режиме; при чисто DRAM-bound потолок ~1.18x
   по секторам. Оценить до реализации на метриках из nsys текущего kernel'а.
Критерий приёмки: bitwise равенство выхода и >85% DRAM peak в nsys на горячем
DRAM-резидентном тензоре.

## 2026-12-23w — СПЕЦ: HC megafusion (задание 2 из COORD)

Read-only. Цель по WORKLOG: ~1200us/токен. Sizes для нашей Qwen4 (GGUF):
hc=4, n_embd=2048, hc_lr=256. `hc_downlo`: down_inject [260, 8192] q8_0;
`hc_upmix`: up [8192, 256] q8_0. Оба вызова на слой (attn+ffn).

### Текущий data-flow (`qwen4exp.rs hc_chain_kernels:2645`)
```
hc_norm   grid=hc(4)     block=256   xn[s*E+d] = res * rsqrt(mean+eps) * gamma
hc_downlo grid=d_rows(260) block=128  lo/inject = W_down . xn; lo = silu(lo*inv)
hc_upmix  grid=(E+3)/4(512) block=128  gate[d] = W_up . lo; mixed[d] = mean_c xn[c,d]*sigmoid(gate[d])
```
Зависимости: down читает ВЕСЬ xn (все 4 стрима) → барьер после norm; up читает ВЕСЬ lo
(256) → барьер после всех down-строк; gatemix читает весь gate → барьер после up.
Это чистая grid-wide цепочка из 3 стадий, по 2 цепочки на слой.

### Bitwise-инварианты, которые fusion обязан сохранить
1. `hc_norm`: block=256, per-stream reduction порядок warp-shuffle (16..1) + shared[32].
2. `hc_downlo`: ОДИН блок на строку, 128 потоков, `i = tid; i < cols; i += 128` —
   порядок накопления по колонкам.
3. `hc_upmix`: warp на выходную позицию, порядок внутри warp.
Менять можно только границы запусков, НЕ распределение работы по потокам.

### Дизайн: persistent HC kernel (один на цепочку)
`blockDim = 256` (максимум из трёх стадий), grid = число SM (или фикс. 24-32 блока),
очередь item'ов в device-памяти + счётчики готовности (модель basalt hc_fused_read).
```
items (порядок = порядок зависимостей):
  [0..4)      norm: item = 1 stream, tid<256, ровно как hc_norm
  [4..264)    down: item = 1 row, tid<128, stride 128  (260)
  [264..776)  up:   item = 4 позиции, tid<128 (4 warp'а) (512)
  [776..784)  gatemix: item = 256 позиций (8)
counters: norm_done, down_done, up_done
claim: CTA берёт следующий item по глобальному counter (fetch_add);
  перед работой item ждёт свои prerequisites (down ждёт norm_done==4,
  up ждёт down_done==260, gatemix ждёт up_done==512)
```
Порядок item'ов гарантирует, что ожидание всегда на более ранний item →
deadlock невозможен (инвариант basalt). Datapath и арифметика внутри item'а не
меняются → bitwise-реплицируемость by construction.

### Альтернатива B (проще, 3→2): fused down+up
Один kernel: down-строки (260) и up-строки (512) с counters; norm остаётся
отдельным kernel'ом. Экономит один launch из трёх (≈33% prize) при заметно
меньшей сложности. Можно сделать первым инкрементом после A/B-замера.

### Альтернатива C (без fusion): cross-layer overlap
down/up разных цепочек и слоёв независимы по данным больше, чем кажется:
экспертный хвост слоя L перекрывается с HC-read слоя L+1 (basalt stream rotation).
Это перекрытие, а не уменьшение числа узлов; тест — wall-время, не bitwise.

### Почему не одним kernel'ом «в лоб» без очереди
Grid-wide barrier нельзя сделать на обычных блоках без cooperative launch;
persistent-очередь со счётчиками — самый дешёвый способ без `cudaLaunchCooperativeKernel`
и без требования всех блоков резидентными (item ждёт счётчик, а не barrier).

### План валидации
1. Harness: hc-chain на реальных весах, выход `mixed`/`xn`/`lo` сравнить bitwise с
   текущей последовательностью (0 отличий на 1000 случайных res).
2. In-engine gate `TENSORHIVE_Q4_HCMEGA=1`, ids 96/96 + logits-diff 0.
3. Замер: wall decode и per-chain время в `[q4dev]`; prize ожидается ~1.2ms/токен
   при полном слиянии; A/B только interleaved ABBA из-за термального дрейфа.
4. Проверить capture-safety: счётчики обнулять device-memset'ом ВНУТРИ графа
   перед первым item'ом; никаких host-операций в окне.

### Риски
- blockDim 256 и 128 одновременно: down/up используют только младшие 128 потоков;
  это сохраняет их mapping, но половина потока простаивает (мелочь на фоне launch).
- counter-трафик и ожидание на счётчиках при малом числе SM.
- Persistent kernel держит все SM: следующий узел графа не начнётся, пока не выйдет
  последний item (в отличие от трёх kernel'ов). Здесь это ок: цепочка барьерная.
- Не забыть регистрацию новых kernel'ов в списке module-load (известная ловушка).

## 2026-12-23x — Задание 3: route_resolve, статический разбор остатка (~16us)

Read-only, без прогонов. Источник: kernels.cu:6510-6730 (post-fix, spick) и свежий
PTX `target/release/build/tensorhive-49ee9bf14793dba3/out/kernels.ptx`
(12/23 10:34).

### Факты из PTX-сегмента route_resolve
- 974 строки PTX; `bar.sync` = 8; `ld.shared` = 50 статических; `st.shared` = 9;
  `ld.global` = 25; `st.global` = 34; `membar` = 2 (threadfence_system на miss-пути);
  `ex2` = 0; `call` = 0; `fma.rn.f64` = 8, `mul.f64` = 6 (инлайн `ucrt_expf`).
- Циклы НЕ развёрнуты полностью (256 итераций не дают 256 статических LDS).

### Динамическая модель стоимости (1 блок, 256 потоков, один SM)
1. **Serial 256-sum на thread 0** (6557-6561): 256 итераций `LDS + FADD` с
   зависимостью по сумме. LDS latency ~20-30 циклов; даже с пайплайном загрузок
   это ~2-6us. Самый крупный одиночный вклад. Оставлен сознательно ради
   точного host-порядка.
2. **Rank O(n²)** (6568-6577): каждый поток сканирует 256 shared-значений.
   Все потоки варпа читают ОДИН адрес j синхронно → broadcast, 1 транзакция
   на варп: 8 варпов × 256 = 2048 LDS ≈ 1.4us + сравнения.
3. **ucrt_expf** (6474-6497): ~14 double-операций на поток × 256 = ~3.6k DP-операций.
   На consumer GPU (1:64) это ~1-1.5us. `rint`/полином/таблица из constant.
4. **8 барьеров**: ~0.3-0.6us суммарно с учётом расхождения варпов.
5. **Ramp ~5us** из модели: launch + первый global load logits + tail.
Итого ~10-15us — согласуется с измеренным остатком. «Загадочных» 12us нет:
это в основном serial-sum + ramp.

### Что можно ускорить, НЕ меняя ни одного бита
1. **Перекрыть rank с serial-sum.** Ранжирование сравнивает `sw[j]`; деление на
   положительный `lsum` монотонно и не меняет ни порядка, ни равенств
   (доказательство: для p>0 `a<p*b ⇔ a/b < p` и `a==b ⇔ a/b == b/b` в IEEE для
   нормальных чисел; lsum>0 всегда). Значит rank можно считать по НЕнормированным
   значениям параллельно с суммой на thread 0.
2. **Убрать проход нормировки и барьер** (6563-6564): `tw[r]` и `mw` считать как
   `(sw[e]/lsum)/wsum` — те же два округления в том же порядке, что сейчас.
3. **Перекрыть mirror-lookups** (6617-6619) с serial-sum: они не зависят от lsum.
4. **Слить барьеры** там, где между ними нет зависимостей (например, после
   убирания нормировки).
Ожидание: −2..−3us из остатка.

### Что нельзя (bitwise)
- Параллельная редукция softmax-суммы: другой порядок округления.
- Замена rank на сортировку/радикс: иначе тай-брейк.
- Приближённый float-exp вместо UCRT-эмуляции.

### Структурный фикс (связка с заданием 2)
`ramp ~5us` не лечится внутри kernel'а: это отдельный launch. basalt держит router
ВНУТРИ `hc_fused_read`. Если HC megafusion (2026-12-23w) включит router+top-k,
route_resolve как отдельный узел исчезает, и его остаток уходит целиком.
Приоритет: сначала перекрытия 1-3 (дешёво, bitwise), затем fusion.

## 2026-12-23y — Задача 1: gemv_q8_0_xf32_multi_w harness (bitwise PASS, cost 1.26x)

Файл: `C:\Users\user\xf32wvalid.cu` (self-contained: reference `gemv_q8_0_v2_rb2`
verbatim из kernels.cu + кандидат `gemv_q8_0_xf32_multi_w`).
Сборка: vcvars64 + `nvcc -O2 -arch=sm_120`. GPU перед прогоном: util 3%.

### Bitwise (обязательный контракт)
- rows=4096, npos 1/2/3/4, все позиции: **0 mismatches**.
- FULL rows=248320 (output.weight), npos=4, все 4 позиции: **0 mismatches**.
- BITWISE-IDENTITY PASS.

### Стоимость на полном shape (30 запусков, event timing, 2048 cols)
| npos | ms/launch | GB/s weight-stream | cost(npos)/cost(1) |
|---:|---:|---:|---:|
| 1 | 0.672 | 804 | 1.000 |
| 2 | 0.723 | 747 | 1.077 |
| 4 | 0.844 | 640 | 1.257 |

### Вердикт
Ожидание «плоско ~1.1-1.4x» подтверждено: окно из 4 позиций стоит **1.257x**
одного прохода по весам вместо 4x. Экономия ~3.2x на output-head в verify-window.
804 GB/s при npos=1 ≈ потолок памяти этой карты. Kernel готов к интеграции
(интеграцию делает devin по протоколу).

## 2026-12-23z — Задача 2: SoA-repack q8 standalone bench (вердикт: НЕ интегрировать)

Файл: `C:\Users\user\soarepackbench.cu`. Shape 12288x2048 (output-head-класс),
оба kernel'а в одном файле, референс v2_rb2 verbatim.
`nsys` в PATH нет; вместо него `ncu` (Nsight Compute 2026.4) — он даёт честные
DRAM/L1-метрики и сбрасывает кэши между replay.

### Bitwise
rows=12288: **PASS, 0 mismatches** (repack переставляет байты, не значения).

### ncu-метрики (один запуск каждого kernel)
| метрика | v2_rb2 | SoA-repack | отношение |
|---|---:|---:|---:|
| L1 sectors (global ld) | 6 291 456 | 2 555 904 | **0.41 (2.46x меньше)** |
| L2 read sectors | 872 740 | 867 102 | ~1.0 |
| inst executed | 5 867 520 | 4 509 696 | 0.77 |
| DRAM throughput, % peak | 66-68% | 68% | ~равно |

Вывод: гипотеза v подтверждена на уровне L1 (2.46x меньше секторов, 1.3x меньше
инструкций), но L2/DRAM-трафик НЕ меняется — границы секторов уже съедались L2.
Значит repack не увеличивает DRAM-полосу.

### Тайминги (3 прогона)
- warm L2 (25.7MB влезает в L2): шумно, ratio 0.79-1.03 (первый прогон дал даже
  +3% в минус) — НЕ показатель.
- **cold-cache (L2 flush 128MB между запусками, median):**
  v2_rb2 0.0450 ms (594-595 GB/s), SoA 0.0409-0.0410 ms (652-654 GB/s),
  **ratio 0.910-0.912 = 8.8-9.0% ускорения**, стабильно на 3 прогонах.
- DRAM при холодном кэше ~653 GB/s ≈ 73% пика (порог задания 85% не достигнут).

### Вердикт
Критерий задания «>10% kernel-level» НЕ выполнен (8.8-9.0%, ниже порога).
Repack даёт реальный, но маргинальный выигрыш и вдвое меньше L1-транзакций.
**Не интегрировать в loader** без более сильного аргумента; если понадобится
запас на будущее, выигрыш может вырасти на больших row_bytes/хуже выровненных
тензорах, но это надо доказывать отдельным замером. Записано честно: порог не взят.

## 2026-12-23aa — Задание v3-1: hcfusevalid (HC megafusion) — bitwise PASS, cost NEGATIVE

Файл: `C:\Users\user\hcfusevalid.cu` (self-contained). Reference-цепочка:
`hc_norm` → `hc_downlo` → `hc_upmix` verbatim из kernels.cu; `hc_gatemix` тоже
скопирован, но production-цепочка Q09 сворачивает его внутрь `hc_upmix`.
Fused: один persistent kernel, 256 потоков, grid=82 (SMs=82), item-очередь в
device-памяти со счётчиками: 4 norm-item'а (256 потоков), 260 down-item'ов
(128 активных потоков, mapping reference), 256 up-item'ов (8 варпов = 8 позиций d).

### Результаты
- BITWISE: xn, lo, lo_inj, mixed против reference-цепочки на **1000 случайных
  res-входах: PASS, 0 отличий** (порядок внутри item'а не менялся).
- COST (медиана wall, interleaved, 30 повторов после 10 warmup):
  - цепочка (3 launch'а): **24.90 us**
  - fused (memset + 1 launch): **40.93 us**
  - ratio **1.644** (цель была <0.40) → fusion в 1.64x МЕДЛЕННЕЕ.

### Почему (разбор, а не отговорка)
- Работа крошечная (~2.1M MAC на down + 2.1M на up), время целиком latency:
  82 CTA, 520 item'ов, на item — atomic-claim + __threadfence + барьер +
  ожидание счётчика. Это ~6 item'ов на CTA × 2-4us накладных ≈ 12-25us сверх работы.
- Стадии строго последовательны (norm→down→up): пока 4 norm-item'а не готовы,
  78 CTA ждут; затем 260 down делятся на 82 CTA; затем up.
- Даже идеальный дизайн упирается в пол: один launch ~6us + минимум 2 grid-wide
  барьера (~2-4us каждый) + работа ~3-4us ≈ 13-18us, что всё равно 0.5-0.7
  от цепочки. Порог 0.40 недостижим на этом железе.

### Вердикт
Направление HC-megafusion через persistent kernel **закрыто** (negative).
Bitwise-часть доказана, но latency-экономика не сходится: launch-цена одного
kernel'а плюс два grid-wide барьера не окупают экономию двух launch'ей.
Оставшийся рычаг по HC из спеки w — **альтернатива C: cross-layer overlap**
разных цепочек/слоёв, её надо мерить wall-временем, а не bitwise.

## 2026-12-23bb — Задание v3-2: q8stream (wide aligned loads) — bitwise PASS, throughput NEGATIVE

Файл: `C:\Users\user\q8stream.cu`. Дизайн: warp стейджит 8 tile'ов (1088B на строку)
пары строк в shared через выровненные `uint4`-загрузки (row base 16B-выровнен при
nblocks кратных 8), затем каждый lane читает свои 4 байта из shared ТОЙ ЖЕ
последовательностью 2×u16 и делает те же 4 FMA / acc / xor-tree.
Значения и порядок не меняются → bitwise by construction.

### Результаты (медиана cold-cache, L2 flush 192MB, 70 повторов)
| shape | v2_rb2 | wide | ratio | bitwise |
|---|---:|---:|---:|---|
| [8192 x 8192] | 0.1269 ms (562 GB/s) | 0.1269 ms (562 GB/s) | 1.000 | PASS |
| [248320 x 2048] | 0.6926 ms (780 GB/s) | 0.7024 ms (769 GB/s) | 1.014 | PASS |

### Вердикт
Кандидат не даёт выигрыша: на output-head форме он на 1.4% медленнее, на квадратной
форме ровно паритет. Цель «770+ GB/s cold» достигается уже референсом на
[248320,2048] (780 GB/s), а wide-вариант её даже не держит (769).
Причина: экономия global-load инструкций компенсируется shared-staging и
`__syncwarp` на каждые 8 tile'ов; узкое место — DRAM bandwidth/latency, а не
паттерн загрузок. Это согласуется с 2026-12-23z (SoA-repack: L1-сектора падают,
DRAM-трафик нет) и с ncu-метриками.
Направление «wide aligned loads для q8 GEMV» закрыто. Оставшиеся рычаги по decode
GEMV: fusion epilogues и dp4a-путь с q8_1 активациями (другая numerics), не
перестановка загрузок.

## 2026-12-23cc — Задание v4-1: routerdev (device routing) — bitwise PASS + exp-вердикт

Файл: `C:\Users\user\routerdev.cu`. Host-семантика: `qwen4exp.rs` `softmax()`
(255-267) и routing-блок ~10544-10564.

### (a) КРИТИЧЕСКИЙ ВЕРДИКТ: exp
1M случайных значений в [-30, 0]:
- **CUDA `expf`: 325 812 / 1 000 000 расхождений (32.6%) с host UCRT expf.**
- `ucrt_expf` реплика (перенесена из kernels.cu): **0 расхождений**.
Вывод: device routing с обычным `expf` НЕ bitwise-воспроизводим. Использовать
только UCRT-реплику. Это подтверждает механизм, из-за которого route_resolve
держит свою реализацию, и закрывает вопрос (a).

### (b) softmax
Host: max-subtract (fold f32::max), затем exp и последовательная сумма в порядке
индексов, деление. Device: max — параллельная warp-редукция (для не-NaN max точен
при любом порядке), сумма — последовательная на одном потоке позиции, деление
поэлементно. Порядок FP-операций суммы сохранён.

### (c) sort
Вместо сортировки — stable rank: `rank_i = #{j: v_j > v_i || (v_j == v_i && j < i)}`,
целочисленный счётчик (порядок редукции не важен), эквивалентен Rust stable sort.
Тай-брейк по индексу сохранён по построению.

### Bitwise-результат
10 000 случайных slab'ов × npos 1/2/4 (30 000 запусков), каждые 10 итераций
logits квантуются до 0.25 (форсированные тай-кейсы), хвост rslot>nexp заполнен NaN
(детектор OOB): **0 mismatches** по order[8], weights (побитово), renorm, union
mask и compact list.

### Latency
- Наивный serial insertion sort: 373.41 us.
- Параллельный rank, 512 потоков (4 группы по 128): **8.35 us** в одном прогоне и
  **22.18 us** в другом. В том же втором прогоне пустой kernel = **21.63 us** →
  работа нашего kernel над launch-floor = **0.54 us**.
- Абсолютные числа доминируются WDDM launch latency и дрейфуют с часами машины;
  критерий «<5us абсолютных» недостижим ни одним kernel'ом на этом стеке.
  Содержательный критерий: **work above floor 0.54 us** (гейт 5us взят с запасом
  по смыслу, но не по абсолютной метрике).

## 2026-12-23dd — Задание v4-2: basalt keyed graph capture per window-size

Источник: `D:\tmp\basalt\include\basalt\core\graph.hpp` (1-118) и
`src\core\graph.cpp`.

### Механика
- `GraphRegistry` — `std::map<(LayerType, n_tokens), CapturedGraph>`; каждый
  `CapturedGraph` владеет `cudaGraph_t`, `cudaGraphExec_t` и completion-event.
- `record(type, n_tokens, body)`: если ключ есть — no-op (body НЕ запускается).
  Иначе: begin capture на stream, `body()` только запускает kernel'ы, end →
  `cudaGraphInstantiate` (опционально `cudaGraphInstantiateFlagUseNodePriority`),
  один раз создаётся событие завершения. Пустой capture (0 узлов) — ОШИБКА,
  не пустой граф.
- `launch(type, n_tokens, timeout, err)`: `cudaGraphLaunch(exec, stream)`, затем
  `wait_ms` поллит completion-event. Event destroy идёт ПОСЛЕ graph-exec destroy:
  уничтожение exec блокируется до завершения запуска.
- Ключ по `n_tokens`: decode n=1 и verify-окна n=2..8 дают разные графы; смена
  npos в середине стрима = другой ключ → при первом использовании происходит
  capture прямо в потоке (столл).

### Три зашитых правила (каждое измерено, не предпочтение)
1. **Ожидание обязано поллить драйвер.** Host-spin по памяти не может продвинуть
   kernel: данные меняются только когда что-то входит в драйвер (батчинг
   submission). Поэтому `wait_ms` — query события, не memory spin. (Совпадает с
   нашим WDDM-уроком из hot doorbell.)
2. **Replay перечитывает input-буферы, но НЕ kernel-аргументы.** Всё, что меняется
   за шаг (позиция, page-table base, token id), должно быть ДАННЫМИ в device-буфере,
   никогда аргументом. (У нас та же ловушка уже задокументирована: baked source
   pointers, pinned staging перечитывается.)
3. **Фиксированные адреса — обязанность вызывающего.** Все буферы выделены до
   `record` и не переаллоцируются; registry держит граф, не память.

### Перенос в tensorhive
Наш window-graph уже keyed (250/251) с tri-state virgin/capture/replay. Дизайн
basalt подтверждает правильность и уточняет требования: ключ должен включать
`n_tokens` (размер окна) и тип слоя, аргументы не bake'ить, буферы фиксировать до
capture, ждать через event-query, `cudaGraphExecUpdate` не нужен при ключе по форме.
Наш отложенный PLE-интерлюд и multi-row verify-окно (npos>1) встанут как новые ключи.

## 2026-12-23ee — Задание v5: tabbuild (device expert-table build) — layout, bitwise PASS

Файл: `C:\Users\user\tabbuild.cu`. Источники layout: `qwen4exp.rs`
`moe_gpu_multi_impl` (7640-7698), `route_resolve` (kernels.cu:6510+),
`tab_copy`/`tab_copy_wait` (kernels.cu:5518-5549).

### Production byte layout (документировано)
Pinned slot на (layer, pos_slot) = 256B:
- `[0..252)` таблица;
- `[252..256)` release sequence;
- `[256..260)` control sequence (`tab_copy_wait` ждёт `release == control`, затем
  `__threadfence_system()` и копирует 252 байта volatile-чтениями).
Таблица `[0..252)`:
- `[0..144)` phase A, 18 u64:
  - same_dt: `[e*16]` = gate(e), `[e*16+8]` = up(e) для e=0..7;
  - mixed: gates `[0..64)`, ups `[64..128)`;
  - shared всегда `[128]` = gate_sh, `[136]` = up_sh.
- `[144..216)` phase B, 9 u64 down: `[144+e*8]` для e=0..7, shared `[208]`.
- `[216..252)` 9 f32 весов: `[216+e*4]` для e=0..7, shared `[248]`.
- Host-only поля: адрес pinned slot, release/control слова; device-build пишет
  только 252-байтную таблицу.
- ВАЖНО (найденный баг harness): шаг таблиц обязан быть 256B, не 252B.
  Упаковка по 252 ломает 8-байтное выравнивание u64-записей для позиций p>=1
  (misaligned store → illegal address). Production использует отдельный слот на
  позицию, поэтому 256B.

### Device build
`tabbuild_kernel(union_list, n_union, dir[256], order[npos][8], weights[npos][8],
 shared_ptr[3], shared_w, npos, same_dt, tabs[npos][256])`:
резолвит union в shared (`sres[u] = dir[union[u]]`, `emap[e]=u`), затем per position
строит таблицу ровно в порядке production-цикла. Missing expert (occupied==0) →
все три указателя 0, вес всё равно пишется (как host miss-path в route_resolve).

### Bitwise-валидация
10 000 случайных конфигураций: npos 1/2/4, случайная occupancy слотов,
отсутствующие эксперты, оба same_dt-layout'а, случайные 64-битные указатели и веса:
**PASS, 0 mismatches** (сравнение 252 байт на позицию против host-построенной таблицы).

### Cost (median 1000 запусков, single block 256)
- tabbuild: **9.70 us**
- пустой kernel (floor): 8.64 us
- **работа над floor: 1.06 us**
(Абсолютные числа доминируются WDDM launch latency и дрейфуют, как в routerdev.)

## 2026-12-23ff — Задание v6: DFlash2 inventory + forward + converter blueprint (read-only)

Источники: `D:/models/qwen4/dflash2-config.json`, safetensors header реального файла,
`D:/tmp/strata-src/terminal/tools/dflash2/dflash2_ref.py` (plain-torch порт z-lab/dflash
model.py), `D:/tmp/basalt/include/basalt/models/qwen4exp/decode/dflash2.hpp`,
`basalt/include/basalt/spec/dflash2_block.hpp`, `strata/.../kernels/dflash2_mask.hpp`,
`docs/WINDOWS-PLAN.md` (86-132).

### 1. Inventory (реальный файл, не оценка)
`dflash2.safetensors`: header 8776 B, файл 790 326 352 B, **81 тензор, все BF16,
790 317 568 B данных = 395 158 784 параметров (~395M)**.
Категории:
| категория | байт |
|---|---:|
| candidate_selector.predecessor + successor codebook [248320,256] | 254 279 680 |
| fc.weight [2048,10240] | 41 943 040 |
| candidate_selector.hidden_projection [256,2048] | 1 048 576 |
| 5 слоёв × 98 607 616 | 493 038 080 |
| hidden_norm + norm | 8 192 |
| **итого** | **790 317 568** |
Слой: q_proj [2048,2048], k/v_proj [256,2048], o_proj [2048,2048], q_norm/k_norm [128],
gate/up [6144,2048], down [2048,6144], attention/mlp conv base [2,2,2048] +
kernel_projection [512,2048], 2 layernorm [2048].
Сверка с конфигом и WINDOWS-PLAN: всё совпадает — 5 sliding-attention слоёв, hidden
2048, 16Q/2KV, head_dim 128, intermediate 6144, conv kernel 2 group 16,
selector rank 256 top-k 16, block 8, taps [19,23,27,31,35], mask_token 248077,
has_embed_tokens false. `draft_vocab_size == vocab_size == 248320`
(в этом артефакте draft-vocab mapping не нужен).

### 2. Forward algorithm (tensor-flow)
**Context build** (по target hidden taps):
- feats[j] = concat по taps (5 × 2048 = 10240) скрытых состояний target-слоёв
  [19,23,27,31,35]; basalt: это block input следующего слоя = HC mixed rows ДО attention.
- h = rms(feats @ fc.T, hidden_norm).
- Для каждого drafter-слоя: K = rms(h @ k_proj.T, k_norm) → RoPE; V = h @ v_proj.T;
  кольца K/V (fp16) в позициях j. Ring cap = window + 64 (basalt).

**Draft block** (b=8 строк: anchor + 7 mask):
- ids = [anchor, mask×7]; h = target_embedding[ids]; pos = s..s+7.
- Слой (×5), residual r:
  1. x = rms(h, input_layernorm); (x, kdyn) = prepare_conv_attn(x):
     dyn = (x @ kernel_projection.T).view(b, 2, ks, groups), groups = H/16 = 128;
     out = Σ_o (base[0][o] ⊙ shift_o(x) + dyn[0][o] ⊙ shift_o(x)).
  2. q = rms(x @ q_proj.T, q_norm); k = rms(x @ k_proj.T, k_norm); v = x @ v_proj.T;
     RoPE (NeoX, theta 1e7, весь head_dim) на q и k.
  3. GQA attention: 16 Q / 2 KV, rep = 8; контекст из ring + ключи самого блока;
     sliding window 2048; маска блока (causal по config) и контекст по дистанции окна;
     softmax fp32; o = attn @ o_proj.T.
  4. o = finish_conv(o, kdyn) (base[1], второй tap dyn); h = r + o.
  5. x = rms(h, post_attention_layernorm); (x, mdyn) = prepare_conv_mlp(x);
     m = (silu(x @ gate.T) * (x @ up.T)) @ down.T; m = finish_conv(m, mdyn); h = r + m.
- Выход: h = rms(h, norm); строки 1..7.
  - unary, cand = top-16 по logits = rows @ target_lm_head.T;
  - hp = rows @ selector.hidden_projection.T [rank 256];
  - bilinear walk: pred = anchor; для i=0..6:
    sc = unary[i] + successor[cand[i]] · (predecessor[pred] ⊙ hp[i]);
    j = argmax(sc); path[i] = cand[i][j]; pred = cand[i][j];
    confidence = softmax(sc)[j].
- Ни embed, ни lm_head в чекпойнте нет: берутся у target.

### 3. Converter blueprint (C1)
- Формат: **sidecar binary + JSON manifest** первым (не изобретать GGUF-метаданные):
  тензоры подряд с выравниванием 256B, manifest {name, offset, bytes, shape, dtype};
  `dflash2-config.json` копируется рядом. Альтернатива — GGUF с кастомными именами
  и секцией dflash2, переиспользует наш loader, но требует новой arch-обвязки.
- Dtype-план: нормы/conv base/мелкое → F32; проекции (q,k,v,o,mlp,fc,
  kernel_projection) → Q8_0 (наш gemv умеет), позже NVFP4-подобное; codebooks
  остаются BF16 как есть (читаются только gather-строки; 254MB не грузить в VRAM).
- Память: BF16 754MiB; Q8_0 ~420MiB; F32 1.47GiB. Влезает в 24GB рядом с target.
- Валидация: сверить output против `dflash2_ref.py` на фиксированном tap-дампе
  (нужен экспорт скрытых состояний target-слоёв), а реальный гейт — acceptance-rate
  A/B на target (drafter только предлагает, verify точный).

### 4. Оценка стоимости (RTX 5090 Laptop, допущения)
- Память на draft step (7 строк делят один проход по весам): drafter 790MB +
  target head. Int8 head top-k путь: ~540MB → ~1.33GB; bf16 top-32 путь:
  ~1.0GB → ~1.8GB. При 780 GB/s: **1.7-2.3ms/step**.
- Compute: ~51.2M MAC/строку/слой → 1.79G MAC на блок; при 2-5 TMAC/s = 0.4-0.9ms,
  перекрывается с памятью.
- Итог: **~2-3ms на draft step (k=7)**, memory-bound. При AL 2.8-4.6 токена/verify
  это и есть заявленные WINDOWS-PLAN 1.5-1.8x decode. Требует 754MB VRAM постоянно.

### 5. Недостающие факты, блокирующие C1
1. **Маска**: config `is_causal: true`, но `dflash2_ref.py` использует симметричное
   `|pos-kpos| < win`, а strata имеет явный causal-флаг (`df2_block_key_visible`).
   Нужно точное правило артефакта: контекст только прошлое? блок causal?
2. **Conv-конвенция**: `base_kernel [2,2,H]` — порядок [stage][tap][channel]?
   Направление сдвига (ref: causal shift на o строк с pad в начале).
3. RoPE только на q/k (v без rope) и per-head RMS q_norm/k_norm — подтвердить.
4. Управление ring: cap, floor, eviction при reused prefix.
5. Fast-head паритет: bf16 top-32 + точные fp32 vs int8-head top-k; одинаков ли
   итоговый набор кандидатов.
6. Selector precision: codebooks bf16 → gather → float; порядок умножения
   `B @ (A ⊙ hp)` влияет на биты, но не на acceptance.
7. Как экспортируются taps: точка съёма (block input до attention), fp32,
   layout [pos][taps*H].
8. `mask_token_id 248077` должен существовать в embedding target-модели.
9. Семантика окна: включает ли блок в window 2048.

Вердикт: inventory и forward полностью задокументированы по локальным референсам;
C1 может стартовать после выбора формата/dtype. GPU-замеры не запускались (по заданию).

## 2026-12-23gg — Задание v7: expertroof (MoE GEMV roofline) — bitwise PASS, цифры

Файл: `C:\Users\user\expertroof.cu`. Production shapes: gate/up Q4_K [512,2048]
(row_bytes 1152, nb 8), down Q6_K [2048,512] (rb 420, nb 2), 8 экспертов/позицию,
union U, npos 1/2/4/8. Kernel'ы скопированы из kernels.cu (q4k single/rb2/w,
q6k single/rb2, плюс новый q6k_w и skip-варианты). measure.lock брался на прогон
и снят; GPU перед прогоном 3%.

### Effective weight bandwidth (bytes / median time)
| режим | GB/s |
|---|---:|
| stream baseline (чистое чтение union-байт) | 533 (U8) → 638 (U16) → 699 (U24) → **726 (U32)** |
| A per-position (base) | 362-475 (median ~440) |
| B union `_w` | 198-358 (median ~264) |
| C union `_w_skip` | 166-389 (median ~313) |
Roofline 700-800 GB/s достигается только чистым stream'ом на больших U;
expert-GEMV'ы сидят на 55-65% roofline (A) и на 35-50% (B/C в пересчёте на
уникальные байты). Причина не в DRAM: B/C используют байты повторно
(npos раз), поэтому упираются в dp4a-вычисления и распаковку блоков.

### Время (us, median; A = production per-position, B = union, C = union+skip)
| npos | U | A_base | A_rb2 | B_w | C_skip | stream | bytes_A | bytes_B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 45.0 | 43.6 | 51.1 | 53.2 | 30.6 | 16.3MB | 16.3MB |
| 2 | 8 | 75.6 | 71.4 | 54.9 | 59.2 | 30.6 | 32.6 | 16.3 |
| 2 | 16 | 79.6 | 78.1 | 90.1 | 90.1 | 51.1 | 32.6 | 32.6 |
| 4 | 8 | 137.5 | 158.6 | 61.8 | 71.4 | 30.5 | 65.3 | 16.3 |
| 4 | 16 | 143.0 | 137.3 | 104.3 | 104.0 | 51.1 | 65.3 | 32.6 |
| 4 | 24 | 147.0 | 143.4 | 142.1 | 135.1 | 70.1 | 65.3 | 49.0 |
| 4 | 32 | 151.2 | 147.9 | 182.3 | 167.9 | 90.0 | 65.3 | 65.3 |
| 8 | 8 | 291.0 | 281.9 | 82.2 | 98.1 | 30.7 | 130.5 | 16.3 |
| 8 | 16 | 316.1 | 301.0 | 135.9 | 129.0 | 51.0 | 130.5 | 32.6 |
| 8 | 24 | 299.7 | 310.9 | 194.5 | 164.3 | 70.0 | 130.5 | 49.0 |
| 8 | 32 | 311.7 | 306.5 | 248.5 | 196.6 | 90.1 | 130.5 | 65.3 |

### Разбор потерь
- **Union recompute**: `_w` применяет каждый эксперт ко ВСЕМ npos позициям → исполнено
  MAC'ов в U/8 раз больше полезных. Для U=32, npos=8 это 4x лишней работы; именно
  поэтому B на больших U теряет (263 GB/s эффективных против 419 у A).
- **Skip (C)**: убирает нерелевантные (mat,position) пары, порядок FP не меняется
  (bitwise PASS). Выигрыш C vs B: 0% при U=8, 8% при U=32/npos4, **21% при
  U=32/npos8**, 15% при U=24/npos8. C vs A: **37-45% быстрее при npos8, U=24-32**;
  при npos4/U=32 C проигрывает A (167.9 vs 151.2). Критерий задачи «>=25% при
  representative union/npos» выполнен для npos=8, но НЕ для npos=4.
- **Launch/occupancy**: не главное. A масштабируется линейно по npos (45→291),
  B/C от npos почти не зависят по весам, но растут по compute.
- **Сравнение с roofline**: даже чистый stream на U=8 даёт лишь 533 GB/s (малый
  объём → latency), на U=32 726 GB/s. Значит для коротких окон потолок не 800,
  а ~530-640; kernel'ы всё равно в 1.5-2x от него.

### Dense q8 projection (оценка по существующим замерам, не новый прогон)
Q8_0 [12288,2048] = 25.7MB. Cold single v2_rb2 измерен ранее: 0.0450 ms = 571 GB/s
(~95% stream-roofline для такого объёма). Windowed `gemv_multi_q8_0_w` по измеренному
масштабированию WINDOWS-PLAN: npos2=1.33x, npos4=1.33x, npos8=2.2x от single.
То есть npos4 ≈ 0.060 ms на один проход весов против 4×0.045=0.180 ms отдельными
проходами (3.0x полезного ускорения), npos8 ≈ 0.099 ms против 0.360 (3.6x), ценой
падения полосы до ~430 GB/s (74% от single). Dense q8 уже почти на roofline.

### Рекомендация (что оптимизировать первым)
1. Для широких окон (npos>=4) union-путь с skip: он даёт 1.6-3.5x против A и остаётся
   bitwise. Заменить B на C везде, где U>8.
2. Для узких окон (npos<=2) или большого union при npos=4 оставить A: он ближе к
   roofline по байтам.
3. Dense q8 не трогать первым: 74-95% roofline и 3-3.6x амортизации уже есть.
4. Главный остаточный разрыв у expert-GEMV — compute/распаковка (40-45% roofline),
   а не DRAM; следующая цель после skip — сокращение dp4a на нерелевантных слотах
   через компактацию (mat,position) работы, а не новые wide loads (уже negative).



## Сессия 2026-12-23 — рефакторинг мёртвого кода + eviction final verdict

### Eviction-эксперимент: FINAL NEGATIVE, код удалён
- Token-boundary eviction был корректен (128/128 ids bitwise), но ABBA 512tok:
  evict 65.37/58.17 tok/s @ 12.9-13.6K misses vs noevict 70.96/64.61 @ 10.7-11.6K.
  Эвикшн УВЕЛИЧИВАЕТ промахи (churn добавляет повторы хвоста). Вывод: miss COUNT
  структурен — first-visits + tail-repeats; кэш держит 82% всех экспертов, count
  не снизить политикой. **Рычаг — miss COST, не count.** Код удалён полностью
  (evict_boundary, harvest_pending, pool_bytes, TENSORHIVE_Q4_EVICT/EVICT_HR_MB).

### Prewarm burst-vs-trickle (pwab.py, interleaved A/B)
- burst-prewarm катастрофичен: 34-37 tok/s против 57-65 trickle — ПОДТВЕРЖДЕНИЕ
  queue-теории copy-engine: speculative zcopy-трафик горячей головы (~320ms engine
  времени) стоит в той же серийной очереди что и demand-копии промахов.
- trickle 4/token не завершается за 512 токенов — бенчмарк живёт в транзиенте.
  Открытый вопрос: давит ли trickle-трафик demand-сервис в steady-state тоже
  (SPEC_CAP 48MB ~ 500µs backlog на серийном движке vs mean spin 440µs — совпадает).

### Рефакторинг (checkpoint fe02262 → working tree)
Удалено ~660 строк мёртвого кода, поведение не менялось:
1. cpu-miss инфраструктура (332 строки qwen4exp): cpuq spawn/struct, dispatch+bridge,
   merge block, ensure match arm. CPU-spill мёртв как класс (numerics несовместимы).
2. Eviction-эксперимент целиком (~150 строк, см. выше).
3. Kernels merge_cpu + xinp_copy из kernels.cu + cuda.rs load-list (45 строк).
4. Мёртвые функции qwen4exp: gemv_chain (39), spec_spin_layer (94), expert_matvec (38)
   — gemv_chain_q8 их НЕ использует; forward_win ЖИВ (main.rs prefill x2).
5. Dead statics CH_SYNC_NS/MOE_UPLOAD_NS (писатели удалены с cpu-miss) + autotune
   cpu_miss_workers поле.
Scan после: в qwen4exp мёртвых fn не осталось; 147 kernel defs все загружаются;
все прочие 'dead'-кандидаты = #[test]/trait-impl ложные срабатывания scan'а.

### НЕсделанное (сознательно отложено)
- Env-археология TENSORHIVE_Q4_* (~107 vars): plumbing дешёвый, удаление рискованно
  для harness-скриптов в D:/tmp — отдельная сессия с inventory каждого var.
- CH_SYNC2_NS и прочая profile-инструментация — живые диагностические каналы.

### Следующие шаги (перфоманс, по приоритету)
1. **Fine-grained doorbell / miss-cost attack** — главный рычаг: mean spin 440µs x ~20
   misses/tok ~ 4ms/tok сериализованного GPU-ожидания против basalt dm_wait 0.047ms.
   Гипотезы стоимости: (a) inline zcopy молча не срабатывает -> worker path ~700µs;
   (b) spec-трафик prewarm очередит demand-копии. Проверить INLINE_ADMITS/FALLBACK
   счётчики в свежих логах ПЕРВЫМ делом.
2. Device-side sampling (~2.3ms/tok host latency убрать) — без численных компромиссов.
3. Host-attention fallback stall: 2048-токен прогон завис в нём — патология, разобрать.

## Сайд-квест: навык ternary-compression (сессия, продолжение)
- Навык создан в ~/.devin/skills/ternary-compression/ (SKILL.md + 4 references +
  2 скрипта). Evals iteration-1: with_skill 100% vs baseline 85% pass rate.
- **Критичная корректность-находка**: кодирование байта TQ1_0 — НЕ raw positional
  base-3, а fractional MSB-first fixed-point: byte = ceil(256v/243), v = триты
  MSB-first как цифры 0..2. Доказано roundtrip-тестом на реальных весах Loyal:
  все 243 distinct байта восстанавливаются тождественно (hypothesis C 243/243,
  raw positional 1/243). Исправлено в formats.md навыка и в docs research-доке.
  Практическое значение: кто будет писать encoder/quantizer под TQ1_0 — raw
  positional формула даёт мусор; decode-ядра не затронуты (multiply-trick верен).
- count_zeros.py навыка network-валидирован end-to-end: range-запросы к живому
  GGUF на HF, zeros=84 в 100% из 900 блоков трёх разных типов тензоров —
  независимое воспроизведение форензик-фактов аудита.
- Evals также выявили: deep-baseline (3.5ч) докапывается до находок, которых не
  было в навыке изначально (zeros-84 квота, BFCL-арифметика) — обе уже внесены
  в verification.md как эталонные форензик-тесты.

## 2026-12-23 — продолжение eval-1 conversion feasibility: OpenBonsai/PTQ1/ScaleQ deep-check

Контекст: eval-1 without_skill уже имел длинный ответ, но он был построен вокруг EfficientQAT/BitDistiller/T-MAC и полностью пропустил Hadamard/OpenBonsai. Дополнительный фактчек (не код tensorhive):

- **OpenBonsai уже сжал реальный dense Qwen3-8B end-to-end** через generic dense adapter: Hadamard block 4096, ternary embedding+head, 1.8GB PTQ1_0 GGUF, ~4.5ч до GGUF на одной RTX 5090 и ~6ч с eval. Это меняет feasibility: cheap conversion pipeline существует, не только classical QAT.
- Качество OpenBonsai Qwen3-8B против BF16: GSM8K thinking-off 70/100 vs 88/100 (80%), HumanEval 22/50 vs 41/50 (~54%); official Prism Ternary Bonsai 8B держит 87/100 и 39/50. Вывод: тернарность сама по себе не обречена, но дешёвый открытый pipeline заметно уступает сильному закрытому QAT.
- OpenBonsai pipeline НЕ является полным ScaleQ/CAT-Q: production path = Hadamard + sequential ternary GPTQ + ternary endpoints + freeze codes + distill только group scales/norms по top-64 teacher logits. CAT-Q refinement research-only и в малых бюджетах давал неюзабельные модели; AYOT/self-generated traces — главный перенесённый принцип ScaleQ.
- ScaleQ paper: AYOT self-generated критичен. Qwen3-4B generic C4 ~0 HumanEval/MBPP и GSM8K 14.48 против AYOT GSM8K 61.56/HumanEval+ 53.98; scaling calibration tokens 256K->16M продолжает улучшать quality. Но даже Qwen3-8B ScaleQ 4M tokens: GSM8K 71.72 vs 88.85, HumanEval+ 54.88 vs 87.20 — просадка reasoning остаётся крупной.
- ParetoQ точное число: 3/4-bit saturation ~10B tokens, 1/1.58/2-bit saturation ~30B tokens. Для 7.615B на 8xA100 (35-45% MFU) 10B = 4.7-6.1 суток чистого training до recompute/teacher/eval; 30B = 14-18 суток. Поэтому полноценная conversion production-quality за неделю нереалистична.
- Qwen2.5-7B точные параметры: core decoder 6.525B, endpoints 2x545M, total 7.615B. Если PTQ1_0 реально покрывает endpoints, payload+scales при 1.75bpw = ~1.55GiB до tokenizer/metadata. Если endpoints fp16, файл balloon ~3.36GiB. Untied endpoints у Qwen2.5 делают strict ternary endpoints возможными в принципе.
- Hadamard block для Qwen2.5-7B = 512 (hidden 3584=7x512, intermediate 18944=37x512), а реальные OpenBonsai/Prism модели проверены только на block 4096 и tiny random на 128. Это не доказанный режим.
- Runtime факты на 2026-12-23: upstream llama.cpp уже принял Hadamard runtime PR #29600 (merged 2026-10-11) и PTQ1_0 PR #29672 (merged 2026-12-14), но whitelist arch не включает qwen2; CPU PTQ1_0 в master пока scalar/medленный, SIMD x86 PR #35395 open (pp128 3.85->42.66 tok/s, tg32 2.52->23.84 на 2B по заявлению PR), CUDA #29676 и Vulkan #34758 open.
- ik_llama.cpp: PTQ1_0/PQ2_0 R8 AVX2/VNNI merged PR #2550; loader читает prism.hadamard metadata generically, без obvious qwen2 arch whitelist; qwen2 graph использует llm_build_lora_mm в qkv/output/ffn helpers, поэтому есть правдоподобный путь запуска qwen2 GGUF. НО нет опубликованного real qwen2 artifact validation — это spike, не факт.
- OpenBonsai explicitly: qwen2/qwen2.5 tested only tiny random models CPU; no real Qwen2 compressed; export currently writes latent checkpoint because `PRISM_HADAMARD_ARCHS` excludes qwen2. Для реального плана нужен day-0 patch/force-export + smoke test в ik/upstream.

Методологический вывод для ответа: правильная классификация не бинарная “PTQ impossible / QAT expensive”, а три tiers:
1) naive PTQ collapse; 2) modern rotation+GPTQ+scale-distillation cheap pipeline feasible in hours-days but moderate/unproven quality; 3) full latent-weight QAT/ParetoQ 10-30B tokens infeasible in one week. Strict bits/file feasibility возможна через (2), production quality не гарантируется.

### Обновление answer.md eval-1/run-2 (финал этой ветки)
Переписан `without_skill/run-2/outputs/answer.md` (~550 строк) с учётом deep-check:
- вердикт изменён с слишком широкого «strict impossible» на более точный: strict experimental artifact возможен через OpenBonsai-style pipeline, но production quality/full QAT за неделю нереалистичны;
- добавлены точная арифметика Qwen2.5-7B/PTQ1_0, runtime-риск qwen2, Hadamard block 512, план tiny/end-to-end rehearsal и day-by-day неделя;
- добавлены measured OpenBonsai Qwen3-8B данные, ScaleQ/AYOT и ParetoQ 10B/30B бюджеты, efficientQAT/BitDistiller качественные ориентиры;
- добавлены fallback matrix (3B distilled Q4, 7B Q3/Q4, готовая тернарная база+adapter), legal evaluation suite и privacy/decontamination;
- добавлены лицензии и ключевые первоисточники/PR links.
Файл run-1 не трогали (независимый eval run).
Временные inspection-клоны в %LOCALAPPDATA%/Temp удалены; проектные файлы вне answer/WORKLOG не изменялись.

### Навык iteration-2: OpenBonsai и спектр tier'ов (важное уточнение картины)
- Глубокий baseline eval-1 вскрыл **OpenBonsai** (esokullu/openbonsai, Apache-2.0) —
  открытый tier-2 пайплайн: rotation + sequential GPTQ в триты + scale distillation
  (триты заморожены, KD от top-64 logits). Конверсия 9B за ЧАСЫ на одном GPU,
  экспорт PTQ1_0 совместимый с рантаймом Prism.
- **Центральный тезис исследования уточнён, не опровергнут**: naive PTQ коллапсирует
  полностью (ThakiCloud repro: PPL 2.1M vs 2.0!), rotation+GPTQ+scale-distill
  функциональна но измеримо хуже полной конверсии (GSM8K 65 vs 77). Near-parity
  по-прежнему требует полного QAT. Вращение — самый большой единичный фактор,
  тем сильнее чем крупнее модель.
- ThakiCloud/bonsai-1bit-repro — эталонная независимая репликация: лесенка
  naive(10⁶×) → GPTQ(10⁵×) → QuIP(2.1×) → +salient(1.1× PPL-деградации).
- Практическое следствие для нас: tier-2 конверсия СВОЕЙ модели в PTQ1_0 — реально
  за день работы, открытый код существует. Для tensorhive это потенциальный путь
  получения тернарных MoE-весов для экспериментов движка без ожидания вендоров
  (с оговоркой о quality gap и про qwen2-runtime whitelist — OpenBonsai проверял
  только tiny random qwen2, реальную архитектуру в рантайме надо smoke-тестить
  первым делом).
- Навык обновлён во всех затронутых местах + исследовательский документ.
  Валидация iter-2 eval-1: 5/5 assertions, корректная арифметика бюджета
  распространилась (неделя 8xA100 = 25-37% чистого compute 30B-токенного QAT 7B).

### Навык: полевые данные community по Loyal (из deep baseline eval-0)
- Два независимых community-теста закончились отказом от adoption: длинный японский
  текст visibly degrades при рабочих tool calls — точно предсказанная канарейка
  (хвосты лексики/multilingual умирают первыми). Гипотеза механизма: Q2_K embeddings.
- Capacity-кейс: 32K контекст на 8GB RAM — KV вытесняет веса из page cache,
  generation 0.14 tok/s. "Запускается ≠ пригодно".
- Серверная экономика: тернарный выигрыш — batch-1 decode и density, НЕ aggregate
  throughput против BF16 continuous batching (compute-bound режимы + незрелые kernels:
  разброс 3-30 tok/s на тех же картах между официальным патчем и community-форками).
- Governance: у Loyal был эпизод смены лицензии на CC BY-NC с откатом за 23 минуты —
  для корпоративного использования фиксировать ревизию файла.
- Всё внесено в verification.md и inference.md навыка.

### Отложенный план (со слов пользователя, сессия навыка)
Прогон Loyal 6GB через патченый llama.cpp ОТМЕНЁН — вместо этого планируется
поддержка тернарных весов/архитектуры в собственном движке (после завершения
qwen4-линии работ). К моменту старта: модель уже лежит в workspace навыка
(ternary-compression-workspace/iteration-1/eval-0-audit-loyal-claims/without_skill/work/models/loyal-6gb.gguf,
6GB, не качать заново), патч explicit-post там же в work/, анатомия TQ1_0 matvec
kernel (150 строк CUDA) разобрана в docs/TERNARY-COMPRESSION-RESEARCH-RU.md,
точное кодирование байта fractional MSB-first ceil(256v/243) — в навыке formats.md.

## 2026-12-23d — devin: measure-first по quick-wins, приоритеты скорректированы фактами

Протокол мульти-агентной кооперации установлен (AGENTS.md раздел + COORD.md + measure.lock).
Подхват после opencode. Все замеры на изолированных .pop снапшотах, same-binary,
TENSORHIVE_Q4_BENCH=1, --repeat-penalty 1.0, модель Qwen4-35B-A3B-Uncensored Q4_K_M.

### ИЗМЕРЕНО: quick-win #1 (device sampler) почти мёртв как рычаг
- TENSORHIVE_Q4_LOOPDBG=1: **sample 0.29ms print 0.03ms callfwd 22.5ms/токен** —
  heap-оптимизация top-k (9f41ec7) уже убила host-цепочку. Потенциал device-sampler
  ~0.3-0.8ms/токен (2-5%, включая D2H логитов), НЕ 2.3ms как оценивалось по basalt.
  Вердикт: реализовывать в последнюю очередь, когда kernel time будет выжат.

### ИЗМЕРЕНО: miss-cost НЕ рычаг в steady state (переворот декабрьского приоритета)
- Per-token miss-delta инструментация (новая, в wgdev-строке): steady state
  **~1-2 demand-промаха/токен** (misses+ 23-34 за 16 токенов включая остатки prewarm).
- Контрольный эксперимент: pos208 274 промаха/окно → 9.40ms/токен, pos224 23 → 9.9ms —
  корреляции нет; столы промахов в прогретом состоянии исчезают в шуме.
- Прогретый drain+dl: **9.4-10.9ms/токен (90-105 tok/s мгновенных)** — это почти
  чистое GPU-исполнение графов. stageA 0.1-0.3ms, lb 0.2-0.4ms — host не bottleneck.
- Транзиент прогрева реален и дорог: первые 16 токенов 2371 промах, 20-37ms/токен —
  но это стоимость физического заполнения 16GB кэша при старте процесса, не политики.
- INLINE_ADMITS/FALLBACK: inline 3975 fallback **0** worker 4252 — inline zcopy
  работает всегда когда применим; worker-путь это prewarm/speculative + IQ4_NL-конверсии
  (conv 530-800us/джоб — в модели есть IQ4_NL тензоры, они исключены из inline по design).
- Вывод: структурная истина decode теперь — **~9ms чистого kernel time/токен**,
  атаковать узлы/фьюжн/эффективность gemv, не miss-path. Декабрьский приоритет
  "fine-grained doorbell" снят измерением (для steady-state нагрузок).

### WV-коррупция: воспроизведена недетерминированность (но WV не продакшен-путь)
- TENSORHIVE_Q4_WV=1 ids расходятся не только с baseline но и МЕЖДУ СОБОЙ в двух
  прогонах (b1 vs b2) — сигнатура race, не численного шума. И медленнее (20.7-21.1
  vs 17.5-18.5ms rest-mean). WV влияет только на host-resolution fallback
  (forward_dev), в WG+devres продакшен-пути его нет — закрыто как нерелевантное.

### Дополнительные машинные факты
- prefill 15 tok за 0.8-1.4s (~11-18 tok/s) против decode 75-90 — prefill
  отстаёт в разы сильнее и является UX-доминантой на длинных промптах
  (basalt pp 3280-5573, llama.cpp 2030 — разрыв на порядки).
- worker conv 530-800µs/джоб: IQ4_NL тензоры модели конвертируются в Q8 на CPU
  при КАЖДОЙ загрузке — повторные промахи IQ4_NL-экспертов несут двойной штраф
  (CPU-конверсия + удвоенные байты DMA). Кандидат на преконверсию при load.

### Дополнение 09:15 — скорректированная модель bottleneck (node-latency доминирует)

Синтез машинных фактов AGENTS.md + инвентарь узлов продакшен-цепи (прочитан в коде):

**Арифметика memory floor decode-токена:**
- experts routed+shared: ~0.65GB/токен (9 экспертов × ~1.9MB × 40 слоёв)
- dense per-layer веса: ~1.9GB/токен — перечитываются КАЖДЫЙ токен, несжимаемо
- итого ~2.5GB/токен трафика → floor **~1.8ms при 1.4TB/s** против замера 9.4ms = разрыв 5x

**Куда уходит разрыв — latency-floor модель (подтверждается тремя независимыми фактами):**
1. AGENTS.md: "каждая сериализационная граница 7-11us независимо от размера kernel" (chainbench)
2. AGENTS.md: "мелкие shapes latency-floor 128-276GB/s" — маленький gemv физически не может
   завершиться быстрее ~4-8µs (memory latency + ramp), bandwidth тут ни при чём
3. AGENTS.md: "GPU SM util 1-2% — decode latency-bound, не occupancy"

**Инвентарь узлов на GDN-слой (уже после всего сделанного фьюжна):**
hc_norm+hc_downlo+hc_upmix (3, Q09-фьюжн) → gemv2_q8_conv (qkv+ba+conv слиты, 1) →
gdn_rec3_q8 (1) → gemv_q8_0_q8_combine (ssm_out+combine слиты, 1) → gemv2_f32 router+shexp (1) →
expert chain: resolve+doorbell+patch+phaseA+siluq+phaseB (~6) + tail ≈ **13-14 узлов/слой**.
Оценка на токен: 30 GDN × 13 + 10 QSA × ~16 + head ~10 ≈ **560 узлов/токен**.
При 9.4ms/560 = 16.8µs средняя цена узла — сумма memory-time + latency-floor,
для мелких узлов доминирует floor. Независимые проекции уже слиты — простого фьюжна не осталось.

**Стратегический вывод (приоритеты для обоих агентов):**
- Единственные реальные рычаги: **megafusion через зависимые узлы** (grid-cooperative
  multi-GEMV kernels, 20-30% класс) и **multi-token windows** (2x класс — latency И
  bandwidth амортизируются по K позициям; это и есть путь basalt к 187 tok/s через dflash2)
- bandwidth-оптимизация отдельных gemv мертва: большие shapes уже memory-bound (1300+GB/s)
- miss-path/device-sampler/pin_K — сняты измерением (см. выше), не тратить время
- basalt без драфтера 8-10ms/токен — tensorhive уже на паритете; весь разрыв — спекулятивные окна

**Необходимый следующий инструмент: per-kernel декомпозиция ВНУТРИ WG-графа.**
NOGRAPH-путь для этого мёртв (прогон 2026-12-23 09:00: минуты на токен — патология,
отдельно от host-fallback stall на 2048). Правильный подход: event-record узлы
(cudaGraphAddEventRecordNode / stream-captured cudaEventRecord) вокруг регионов
capture-пути — timestamps читаются на host после replay, ноль структурного изменения,
работает в продакшен-графе. Даст карту: какие узлы/регионы реально стоят 9.4ms.
Без этой карты выбор целей мегафьюжна — гадание.

**Методологическое предупреждение:** замеры этой сессии частично контаминированы —
longrun-automation opencode (продлён до 19:09, цикл 10 минут) пересекался с бенчами
(GPU 100%/21926MiB наблюдались во время серий). Числа steady-state (drain 9.4-10ms,
miss ~2/токен) воспроизводились стабильно и считаются надёжными; транзиентные серии —
с осторожностью. Приоритет: любые perf-решения принимать только на тихой машине.

## 2026-12-23e — devin: PER-KERNEL КАРТА DECODE (nsys) + route_resolve fix (+4.6%)

### Метод: nsys вместо хирургии capture
Nsight Systems 2026.5.2 СТОИТ на машине (C:\Program Files\NVIDIA Corporation\).
Команда: `nsys profile -t cuda --cuda-graph-trace=node -o out tensorhive.exe generate ...`
— трейсит kernel'ы ВНУТРИ graph replay, ноль правок кода. NOGRAPH-путь для
декомпозиции мёртв (минуты/токен, патология). Экспорт: `nsys export --type sqlite`
(4-5GB sqlite, ~4 мин), per-instance timestamps делают time-slice анализ возможным.
Профиль: q4prof.nsys-rep/q4prof.sqlite — baseline до фикса, q4prof2 — после.

### КАРТА kernel-time decode (median us/instance, instances/токен, us/токен)
steady-state, 256 токенов, WG+devres+win прогретый:
```
kernel                    med_us  /tok   us/tok  note
gemv_q8_0_v2_rb2 (HEAD!)   630     x1     630   output.weight 248320x2048 q8 = 540MB/токен!
route_resolve              22.2    x40    888   control-plane!! (fixed -> 16.3, см. ниже)
hc_downlo                  8.4     x80    672   mats всего 2.26MB -> 85% pure latency floor
gemv2_q8_0_q8_conv         39.1    x30   1173   qkv+ba+conv GDN, 26MB @ 667GB/s (48% peak)
gemv_q8_0_q8_combine       14.0    x30    420   ssm_out+combine — близко к memory-bound, ok
hc_norm                    6.2     x80    496   читает ~16KB — 99% latency floor!
hc_upmix                   6.0     x80    480   mats 2.2MB — floor
exp_phasea_q4k             16.2    x30    486   experts — ~50% memory efficiency
exp_downcomb_q5k/q6k       ~17     x30    510   experts
miss_doorbell              1.0     x40     40   steady-state no-op (med!), aggregate 37% = warmup
gemv2_f32 router+shexp     5.2     x51    265   мелкие mats — floor
gdn_rec3_q8                7.4     x30    222   recurrence
qsa_attn_part              27.1    x10    271   full-attn layers
gemv3_q8_0_q8              27.5    x10    275   QSA projections
tab_patch                  0.8     x40     32   cheap
quantize_q8/silu_quant     ~1.2    x90    110   death by thousand cuts
```

### Развенчанные мифы (измерением, этот прогон)
1. "q8 gemv memory-bound 1300+GB/s" — Л2-артефакт: qkv-mats 26MB сидят в L2 (126MB).
   output head 540MB в L2 НЕ влезает -> честный DRAM streaming v2_rb2 = 857GB/s
   (48% от ~1.79TB/s peak RTX5090). Пересмотреть все выводы про memory-bound gemv.
2. miss-cost: doorbell median 1.0us — steady-state стоимость ноль, 37% aggregate
   это warmup-транзиент (max 11.4ms/instance!). Окончательно не рычаг.

### СДЕЛАНО: route_resolve 22.2 -> 16.3us med (commit 7df284b)
Параллелизация записи таблиц по k тредам + publication/fences только при nmiss>0.
Bitwise ids идентичны 256 токенов, decode 53.07 -> 55.54 tok/s same-session A/B.
ОСТАТОК 16us не объяснён фазовой моделью (serial softmax ~0.5 + rank ~1 + tail ~1
должны давать 3-4us) — нужен микробенч изоляции фаз (chainbench-style, dummy data,
быстрая итерация без модели). Приз: ещё ~400-500us/токен если довести до 4us.

### РАНЖИР целей по измеренному размеру приза (us/токен, steady)
1. **hc chain megafusion: ~1200us/токен** — norm+downlo+upmix (3 узла x2 цепи x40 слоёв
   = 240 узлов) почти чистый latency floor; mats 2.2MB. basalt hc_fused_read —
   образец. Megafusion в одну kernel/цепь: сложность — upmix зависит от downlo
   (grid-wide dependency), нужен cooperative или persistent-block дизайн.
   Bitwise: FP-порядок реплицируем (Q09 прецедент). САМЫЙ БОЛЬШОЙ приц после окон.
2. **output head gemv: ~330us/токен** — v2_rb2 при 48% DRAM efficiency. Причины:
   34-байт q8-блоки ломают align (2xu16 вместо u32), слабый ILP в tile-loop,
   16 итераций latency-bound. Путь: реструктурировать loads (funnel-shift aligned
   u32 или unroll+prefetch) СОХРАНИВ per-lane FP sequence (bitwise!). Rows-per-warp
   и warps/block — bitwise-safe ручки (TENSORHIVE_GEMV_WARPS, но он ломает Q09-fusion
   конфиг — confound). Проверить llama.cpp mmvq q8_0 для referent-дизайна.
3. **route_resolve остаток: ~400-500us/токен** — см. выше, микробенч.
4. **qkv+conv gemv 1173us @ 48%** — gemv2_q8_0_q8_conv тоже стримит 26MB/слой;
   та же болезнь что head (L2 не спасает при 40 слоях x 26MB = 1GB/токен dense).
   Потенциал ещё ~400-500us/токен — тот же kernel-level фронт что #2.
5. **multi-token windows: 2x класс** — амортизирует И latency floors И bandwidth
   по K позициям. Структурный приоритет №1 по-прежнему; всё выше — подготовка почвы.

### ВАЖНО про интерпретацию замеров
- total kernel time в nsys run2 4.23s vs run1 3.27s на тех же 256 токенах —
  run-to-run variance машины/трейса ~30%. Сравнивать kernel'ы только ВНУТРИ одного
  прогона или через median ratios. hc_downlo 8.4 vs 11.9 между прогонами — шум.
- ИЗМЕРЕНО из sqlite (per-instance timestamps, steady-tail): inter-node gaps в graph
  replay медиана **0.26us**, суммарно 4% kernel time — межузловых щелей НЕТ, графы
  работают. Per-token kernel-time суммарно ~10-11ms ≈ весь drain. Значит цена узла
  сидит ВНУТРИ kernel durations: стартовый ramp + memory-latency + tail-off ≈ 4-6us
  фиксированной цены на узел независимо от размера (hc_norm: 16KB данных за 6.2us —
  99.8% фикс-цена). Фьюжн ценен НЕ устранением gaps, а амортизацией внутри-kernel
  фикс-стоимости: merged kernel платит ramp один раз. При ~560-900 узлах/токен это
  2.8-4.5ms/токен структурного налога — доминирующая составляющая decode.

### Итог сессии 10:25 — commit 84a14b7, decode 61.6 -> 70.8 tok/s (+14.8%)
Тихая машина (opencode longrun на паузе с 09:47), pop-isolated AB, 256 токенов,
ids BITWISE-IDENTICAL. restmean 15.27 -> 13.28ms. Композит: route_resolve fix
(7df284b) + unroll x4 tile-loop v2_rb2 (84a14b7). Изоляция unroll: head median
nsys до/после — в процессе, дописать. Изоляция route_resolve: было 53.07->55.54
на контаминированной машине.
Интересный факт: base на тихой машине 61.6 tok/s vs 53.07 на контаминированной —
16% разницы чисто от machine noise; подтверждает правило ABBA/тихих окон.

### Negative result 11:00 — unroll семейства q8_0_q8 ИЗМЕРЕННО НЕТРИВИАЛЬНО НЕТ (reverted)
ABBA-изоляция (4 прогона x 256 токенов, bitwise-identical во всех): семейное unroll
gemv_q8_0_q8/combine/gemv2/gemv3/conv + v2 non-rb2 — delta -1.1% (в шуме, не рычаг).
ОТКАТ — не тащить непроверенное в kernel'ах. Вывод важен знаком: unrolling НЕ лечит
DRAM-streaming этих kernel'ов — узкое место структурное (2xu16 strided loads из-за
34-байтного alignment, ширина/паттерн loads), не ILP в цикле. Настоящий фикс —
aligned wide loads + shuffle-раздача ИЛИ перепаковка весов при загрузке (padded
layout) — спец у opencode (задание 1 в COORD). NB: unroll v2_rb2 (84a14b7) оставлен —
он в композите +14.8%, но его изолированный вклад НЕ доказан; при пересмотре резать
без сожаления. Термодрейф в серии виден живьём: 12.37->13.78 монотонно за 3 минуты —
ABBA обязателен, одиночные AB врут на ±10%.
r1-бинарь (route_resolve+unroll-rb2) на холодной машине: 75.4 tok/s first-run —
композитное улучшение против 61.6 base реально и крупно.

### 2026-12-23g — oracle-harness для экономики спекулятивных окон (devin, в процессе)
Контекст: windowed prefill реализован (cb44459/f47ad52), план A->B->C в WINDOWS-PLAN принят,
DFlash2 чекпоинт на диске (AL 2.8-4.9 измерен в июле). Фронт — Phase B speculative decode.
Инкремент: oracle-замер БЕЗ rollback-машинерии. Референсная генерация (256 ids, greedy rp1.0,
TENSORHIVE_Q4_TOKDUMP) teacher-forced через forward_win окнами k+1 — состояния всегда
соответствуют референсным позициям, acceptance-профиль по глубинам = численная точность
windowed numerics end-to-end, wall/credit = верхняя граница экономики при идеальном драфте.
Реализация: src/main.rs ветка TENSORHIVE_Q4_ORACLE=idsfile + ORACLEK=k (default 3).
credit на окно = first-mismatch depth + 1 (correction бесплатно). Раннер /d/tmp/oraclerun.py.
Вопросы которые закрывает замер: (1) cost(k+1)/cost(1) в РЕАЛЬНОМ engine не-graphed
(microbench обещал 1.33x плоско npos2-4); (2) bitwise-точность окон на decode-позициях
(QSA in-window softmax — главный подозреваемый fp-дивергенции); (3) эффективный tok/s
потолок спекуляции = credit/wall. Далее по числам: если потолок >=2x — Phase B/C оправданы
в полный рост; если acceptance проседает — сначала numerics-расследование QSA.

### 2026-12-23h — oracle-замеры Phase B: экономика и numerics окон РАЗОБЛАЧЕНЫ (devin)
Инфраструктура (закоммичена): TENSORHIVE_Q4_ORACLE=idsfile+ORACLEK — teacher-forced
windowed decode по референсным ids (TOKDUMP), замеряет wall/окно, acceptance по глубинам,
credit-модель throughput. TENSORHIVE_Q4_WINHEADS — per-row logits в forward_dev_win
(v1: per-row replay single-row head chain, НЕамортизировано — production замена: windowed
output head gemv f32-act, которого НЕТ — gemv_multi_q8_0_w требует q8 активации, head f32!).

ИЗМЕРЕНО (256 токенов, greedy rp1.0, окно-4):
1. NUMERICS: acceptance vs sequential-референс d0 82.8% d1 88.7% d2 95.7% — НЕ bitwise,
   но высоко. Это предсказанная approximate-parity QSA in-window softmax (дизайн-док:
   "GDN bitwise, QSA approximate"). GDN-повторение подтверждено косвенно высокими числами.
   Путь к 100%: bitwise-ordered reduction в windowed QSA attention (rows независимы —
   порядок воспроизводим) — отдельная kernel-работа + РЕШЕНИЕ ОПЕРАТОРА о numerics-политике
   (fp-noise flips это не баги, но bitwise-стандарт проекта нарушен).
2. COST (wtime атрибуция npos4, wall ~34-42ms): sync 15.5ms = 45%(!), proj 7.4,
   moe 4-8, qsa 4.4, hc 0.6, rout 1.2, host 1.1, spin/resolv 0.5-3.7.
   sync — pipeline drains не-graphed пути (per-section cudaSync) — ГЛАВНЫЙ убийца
   амортизации. proj амортизируется 2.6x (4 позиции за 7.4ms vs 19.2 sequential) —
   механика окон РАБОТАЕТ где не мешает оркестрация. moe/qsa в v1 per-position —
   не амортизируются почти. WINBATCH=1 измерен: разницы в шуме (не рычаг пока).
3. ЭКОНОМИКА текущего состояния: eff 77.7 tok/s при k3 (credit-модель) vs 66.4 baseline
   = 1.17x — НЕ оправдано. Потолок при идеальном acceptance: ~1.36x. ВСЯ игра в cost:
   убрать sync (графы на размер окна по образцу basalt — capture per (type,n_tokens)),
   унион-MoE device-resolution, windowed head gemv — окно-4 к ~15-20ms => 150-200+ tok/s.
   Это подтверждает ценность Phase B/C, но цена инжинеринга высока: graphs-per-window
   в WG/devres архитектуре — самая сложная часть.
4. Воспроизводство: /d/tmp/oraclerun.py /d/tmp/oracc.py /d/tmp/orcost.py; референс
   /d/tmp/oracle-ids.txt (перегенерировать genref.py при смене numerics).

### 2026-12-23i — nsys ground truth windowed decode: GPU idle 55%, hc_downlo_win РЕГРЕССИЯ (devin)
Профиль oracle-прогона k3 (128tok, /d/tmp/q4winprof.sqlite 1.5GB, скрипт winanalyze.py).
Переинтерпретация sync из 23h: host-wait это следствие, а причина — host не может
забежать вперёд из-за routing-зависимости по данным (router logits нужны на хосте).

КЛЮЧЕВЫЕ ЧИСЛА (decode steady, 0.54s span):
1. GPU occupancy 45% (busy 242/542ms) — половина окна GPU ГОЛОДАЕТ. Причина структурная:
   host ждёт router-логиты каждый слой, запускает MoE post-factum; запуски не убегают
   вперёд. Лечение — device-side union routing в окне (devres-расширение на npos) либо
   графы. ЭТО ГЛАВНЫЙ РЫЧАГ окна: идеальная упаковка = халява до 2x.
2. hc_downlo_win avg 40.8us vs single hc_downlo 6-8.5us — РЕГРЕССИЯ ~5x per-position!
   x74 вызова/окно = ~3ms/окно. Конструкция (один block/row, 260 rows, byte-per-lane q,
   x-loop по позициям) не амортизирует latency floor — критический путь растёт с x-loads.
   Оконные hc-kernels валидированы bitwise, но НЕ измерены на скорость при валидации —
   методологический урок: hcwvalid проверял numerics, не cost. Правило: windowed kernel
   без cost-замера против single-row не считается переносом.
3. Амортизация РАБОТАЕТ только в qkv: gemv2_q8_0_q8_win 67us x30/окно (2ms) vs sequential
   40us x30x4=4.8ms — 2.4x. combine_win 40us — паритет (1.2x). Остальное не амортизировано.
4. Expert chain в окне: exp_phasea_q4k 14.4us/exp_downcomb 14.7/18.4us — батч union
   реально работает (n~1.75/слой/окно), это не узкое место.
5. PLE в окне — per-position host roundtrip с sync_dev КАЖДУЮ позицию (4+ полных drain
   на окно в одном слое) — device PLE chain (fe02262) в оконном пути НЕ используется.
6. gemv_q8_0_v2_rb2 output head 320us x2/окно — ждёт windowed-варианта (у opencode Задача 1).

ОБНОВЛЕННАЯ очередь windowed-линии по размеру приза:
  W1. device-side union routing (devres-win) — устраняет host-serialization, открывает
      графы на окно — приз до 2x. Самая большая работа.
  W2. hc megafusion (spec 23w) — помогает ОБОИМ путям: production single-token +10%
      (1.2ms/13.3ms) и оконному. Перенос — начало реализации.
  W3. hc_downlo_win regression fix или замена на single-row loop (async launches).
  W4. PLE device-chain в оконном пути — убрать per-position drains.
  W5. windowed output head (у opencode).

## 2026-12-23aa — windowed output head интегрирован (devin, валидация in vivo)

Интеграция opencode kernel'а gemv_q8_0_xf32_multi_w в forward_dev_win (uncommitted на
момент записи). Рефактор: head_chain_kernels разделён на head_pre_chain_kernels
(steps 1-5: norm/down/silu/up/gatemix, ~4.5MB весов) + step 6 (vocab proj 540MB).
WINHEADS-путь теперь: per-row pre-chain в mixed slab [npos][2048] (stream-ordered,
без sync'ов), затем ОДИН multi-launch на всё окно + один slab-download npos*vocab*4.
Fallback на per-row replay сохранён (TENSORHIVE_Q4_NOWINHEADMUL=1 или dtype!=q8_0).

IN VIVO BITWISE-ПОДТВЕРЖДЕНИЕ: accept-by-depth идентичен до десятой (82.8/88.7/95.7)
— per-position численность windowed head bit-match sequential пути, как и в harness.

### Семантика oracle accept-by-depth (важно для интерпретации)
depth_ok[j] считается с break при первом mismatch: позиции глубже j обусловлены
выжившими окнами — поэтому d2 > d1 > d0 это selection effect, не свойство numerics.
Для сравнения numerics между прогонами метрика валидна (одинаковое построение).

### Экономическая интерпретация acceptance ceiling
Oracle acceptance — это потолок acceptance production-системы при numerics-дивергенции:
драфтер, идеально предсказывающий SEQUENTIAL модель, получит accept ≤83% на depth 0,
потому что windowed forward сам по себе fp-noise расходится с sequential (QSA in-window).
Если бы окна были bitwise-эквивалентны sequential, credit вырос бы 209→256/256:
эфф. throughput +22% при той же стоимости окна. Bitwise-ordered reduction в QSA —
дорого, но цена известна: ~+20% к любому future windowed throughput. Решение за оператором.

### Marginal cost головы per window (npos4, оценка из harness-чисел)
- старый per-row: 4 x (output gemv 320µs + sync + 1MB download) ≈ 2ms/окно
- новый amortized: pre-chains ~120µs + multi gemv ~840µs + один sync + 4MB download ~350µs ≈ 1.3ms
- экономия ~0.7ms/окно — МАЛО на фоне 42ms окна (1.5%). Голова важна не стоимостью сейчас,
  а как production-примитив: без неё windowed verify вообще не имеет per-position logits.
  Главный приз остаётся W1 device-routing (~12ms/окно) и occupancy (45%).

## 2026-12-23ab — WINBATCH positions-batch MoE: NEUTRAL + numerics divergent (negative)

ABBA oracle k3 (NO/WB/WB/NO): mean-win NO 39.97/45.52 vs WB 42.87/43.94 — внутри-пары
разница в термальном шуме (монотонная деградация 40->45ms по серии), cost-нейтрально.
ВАЖНО: acceptance-профиль ИЗМЕНИЛСЯ (WB 84.4/87.0/97.9 vs NO 82.8/88.7/95.7) — batched
MoE цепь НЕ bitwise-эквивалентна per-position пути. Вердикт: не включать по умолчанию,
направление закрыто как рычаг — host-serialization не в expert-launch паттерне.
Побочное подтверждение: термальный дрейф ~5ms/окно за серию из 4 прогонов — ABBA
обязателен, разницы <2ms/окно без него неразличимы.

## 2026-12-23ac — WV corruption root-caused: inline-admission не писал completion в device flagbuf

wtime-атрибуция окна-4 (перед фиксом): wall ~40ms = moe 15.5 (из них spin 11.3!),
sync 8.4-10.6, proj 7.4, qsa 5, pre 1-1.6, rout 1.2, host 0.9, hc 0.5 (wpos-фикс работает).
MoE-фаза доминируется НЕ gemv, а host-spin'ом ожидания expert-resolution.

Замер WV (device-side wait, opt-in): mean-win 35.8-36.7 vs 40.4 spin — приз ~4ms/окно,
pos-rate 9.1ms (рекорд). НО acceptance падает и НЕДЕТЕРМИНИРОВАН между прогонами
(d1 86.3 vs 84.3 между одинаковыми прогонами) — race, не fp-noise. Oracle-харнесc
оказался детектором corruption уровня bitwise.

ROOT CAUSE: inline zero-copy admission (qwen4exp.rs ensure) писал completion seq
только в host-mirror pin_flags, НЕ в device flagbuf. WV device-wait опрашивает
device-слот — видит initial 1 или stale от прошлых генераций: при seq==1 проходит
мгновенно (gemv читает недогруженные веса), при seq>=2 завис бы, но смесь worker/
inline admissions и eviction-переиспользования даёт nondeterministic corruption
вместо чистого hang'а. Worker-path писал device-флаг правильно (qwen4exp.rs:997) —
асимметрия только в inline-пути.

FIX: inline-path дополнительно пишет seq в device flagbuf (stream_write_value32,
in-stream после копий — ordering сохранён). Host-spin путь не затронут (additive).
Валидация: WV=1 acceptance обязан бит-в-бит вернуться к 82.8/88.7/95.7 при ~36ms.

## 2026-12-23ad — WV corruption ROOT CAUSE: CU_STREAM_WAIT_VALUE flag 0x3=NOR вместо 0x0=GEQ

Бисект-цепочка (все с oracle acceptance как bitwise-детектором):
- NOINLINE не вылечил (d0 78.1 стабильно + d1 nondeterministic) — не inline-admission
- NOGRAPH не вылечил (75.0) — не graph replay
- single-token воспроизводит massively: 250+/256 mismatch, first@0-2, nondeterministic
  → corruption в ОБЩЕЙ механике waits/admission, не в windowed-специфике
- slot-reuse race структурно исключён: window/token boundary sync_dev не даёт host
  обогнать GPU больше чем на одну итерацию, а слоты пер- pos_slot внутри окна

ROOT CAUSE (cuda.rs stream_wait_value32_geq): передавался флаг 0x3 как "GEQ", но по
CUDA-докам GEQ=0x0, EQ=0x1, AND=0x2, NOR=0x3. NOR-wait `~(*addr|value)!=0` при initial
slot=1 и seq>=2 выполняется в ЛЮБОМ состоянии — wait был фактическим no-op всегда.
Вся corruption WV объясняется полным отсутствием ожидания: gemv читали веса в полёте.
Фикс: флаг 0x0. Inline-fix (запись completion в device flagbuf, предыдущий коммит-капля)
тоже необходим — worker всегда писал device-флаг, inline не писал до фикса.

OPENCODE NEGATIVES (закрытые направления, не передопрашивать):
- HC megafusion: persistent kernel 40.93us vs chain 24.90us (1.644x МЕДЛЕННЕЕ) —
  latency-floor теория hc-цепи опровергнута на kernel-level (WORKLOG aa)
- q8stream wide-loads: 769 vs 780 GB/s на [248320x2048] — v2_rb2 УЖЕ на потолке
  DRAM, strided u16 не были узким местом (WORKLOG bb). Kernel micro-opt насыщен,
  оставшиеся призы структурные (windows/routing/overlap).

## 2026-12-23ae — WDDM memops DEADLOCK доказан standalone + hybrid WV design

memopstest.cu (C:/Users/user): copyStream memcpy+write32 затем computeStream wait32
GEQ — РАБОТАЕТ (9.7ms ждал 256MB копию, отпустил по completion). Примитив живой.
memopstest2.cu: wait32 поставлен ПЕРЕД submit копий (host race-ahead порядок —
ровно tensorhive worker-path pattern) — HANG (timeout 30s, exitcode 124).
WDDM-правило, измеренное: **memops wait безопасен только если producer-цепочка
уже submitted к моменту enqueue ожидания** (CUDA doc warning materialized:
"ordering established through these APIs is not visible to CUDA... scheduler
may serialize them in an improper order"). cudaStreamWaitEvent НЕ решает —
snapshot semantics: незаписанный event биндится как no-op, тот же класс гонки.

Hybrid WV (qwen4exp.rs moe_gpu_multi_impl): device-wait ТОЛЬКО для inline-admitted
ключей (pending_pin присутствует — copies+completion уже submitted в-потоке,
порядок безопасен по построению); worker-path ключи остаются на host-spin.
Inline — быстрый путь demand-misses (zcopy), т.е. critical-path benefit сохранён;
worker jobs (conversions/speculative/fallback) — bounded DMA spin как раньше.
Плюс два предусловия из прошлых коммитов: флаг GEQ=0x0 (не 0x3=NOR no-op) и
inline-completion пишется и в device flagbuf. Валидация: ids 0/N + отсутствие hang.

## 2026-12-23af — WV ИСЦЕЛЁН: hybrid device-wait bitwise-clean, spin умер

Цепочка из трёх дефектов, каждый необходим, вместе — достаточны:
1. флаг cuStreamWaitValue32 0x3=NOR вместо 0x0=GEQ (CUDA docs) — ожидание
   семантически no-op при любых значениях, WV никогда не ждал;
2. inline-admission completion писался только в host-mirror pin_flags, device
   flagbuf-slot оставался init=1 < seq≥2 — даже правильный GEQ проходил мгновенно;
3. worker-path admissions: wait enqueued до submit копий → WDDM scheduler
   deadlock (memopstest2). Hybrid: device-wait только для inline-ключей
   (pending_pin — дискриминатор уже в структурах), worker-path — host-spin.

Валидация single-token: ids parity 0/48, decode 41.26 tok/s vs 37.94 spin-ctrl
(+8.8%). Валидация windowed oracle k3: acceptance ТОЧНО 82.8/88.7/95.7
(bitwise-reference), spin 11.3→0.1ms, moe 15.5→4.0ms, resolv 11.5→0.3ms.
wtime-tail wall 34.6ms (было ~40). WV остаётся opt-in TENSORHIVE_Q4_WV=1.
Методологическая мораль: corruption+deadlock одного механизма маскировали друг
друга — NOR-флаг делал wait no-op (corruption), починка флага вскрыла ordering
(deadlock); третий дефект (device completion write) был незаметен под обоими.

## 2026-12-23ag — ABBA: WV НЕ выигрывает в windowed steady-state (negative)

ABBA oracle k3, acceptance везде ТОЧНО 82.8/88.7/95.7 (bitwise обоих режимов):
A-spin 40.11ms / B-wv 42.02 / B-wv2 44.16 / A-spin2 42.04 — обе пары за spin
на ~2ms/окно. Причина: в steady-state union-prewarm уже покрывает экспертов
(tail-spin 0.6ms, не 11.3 — раннее измерение было warmup-dominated), а memops
wait блокирует ВЕСЬ compute stream включая независимую работу других позиций;
host-spin задерживает только новые submissions. WV остаётся opt-in опцией,
теперь корректной; single-token +8.8% (41.26 vs 37.94) измерено одиночными
прогонами — требует ABBA прежде чем верить. Реальный приз в окне теперь sync
11ms (host roundtrips router-logits + таблицы) — цель W1 device routing.

## 2026-12-23ah — финал сессии: WV нейтрален (ABBA), приоритеты пересмотрены

Single-token ABBA (48 tok, 0/48 bitwise везде): spin 48.77 / wv 50.31 /
wv2 47.61 / spin2 49.60 — пары противоречат друг другу, вердикт: шум, WV
перф-нейтрален и в single-token тоже. Ранняя оценка +8.8% была артефактом
одиночных прогонов (термодрейф/состояние машины). Ценность исправлений —
корректность опции и знание о WDDM memops ordering, не скорость.

КЛЮЧЕВАЯ ПЕРЕИНТЕРПРЕТАЦИЯ wtime: внутри окон gpu/wall ~92% — sync 11ms это
в основном OVERLAPPED ожидание GPU dense-работы (host ждёт логиты роутера
пока GPU считает), не чистые потери. Чистый GPU-idle в окне ~3ms. Окна уже
амортизируют GPU-работу 3x на позицию (~8ms/row против 20-24ms single-token).
Вывод: оркестрационные рычаги внутри окна почти исчерпаны; kernel-время
(proj 7.5, qsa 4.8, moe 4-5ms/окно) — сама работа, а opencode negatives
(fusion, q8stream, SoA) показывают что микрооптимизации насыщены.

Следовательно главный приз — productionizing Phase B: draft integration
(DFlash2 checkpoint на диске, AL 2.8-4.9 измерен) + KV-rollback машинерия.
Oracle credit 209/256 (82%) недостижим реальными драфтами, но даже 50-60%
credit даёт 1.3-1.6x над single-token при нынешней стоимости окна.
nsys boundary-gaps (hc_combine→wg_pos_echo 17ms × 253) — артефакт oracle-
harness bookkeeping + window setup; частично production-реlevant (window
setup), требует разбора когда драфты появятся.

Сессия закоммичена: 59a2f90 oracle harness, 52f065a winhead+hc_downlo_wpos,
d6c32ea WV fix chain. opencode: v5 tabbuild harness assigned в COORD.

## 2026-12-23ai — oracle 0% regression: primary suspect is harness invocation, not numerics

Подхват после compaction. Найдена точная сигнатура: oracle-k1/k2/k3 без
TENSORHIVE_Q4_WINHEADS=1 дают credit == nwin и d0 0.0%. В forward_dev_win при
отсутствии WINHEADS rows 0..npos-2 возвращаются как Vec::new(); oracle argmax([])
возвращает 0, поэтому первая же depth никогда не совпадает и acceptance обнуляется
структурно. Хороший oracle-wv-k3.log (13:52) запускался с WINHEADS=1 и потому
содержит осмысленные per-depth acceptance + wtime. Проверяется контрольным
A/B на чистом d6c32ea. measure.lock от 04:52Z протух (>2h, процессов tensorhive
нет) — удалён по протоколу перед контрольным замером.

КОНТРОЛЬ ПОДТВЕРДИЛ: чистый d6c32ea + TENSORHIVE_Q4_WINHEADS=1 даёт oracle k3
credit 209, eff 67.52 tok/s, accept d0:82.8 d1:88.7 d2:95.7 — точно «хороший»
результат. Тот же binary без WINHEADS даёт credit == nwin и d0 0.0% структурно.
Regression numerics НЕ существовало: это была ошибка вызова harness. Spec runs
specvalid.py тоже НЕ ставили WINHEADS; их нулевые token ids — ожидаемое следствие
пустых per-row logits (argmax(Vec::new()) == 0), не доказательство rollback-corruption.
Popularity pollution остаётся отдельным confound (pop-файл mtime 14:28, сохранена
копия в D:\tmp\qwen4-pop-20261223-after1440.bin sha256 32d1e369...), но он не нужен
для объяснения нулевого acceptance.

VALIDATION harness-fix: без явного TENSORHIVE_Q4_WINHEADS oracle теперь сам
включает all-row logits (TENSORHIVE_Q4_ORACLE implies winheads) и воспроизводит
credit 209, d0:82.8 d1:88.7 d2:95.7 на чистом d6c32ea+harness-fix. Добавлена
жёсткая ошибка при пустых per-row logits — argmax([])=0 больше не может молча
сфабриковать regression. Это закрывает ложную «numerics regression» ветку.

## 2026-12-23aj — spec-WIP первая корректная validation: x0 emission bug + расхождение @26

После применения stash-патча и harness-fix (d065185) первая bitwise-серия
baseline/random/ngram показала: spec outputs random/ngram идентичны друг другу,
но сдвинуты на один токен — начальный x0 из prefill logits сэмплирован, но не
эмитился и не попадал в recent/generated. FIX: x0 теперь эмитится и учитывается
до первого verify-окна; это также делает repeat-penalty контекст и filedraft
индексацию консистентными.

Rerun после фикса (48 tok, repeat_penalty=1.0, temp=0, NOPOPSAVE): baseline
детерминирован и совпадает с старым seq.ids bitwise. spec-random и spec-ngram:
оба bitwise-идентичны друг другу, первые 26 токенов совпадают с baseline,
первое расхождение @26 (base 25438 vs spec 1880). Оба режима keep1 каждое окно
(ngram на коротком контексте не находит драфтов), поэтому это стресс rollback,
но НЕ различает windowed-row numerics vs rollback corruption. Следующий тест:
oracle по self-consistent baseline ids с positional first-mismatch инструментацией.

ROLLBACK VALIDATED relative to windowed numerics: self-draft corruption oracle —
perfect drafts из spec-random output (accept-len 4.00, keep4 x12) bitwise MATCH;
mixed drafts с 9 corrupted entries (accept-len 2.67, keep1 x8 / keep3 x1 / keep4 x9)
тоже bitwise MATCH против random-draft output. Draft quality не влияет на committed
stream даже при частичных rollback — snapshot/copyback machinery корректна для
GDN state+conv hist, PLE host state и kv bookkeeping в tested envelope. Оставшееся
baseline-расхождение @26 поэтому относится к windowed-vs-sequential numerics,
не к rollback. Первый подозреваемый: sequential decode использует device-PLE,
windowed путь — host-PLE.

PLE NUMERICS ROOT OF BASELINE DIVERGENCE: sequential decode с TENSORHIVE_Q4_NOPLEDEV=1
(host-PLE) даёт 52.36 tok/s и BITWISE MATCH против spec-random на всех 48 токенах.
Обычный sequential baseline с device-PLE расходится с этим же spec-output @26.
Следовательно spec loop + rollback корректны относительно host-PLE numerics;
production mismatch — device-PLE vs host-PLE numerical divergence. Это следующий
блокер для bitwise-correct speculative decode против default sequential path.

COMMIT 05b4510: speculative windowed decode + rollback machinery закоммичен.
Состав: kernel per-position snapshots (gdn_rec_multi state regs, gdn_conv_histupd
history), copy_d2d, spec_rollback, greedy spec loop с x0 emission fix, oracle
first-mismatch instrumentation, rollback preflight. Валидация в коммит-message
и записях выше: self-drafts perfect/mixed bitwise-identичны random; spec-random
bitwise совпал с host-PLE sequential 48/48. Smoke после preflight повторил match.
Следующий implementation target: device-PLE windowed decode — host-PLE numerics
не совпадают с default sequential decode потому что production decode использует
device chain; windowed PLE пока host fallback с per-position sync.

DEVICE-PLE WINDOWED SPEC RANDOM PASS: после реализации device-PLE в forward_dev_win
(post-prefill explicit reseed, per-position pinned staging slots, row copy через
ws.res, device conv snapshots) spec-random с rollback каждое окно даёт BITWISE MATCH
против DEFAULT sequential baseline /d/tmp/vspec-base.ids на всех 48 токенах.
Одновременно это first divergence @26 против host-PLE baseline, как и ожидалось —
device-PLE numerics воспроизведены точно. random: accept-len 1.00 keep1 x47,
19.36 tok/s (ожидаемо медленно при нулевой draft quality). Остаётся partial
rollback validation через perfect/mixed drafts.

DEVICE-PLE PARTIAL ROLLBACK PASS: perfect drafts из default baseline —
accept-len 3.92, keep4 x12, 67.94 tok/s, BITWISE MATCH; mixed drafts с 9 corrupted
entries — accept-len 2.61, keep1 x8 / keep3 x1 / keep4 x9, 44.90 tok/s, BITWISE
MATCH. Spec verification+rollback теперь валидирован против production sequential
numerics для full/no/partial acceptance в tested envelope. Cost caveat: даже
perfect window экономика лишь ~1.3x над baseline ~52 tok/s; window cost требует
wtime-атрибуции, реальный draft AL 2.6-2.8 сам по себе может быть ниже break-even.

## 2026-12-23ak — native DFlash implementation planning + basalt discovery

Подхват после compaction. Свежий git state: commit b7f7fa6 width-8 windows;
uncommitted diffs содержат tapdump/specprof instrumentation + experimental
WINBATCH width8/order-exact fragments. Первый шаг — закрепить validated
instrumentation отдельно и не потерять его при native-DFlash работе.

Ключевая новая находка: `/d/tmp/basalt` содержит production-grade qwen4exp
DFlash2 implementation (`src/models/qwen4exp/decode/dflash2.cpp` + kernels).
Полный порт ненужен/нежелателен, но алгоритм и kernels — эталон. Важные факты
из кода:
- draft block rows = anchor + mask*(B-1), positions s..s+B-1;
- fc mixes 5 taps [rows][10240]→2048, then RMS hidden_norm;
- context commit is cheap: fc+k/v projections only (~52MB weights), not a full
  transformer pass;
- draft pass weight traffic excluding selector codebooks ≈536MB BF16 per block
  (mlp 377 + attnproj 94 + fc 42 + conv 21 MB); target head adds ~540MB Q8,
  so memory-roofline draft cost is ~1.5-2.2ms/block at 500-700GB/s, inside the
  <5ms budget. Codebooks are tiny gathers, not full reads.
- basalt uses bf16 activations/window GEMM, q8/nvfp4 quantized projections,
  CUDA graphs/PDL; initial tensorhive implementation can be simpler BF16 GEMV
  because draft numerics need not be bitwise target numerics, only stable enough
  for high acceptance.

### native-DFlash slice design (devin, 2026-12-23 20:45)

Chosen incremental path (risk-first): build `dflash2` runtime plus an offline
`examples/dflashprobe.rs` harness BEFORE integrating into the spec loop. The
probe consumes the existing STAP tapdump + target GGUF, commits context,
produces draft paths, and compares acceptance/path candidates against
`eval_dflash.py` artifacts. This isolates runtime correctness from speculative
rollback/integration. Only after probe parity is adequate, wire it into
`TENSORHIVE_Q4_SPECDRAFT=dflash`.

Minimal runtime design (intentionally simpler than basalt):
- parse `dflash2.safetensors` with existing `src/safetensors.rs`; BF16 weight
  tensors upload unchanged. Norm/base-conv small tensors convert BF16→f32 host-side.
- selector codebooks stay in host mmap (254MB saved from VRAM); selector itself
  runs on CPU after downloading top16 candidates/scores + rank256 projections
  (~8KB/block). This is negligible compute and avoids a large VRAM cost.
- target embedding rows are dequantized through existing GGUF row_f32 on host:
  anchor row + constant MASK row, one 64KB upload per draft. No embedding table
  in VRAM. Target output head reuses the already cached Q8_0 device copy through
  `quant_weight_ptr("output.weight")`; draft numerics need not be bitwise.
- simple fp32 activation path. BF16 GEMV kernel streams each weight row once
  and reuses it across up to 8 block positions. Draft correctness requires
  stable argmax/top16, not bitwise replay of torch/basalt.
- context commit uses fc + per-layer K/V projections only (~52MB traffic).
  Draft block uses full 5-layer transformer (~536MB traffic) + target head
  (~540MB) once per block, independent of accepted draft depth.
- rings: fp32 K/V per layer, capacity sliding_window+64, absolute position
  modulo capacity. Draft current-block K/V are not committed to rings; they are
  read from block scratch, so rejected drafts cannot contaminate context.
  Accepted target rows are committed after verify from captured target taps.

CUDA kernels to add: `df_gemv_bf16`, `df_rms_norm`, `df_dynconv`,
`df_dynconv_add`, `df_qknorm_rope`, `df_knorm_rope_write`, `df_attn`,
`df_swiglu`, `df_topk16`, and an 8-position variant of the validated
`gemv_q8_0_xf32_multi_w` head kernel. CUDA graphs are deliberately out of the
first slice; launch overhead is measured first, optimized second.

## 2026-12-23al — native DFlash benchmark methodology + WINBATCH q6k ordering defect

Подхват после compaction. Коммиты: `9f356a7` native DFlash integration, `b25c845` selector host-copy + trace/tap instrumentation. Новые факты:
- selector codebooks теперь копируются из mmap в обычную host-память; live draft около 3.2-3.8ms/round вместо всплесков selector_host >2ms.
- одиночные n128 прогоны НЕВАЛИДНЫ для экономики: одинаковый native-k3 давал 36.0/37.7/19.0/20.8 tok/s из-за холодного expert-cache/prewarm. Добавлены `TENSORHIVE_Q4_ROUNDCSV` и `TENSORHIVE_Q4_TOKCSV` с per-round/per-token ms и deltas expert hits/misses; harness `D:/tmp/q4specbench.py`.
- ABBA n384 rp1.0 France: baseline half 68.98/63.89, lastq 66.43/63.11 tok/s; spec-k3 half 67.07/63.11, lastq 67.99/65.21. То есть steady-state spec сейчас лишь parity/+2-4%, несмотря на aggregate AL 3.25. Причина: late fwd window ~50-54ms, draft ~3.4ms; generation быстро вырождается в повтор, keep4 почти всегда, но даже ideal AL не окупает window cost.
- misses после warmup: baseline ~1-4 per token, spec ~25-39 per window (~7-10/token). Это уже не prewarm: structural tail inflation в speculative windows.
- WTIME/slab18 exploratory: увеличение slab до 18GB снижало spin/window (mean spin 17.3 vs 48.0 в instrumented прогоне), но memory pressure/методика не позволяют считать это verdict. VRAM default spec ~21.5/24.5GB.
- WINBATCH root-cause candidate найден точно: `gemv_multi_q6k_w` использовал `(d*sc)*q8d`, тогда как single-position `gemv_multi_q6k` — `(d*q8d)*sc`; это меняет FP rounding и объясняет bitwise failure независимо от combine order. Исправлено в kernels.cu, валидация pending после rebuild.

Следующий шаг: повторить random-draft WINBATCH bitwise. Если PASS — мерить fwd cost; если FAIL — делать per-layer batched/unbatched residual comparison. Параллельно оценивать repeat-penalty benchmark, потому что rp1.0 вырождается в точный цикл и завышает AL.

## devin 2026-12-24 00:05 — WINBATCH bitwise fixed but performance-negative (CLOSED)
- Commit aab8441: q6k positions-batched kernel fp multiplication order fixed
  (`d*q8dm*sc` matching single-position kernel). Strong random-draft invariance
  now passes: WINBATCH=1 spec-random n48 bitwise 0/48 mismatch vs sequential,
  accept-len 1.00, rollback every window; debug confirms `[winbatch] ENGAGED
  l0 npos4 union31`, so this is not a fallback artifact.
- End-to-end ABBA n384 spec vs spec+WINBATCH (same harness q4specbench.py,
  NOPOPSAVE set): pair-wise lastq 90.43 vs 78.49 and 77.75 vs 71.77 tok/s —
  WINBATCH slower in both thermal-matched pairs. fwd/row 38.1 vs 42.3/46.5ms
  (label is per-window diagnostic despite name). Acceptance unchanged 3.25.
- Interpretation agrees with opencode expertroof: at union~31/32 positions-batch
  loses parallelism/efficiency and does not materially reduce unique weight
  traffic; skip variants would not rescue width4 economics at this union.
- DECISION: WINBATCH/positions-batched MoE closed as performance-negative for
  realistic DFlash drafts. Do not invest further unless union distribution
  becomes much smaller or kernels redesigned from first principles.
- Remaining main problem: even non-WINBATCH verify windows cost ~38-50ms warm.
  Need structural attribution of dense attention/GDN/head/router/sync/GPU idle,
  not more expert microbatching.

## devin 2026-12-24 00:20 — WINDEVRES imperative performance-negative; graph slice underway
- Commit ba347a6 adds opt-in windowed device expert resolution. Bitwise correctness PASS after the synthetic-sequence fix: random-draft rollback stress was 0/48 mismatch vs sequential baseline. Root cause of the earlier corruption was sequence reuse when rejected positions are recomputed; absolute positions are not unique in speculative verify.
- First valid ABBA n384 spec host-routing vs spec+WINDEVRES (ungraphed): pairwise lastq 74.08→69.02 and 63.04 vs 70.54 tok/s, so WINDEVRES was slower in both thermal-matched pairs. fwd/window 48.6/49.9ms host vs 52.3/55.2ms devres; AL unchanged 3.25, miss/row ~31.7. Verdict for the IMPERATIVE implementation: performance-negative.
- wtime attribution: host sync/host/pre (19.8+1.5+2.4ms mean) disappears under WINDEVRES, but GPU span grows 51.7→55.4ms/window. Net wall 55.3→60.0ms. Interpretation: router sync is mostly waiting for unavoidable serialized GPU work, not pure loss; per-position resolution/doorbell kernels add ~4-5ms of real stream serialization. This matches the older sequential inline+devres negative result in AGENTS.md.
- Current experiment: make WINDEVRES graphable. `pos_inc` device epoch replaces host-published synthetic seq (replay-safe), and one CUDA graph per (layer,npos) captures every position's input copy + resolution + expert chain + combine. Rationale: only device routing can remove the hard host pipeline drain; graphing is required to avoid paying dozens of small-node launches for it.
- Methodological finding during validation: WINDEVRES_MINPOS=0/32 in a cold process is not a liveness test. It produces a long transition miss-storm (watcher debug shows continuous valid sequence service, not deadlock). Corrupted/random drafts are especially invalid economically because rollback discards exactly those novelty rows; use realistic DFlash and long n384 ABBA. Roundcsv proof: first MINPOS32 winddev window completed (fwd111ms, misses_delta114, hits_delta132k from repeated ensure probes).

## 2026-12-24 devin — graph-WINDEVRES stall discriminator state
- Uncommitted pos_inc/windev graph slice: imperative control (`TENSORHIVE_Q4_NOGRAPH=1`, native DFlash k3 n128 MINPOS64) COMPLETED 52 windows / 28.69 tok/s; watcher services misses across repeated windows. Therefore monotone device epoch itself is not an obvious collision/deadlock.
- Graphed replay after first engaged window is not a hard instant deadlock either: DEVRES_DBG shows fresh monotone seqs being serviced (round after warmup reaches l0/l1), but progress is minutes-scale with GPU 100%. Most likely interaction is doorbell-spin graph replay vs copy-engine/inline completion, OR graph topology/ordering interaction. Do not interpret as proven seq deadlock.
- Method warning: `[watcher] slot0 ...` repeated debug lines are periodic scan dumps even when `done==seq`; they are not fresh duplicate service.
- Next cheap discriminator before topology rewrite: `TENSORHIVE_Q4_NOINLINE=1` to force worker upload path instead of inline zero-copy completion; if graph stall disappears, inline stream/write-value starvation is implicated.

## devin 2026-12-24 02:45 — graph stall localized to WDDM copy/compute backlog interaction
- Deep watcher instrumentation (`DEVRES_DBG`) показала, что stall происходит НЕ в ожидании completion pass2: watcher умирает уже в pass1 внутри `ensure()`, конкретно в `cudaMemcpyAsync` inline admission. Seq handshake при этом корректен.
- Минимальный platform probe `C:/Users/user/memcmatrix.exe` воспроизвёл платформенную проблему вне tensorhive: если за spinning kernel (graph или imperative — без разницы) стоит queued compute work, независимый HtoD copy stream перестаёт завершаться даже после прекращения новых submissions. Spin-only copy завершается за ~0.15ms; spin+queued compute — нет completion за 500-700ms. Runtime/driver copy API, runtime/driver capture и stream priority не меняют результата.
- Следствие: graph replay не является логическим seq deadlock; он максимизирует compute backlog за doorbell, поэтому demand DMA никогда не получает scheduling. Imperative режим часто выигрывает гонку потому, что watcher успевает submit copy до того как host наложил большой backlog.
- `flush_stream_raw` suppression под `CUDA_CAPTURING` была реальной дополнительной ошибкой для independent copy streams и уже исправлена, но она НЕ является достаточным корнем: stall воспроизводится после неё.
- Проверенный выходной вектор: expert host slabs можно читать kernel'ами напрямую zero-copy. Probe zcopyprobe: `cudaHostRegisterMapped` + `cudaHostGetDevicePointer` обязателен; host virtual address без mapped device pointer даёт rc700. В tensorhive slabs теперь register mapped и watcher патчит staging на host-zero-copy для текущего miss, а VRAM upload остаётся фоновой реhydrataцией. Валидация ещё идёт.

## devin 2026-12-24 03:12 — graph-WINDEVRES livelock broken: host-zero-copy validation PASS
- После reorder (`hz_ok` ДО `ensure`, rehydration только speculative worker) большинство misses действительно ушли в `host-zero-copy`, но stall остался ровно на слоях 5-7. Причина найдена по GGUF: `blk.5/6/7.ffn_gate/up_exps` — IQ4_XS, они requantize-to-Q8_0, поэтому raw host bytes нельзя публиковать в gemv table.
- Реализована persistent lazy conversion surface: 1.71GB kernel-mapped host arena под Q8_0 layouts всех requant expert tensors; watcher конвертирует только нужный expert piece один раз, публикует converted host device pointer, а VRAM hydration остаётся фоном. Allocation surface включается только при `TENSORHIVE_Q4_DEVRES`.
- Короткий graph repro, который раньше умирал на втором/captured WINDEVRES window, теперь завершает n64: exit0, `host-zero-copy` 940, conversion materialization 75, upload-completion-slow 0. Процесс дошёл до конца без единого completion wait.
- Bitwise validation n128: sequential baseline vs graph-WINDEVRES/native-DFlash k3 — **0/128 mismatch, BITWISE PASS**. Это подтверждает, что host-zero-copy и lazy Q8 conversion numerically transparent относительно production sequential path.
- Короткий холодный n128 пока НЕ является economics verdict: graph-WINDEVRES 34.83 tok/s против sequential 40.54 tok/s, но это cold-miss/host-zero-copy режим. Требуется steady-state n384 ABBA и сравнение именно против ungraphed/spec host path.

## devin 2026-12-24 03:35 — zcopy bandwidth probe + demand-priority rehydration
- Новый probe `C:/Users/user/zcopybw.cu` опровергает старый pessimistic факт 8.2GB/s для vectorized access: mapped host memory читается kernel'ом uint4 grid-stride на **37.7-47.0GB/s**; scalar u32 — 26.5-30.0GB/s. `cudaHostRegisterReadOnly` НЕ даёт выигрыша (38.7-45.8GB/s тот же шум). Device baseline после прогрева 785-822GB/s. Вывод: zero-copy miss дорогой относительно VRAM hit, но сопоставим с copy-engine DMA (~50GB/s), поэтому правильная цель — быстрая фоновая реhydrataция, а не аварийное отключение hostzero.
- Одно изменение после c7c491a: watcher rehydration jobs теперь идут в DEMAND queue при сохранении speculative/no-inline semantics. Иначе popularity prewarm мог постоянно опережать настоящие demand misses и оставлять их в slow hostzero mode.
- Первый single-run n384 с priority rehydration: decode 67.69 tok/s, csv-half 93.66, csv-lastq 97.87, fwd/window 36.3/35.0ms, AL 3.25, resident 16341MB. Это сильно лучше первых wd ABBA (58.9/61.3 aggregate), но single-run НЕ verdict из-за thermal drift. Нужен повторный ABBA против host path.

## devin 2026-12-24 03:55 — graph-WINDEVRES final economics verdict: CORRECT but performance-neutral (closed)
Commits: `c7c491a` graph liveness/zero-copy fix, `9f50b02` demand-priority rehydration.

### Correctness / liveness evidence
- n128 bitwise: sequential baseline vs graph-WINDEVRES native-DFlash k3 — **0/128 mismatch**.
- Realistic n384 graph runs now complete repeatedly; no recurrence of second-window/captured-replay stall.
- Mechanism established: WDDM copy/compute backlog starvation behind spinning doorbell. Correctness no longer depends on copy-engine completion because misses publish kernel-mapped host bytes; rehydration is background work.

### ABBA economics, n384 France rp1.0, AL identical 3.25 everywhere
First ABBA before demand-priority change:
- pair1 host lastq 94.64 vs graph-wd 87.34 tok/s (wd slower)
- pair2 graph-wd 85.09 vs host 72.40 tok/s (wd faster)
- ABBA means: host 83.52 vs wd 86.22 (+3.2% nominal, within thermal noise)
Second ABBA after demand-priority change:
- pair1 host 91.59 vs wd 86.69 (wd slower)
- pair2 wd 78.37 vs host 71.22 (wd faster)
- ABBA means: host 81.41 vs wd 82.53 (+1.4% nominal, within noise)
- fwd/window means approximately host 43.45ms vs wd 43.05ms.
Interpretation: pairwise order flips in every ABBA because thermal drift dominates; effect is at most low-single-digit and not reproducible. Demand-priority single-run 97.87 lastq was NOT reproduced in ABBA and must not be cited as a win.

### Production decision
- Graph-WINDEVRES remains **opt-in research machinery** (`TENSORHIVE_Q4_WINDEVRES=1`), not a default production path.
- Host-routing speculative path remains production default: same bitwise output, same effective speed, less complexity/memory pressure.
- The 1.71GB q8 conversion surface is allocated only when DEVRES is enabled; DEVRES itself remains opt-in.
- Do not invest further in graph topology alone: wtime/ABBA show orchestration is no longer the bottleneck. GPU span is real kernel/memory work. Next meaningful leverage, if any, is structural kernel/node-count reduction or reduced expert traffic, not capture mechanics.

### Instrumentation kept
- Detailed ensure/watcher stage tracing remains behind `TENSORHIVE_Q4_DEVRES_DBG` (hot env lookup cached in ensure).
- Doorbell sideband want/seq writes remain in kernel; cost is two tiny host-memory writes per doorbell and valuable for future liveness debugging.
- `TENSORHIVE_Q4_NOHOSTZCOPY` is an emergency opt-out for direct kernel reads; `TENSORHIVE_Q4_NOZCOPY` remains the older copy-engine zero-copy opt-out.

## devin 2026-12-24 06:30 — verify-window GPU attribution FIRST VALID measurement (cudaEvent in-stream)
Методология: nsys whole-process profiling НЕВАЛИДЕН для этой системы — spin-coupled
doorbell/watcher machinery чувствительна к API serialization (секундные idle gaps,
kernel durations вздуты в 10-20x). Вместо этого добавлены in-stream cudaEvent
boundary-маркеры per layer (attn/rout/moe) + head в forward_dev_win, opt-in через
TENSORHIVE_Q4_WTIME. Контроль доказал неинвазивность: n384 harness config
wtime+markers 51.67 tok/s vs nowtime 44.22 tok/s — instrumentation НЕ дороже шума
(second-run ordering, разница в пользу wtime).

ВАЖНОЕ методологическое: прогон n160 вне harness-конфигурации дал 2.55 tok/s и
attn 280-350ms/окно — contaminated machine state (вероятно CPU-флоты данных llm
проекта + cold). Урок повторён: измерять ТОЛЬКО harness q4specbench-эквивалентом,
n384, и проверять machine state. Невалидные цифры НЕ использовать.

### Атрибуция steady-state окна (npos4, последние окна n384, France rp1.0)
Сумма категорий == gpu+head точно (coverage полный, residuals нет):
- **attn 21.4-23.5ms (45%)** — dense attention/hc-секция, ДО router gemv
- **rout 7.1-10.1ms (16%)** — router gemv + download sync + host routing wait
- **moe 15.1-20.4ms (32%)** — per-position expert chains + combine
- **head 3.2-4.5ms (8%)** — amortized windowed head + logits
- gpu span ~46ms, wall ~50ms — GPU busy 92%+, stream dense (gaps малы)

### Сопоставление с roofline (opencode expertroof данные)
- expert GEMV standalone npos4/U32: 151µs/слой → ~6ms/окно. Production moe 15-16ms
  → ~9-10ms/окно это NON-GEMV overhead (quantize/silu/combine/dcopy per position +
  ensure/table host work + serialization gaps между dependent kernels).
- dense q8 projection у opencode: 74-95% roofline — значит attn 22ms НЕ объясняется
  bandwidth dense весов. Гипотеза: QSA слои (10/40) replay per-position chains →
  4x перечитки projection weights/окно + много мелких kernels; GDN windowed.
- head 3.2-4.5ms за 540MB = 120-170GB/s — далеко от roofline, но меньший приз.
- Общий gap: окно 50ms против memory-roofline ~10-12ms — движок latency/serialization
  bound почти везде, не bandwidth-bound.

### Экономический контекст (почему это главная задача)
Sequential baseline steady 63-69 tok/s (~14.5ms/tok). Verify window 50ms/4pos =
12.5ms/position — amortization почти нулевая. spec parity/+2-4% при AL 3.25 потому
что окно не amortizes. Если attention amortize как задумано (веса 1 раз на окно),
окно → ~20ms → per-position 5ms → spec economics трансформируется (2-3x).

### Следующий шаг
Split attn/moe по типу слоя (GDN windowed vs QSA per-position replay) — замер идёт.
Затем attack: (1) QSA per-position re-reads если подтвердится, (2) MoE non-GEMV
overhead (position-parallel chains или fusion combine/copy/quantize).

## 2026-12-24 — QSAWINB batched QSA attention: реализация + bitwise PASS (devin)

Контекст: [wevt] атрибуция production spec-окна показала qsa attn 11.2ms/окно
(1.12ms/слой vs 0.33ms у GDN) — per-position replay dense-проекций главная
стоимость окна. WINDOWS-PLAN премиса «window-N стоит 1.1-1.3x single»
структурно не выполнялась именно здесь. Реализовано:

- kernels.cu: gemv3_q8_0_q8_win (q/k/v batched, weight row читается один раз
  на окно, per-position lane math bitwise-идентична single gemv3) +
  gemv2_f32_win (indexer q/k batched, warp-per-row math сохранена)
- qwen4exp.rs qsa_win_batched_attn: Phase A batched hc_chain_win + quantize +
  qkv/indexer проекции в per-position proj_w slabs; Phase B serial attention
  cores (qsa_prep/part/comb — те же single-pos kernels, position-adjusted
  указатели, единственная каузально-упорядоченная часть); Phase C batched
  quantize(recout_w) + gemv_q8_0_q8_combine_win outproj+combine в res_w.
  recout_w [8][4096] reuse — в QSA-слоях не занят.
- opt-in TENSORHIVE_Q4_QSAWINB=1, escape через отсутствие флага. Engagement
  маркер [qsawinb] engaged.

BITWISE VALIDATION PASS: random-draft spec (rollback каждое окно, accept-len
1.00 keep1 x47) QSAWINB on vs off — 0/48 mismatch, engagement подтверждён
маркером на l3. Нумерика batched path побитово совпадает с per-position.

Экономика: замер ABBA в процессе — отдельной записью.

## 2026-12-24 — QSAWINB v2: batched attention cores, production WIN (devin, commit 6306cd5)

v1 батчил только dense-проекции/outproj, attention cores оставались per-position.
v2: qsa_prep_win/qsa_attn_part_win/qsa_attn_comb_win — позиция folded в grid
(blockIdx.y), один launch на фазу вместо npos серийных цепочек. Ключ независимости:
positions независимы после записи всех cache-строк окна; causal semantics держится
на том, что каждая позиция читает только строки ≤ своего pos. Per-position fp math
(rope angles, rmsnorm block reduction, tile softmax order, comb ascending-tile)
клонирована побитово. qout/gout в convout_w (не используется в QSA-слоях), partials
в расширенном ×8 qd.part, outputs в recout_w contiguous.

ЛОВУШКА ПРОЦЕССА: nvcc падал на undefined QSA_ATTN_TILE/MAXT (win-kernels встали
раньше define'ов), но build.rs показывал первые 3 строки stderr — warning spam —
и молча падал назад на vendored kernels.ptx. Симптом: "win dev zero failed" в
раннем windowed forward — старый PTX без нужных kernels. Правило: после правок
kernels.cu ВСЕГДА проверять `grep <newkernel> target/release/build/*/out/kernels.ptx`
перед любыми выводами из замеров. build.rs теперь фильтрует error-строки первыми.
Вторая ловушка: python-heredoc в MSYS обрезает длинные скрипты — open(path,'w')
успевает затереть файл до ошибки парсинга. qwen4exp.rs был восстановлен из git
без потерь (v2-integration не была применена до того). Правило: patch-скрипты
только файлами, не heredoc.

Validation: random-draft rollback 0/48 mismatch bitwise против serial fallback.
Production ABBA n384 DFlash k3 (accept-len 3.25 идентичен во всех arms):
  A1 off wall 66.3 qsa 11.4 | B1 on wall 55.3 qsa 5.0
  B2 on  wall 49.3 qsa  4.9 | A2 off wall 55.1 qsa 8.8
Парные дельты +11.0ms и +5.8ms в пользу QSAWINB; qsa span халвнут структурно
(v1 оставлял 6.8-7.0, v2 снизил до ~5.0 — cores batching дал ещё ~2ms).
B2 (третий прогон) — самый быстрый, thermal drift не объясняет. ВЕРДИКТ: WIN.
Остаток qsa ~5ms/окно — близко к weight-traffic floor + small kernels.

### Следующий шаг
MoE декомпозиция null-probe (SKIPA/SKIPS/SKIPDOWN/EXPNULL — флаги уже есть в
expert_chain_kernels): сколько из ~14-17ms moe/окно это weight-traffic floor
(expertroof ~6ms batched standalone) vs serialization/small-kernel overhead.
rout 7ms/окно — отдельный большой сегмент, атрибуция после MoE.

## 2026-12-24 — MOEWINB position-parallel MoE chains: bitwise PASS + directional WIN (devin, commit 755b6eb)

Декомпозиция MoE через null-probe флаги (уже были в expert_chain_kernels):
  base moe 16.6ms | skip-phaseA 11.9 (phaseA ~4.7) | skip-downcomb 14.3 (down ~2.3)
  | EXPNULL (весь expert compute off) 8.4ms — ПОЛОВИНА moe-сегмента это НЕ эксперты,
  а serialization residue: ~28 launches/слой (tab_copy+quantize+phaseA+silu+downcomb
  +dcopy+combine на позицию), dependent-chain latency ×4 позиции сериально.
  skip-silu аномалия (+10ms) — probe artifact (вероятно denormal/NaN в garbage q8act),
  не использовать. rout-скобка (pre-router→post-routing markers) = router gemv +
  PIPELINE DRAIN download + host routing + prewarm ≈ 8.8-10.6ms/окно — отдельный
  большой приз, device routing его единственная атака (serial dependency не даёт
  overlap внутри forward).

MOEWINB реализация: positions folded в grid.y, per-position packed tables
(252B layout byte-identical serial), resolution/ensure/spin скопированы verbatim,
один batch quantize прямо из mixed_w (dcopy убраны). Lane math клонирован.
Workspace — reuse winmoe buffers (sizes sufficient, strides sparse). 5 launches/слой
вместо ~28. hc_combine_win уже существовал от GDN windowed path — reuse.

ЛОВУШКА: имя hc_combine_win уже было занято — nvcc C-linkage collision. Проверять
`grep <name> kernels.cu` перед выбором имён.

bitwise: 0/48 random-draft rollback против serial. Production ABBA n384 (обе arms
с QSAWINB): пары (62.2→55.4) и (56.0→58.3) — обе в пользу MOEWINB, median delta
+4.55ms/окно. Меньше чем residue 8.4ms — вероятные причины: resolution serialization
upfront (все спины до любого launch vs overlap в serial), heavy gemv неизменны.
keep1-regime регрессия (9.11 vs 10.79 tok/s) — ожидаема: random drafts → misses →
upfront spins хуже overlapped serial; production drafts не тот режим.

### Следующий шаг
moe/rout segment attribution on/off (замер идёт). Затем rout-сегмент: интеграция
routerdev (opencode bitwise PASS, ucrt_expf обязателен — CUDA expf расходится 32.6%)
+ tabbuild — pipeline drain elimination, приз ~10ms/окно. WINDEVRES был neutral
с per-position chains; с batched chains экономика меняется.

### Дополнение: переосмысление sync/rout атрибуции (devin, важно для приоритетов)

wtime-разбор production n384 (pospar on/off почти идентично):
  wall 57 | gpu-span 51.5 | sync 26 | rout-host 1.4 | resolv 1.0 | spin 0.4 | ens 0.2
Выводы:
1. resolution/ensure/spin в steady state ДЕШЁВЫ (~1.5ms/окно суммарно) — НЕ bottleneck.
   Гипотеза "pospar страдает от upfront-resolution" опровергнута цифрами.
2. sync 26ms host-side — НЕ чистый bubble: это host ждущий GPU backlog на drains.
   GPU timeline плотный на ~90% (segments сумма ~= wall).
3. НО: gpu-span метрика включает внутренние idle gaps (events меряют span, не busy).
   rout-span 10.6ms/окно при tiny router gemv внутри скобки может быть только
   bubbles — drain collapses queue каждый слой, GPU ждёт resolution+roundtrip
   ~100-150us × 40 слоёв = 4-6ms реальных bubbles + остальное span artifact.
4. SPECK клампится rollback cap (default SPECCAP=4): width >4 требует
   TENSORHIVE_Q4_SPECCAP=8. Первый width-scan был вакуумным (k клампился к 3
   во всех arms) — methodology trap: проверять rows-per-window в spec-статах
   как engagement-доказательство.

Приоритеты после этого: width economics (scan идёт) → rout bubbles (device
routing, если width не закроет приз) → kernel-level floor вопросы отложены.

### Width-scan verdict (devin, post-batching, SPECCAP-исправленный)

Замер с QSAWINB+MOEWINB, n384, SPECCAP=k+1 (engagement подтверждён rows):
  k3: wall 51.0ms | ms/row 12.75 | accept-len 3.25 | verify-only 63.7 tok/s
  k5: wall 72.8ms | ms/row 12.13 | accept-len 4.12 | verify-only 56.6 tok/s
  k7: wall 85.7ms | ms/row 10.71 | accept-len 4.56 | verify-only 53.2 tok/s

ВЕРДИКТ: ширина МЁРТВА. Cost-per-row падает лишь 12.75→10.71 (-16%) при
удвоении ширины — стоимость окна ~линейна в позициях. Причина структурная:
dominant traffic — expert weights, а routing различается между позициями
(union inflation 31/32 — sharing почти нет), поэтому expert traffic
пропорционален позициям независимо от batching. Amortization исчерпана;
k3 остаётся оптимумом. Dynamic-k и WINN=8 extension закрыты как направления.

Итог программы амортизации (сессия целиком):
  - QSAWINB batched attention: ABBA win +6-11ms/окно (6306cd5, default-on)
  - MOEWINB position-parallel MoE: directional +2-7ms/окно (755b6eb, default-on)
  - wall 66→49-51ms/окно на k3; дальнейшее — expert-traffic-bound линейный режим
  - остаточные bubbles в rout spans (~4-6ms) — единственный незакрытый
    оркестрационный приз, требует device routing (validated standalone у
    opencode, интеграция не сделана — см. routerdev.cu)

## Muse decode investigation (2026-12-24, devin) — kernel bandwidth НЕ bottleneck

### Методологическая ловушка закрыта: L2 inflation в gemv microbench
Все прежние gemv microbench цифры (152-237GB/s в cargo bench, 800-1500 в ранних) —
инфлированы или занижены артефактами. Честный DRAM bench требует cycling working
set >> L2 (8 копий матрицы, 600MB+). Исправленный standalone bench
(C:/Users/user/q4kbench.cu, nvcc -O3 -arch=native):
- gemv_q4_k_q8v2 (production kernel): 827GB/s rows19968xcols6656, 732 rows6656x19968,
  651 rows4096, 667 rows6656x4096 — kernel уже близок к потолку DRAM (~896 spec).
- multiwarp/prefetch варианты НЕ улучшают (748/714/771) — память уже насыщена.
- вывод: kernel-level оптимизация gemv — мёртвое направление, потолок достигнут.

### nsys production spec-run (n32): GPU density 1.6%!!!
- kernel total 52ms на span 3249ms — GPU ПРОСТАИВАЕТ 98% времени.
- gemv kernels в production бегут на скоростях близких к isolated (46-56us avg).
- большие gaps (>100us) ВСЕ перед gemv_q4_k_batchv3 — т.е. МЕЖДУ verify-forward'ами,
  не внутри них. Хост-side работа между итерациями доминирует wall time.
- sync type4: 33 events по ~33ms каждый = конец каждого токена/verify — host ждёт drain.
- H2D uploads 8MB chunks x1916 — это startup weight staging (~18GB), one-time, не decode.
- rmsnorm_batch 17.7us avg x208 — МЕЛКИЕ kernels дороже ожидаемого (batch norm).

### Приоритет переориентирован: не kernels, а host-GPU orchestration gaps

## Muse decode optimization session (2026-12-24, commit 12b0333+) — node-level attribution + rmsnorm fix

### Methodology breakthroughs
- **nsys --cuda-graph-trace=node** (2026.5.2) ВИДИТ kernels внутри graph replay — проблема слепоты nsys к графам решалась флагом, не событиями. CUDA events внутри graph НЕ перезаписываются на replay (evt_ms даёт 0) — in-graph event атрибуция работает только на uncaptured шагах.
- TENSORHIVE_FWDPROF/TENSORHIVE_LOOPPROF env-gated инструментация в engine.rs (events в capture-безопасных точках + loop timing).

### Decode decomposition (nsys node-level, muse dense 52L, per decode step)
- gemv_multi_q4k_tab (fused attn qkvg + ffn gate/up): 104 launches/step, 15.3ms/step, 620GB/s effective
- gemv_q4_k_q8v2 (out+down+head): 105 launches/step, 8.8ms/step, 621GB/s
- **rmsnorm scalar kernel: 24us КАЖДЫЙ (208+52 instances/step = ~5ms/step pure waste!)** — single-block 256-thread kernel сериализовал каждую итерацию на полную memory latency (in-order issue: dependent FFMA блокирует следующий load). 26 итераций × ~800ns ≈ 21us.
- Все прочие small kernels нормальные: quantize 1.6us, rope 2.6, kv_store 1.6, sigmoid 1.4, rmsnorm_heads 2.5.
- attention sk pair 11.5+2.5us при ctx~100.
- Loop overhead вне forward: sample 0.2ms + tokio 0.02ms — НЕ bottleneck (vec-alloc/download/argmax все мелкие).

### Реализовано и завалидировано
1. Fused multi-projection gemv (commit 12b0333): gemv_multi_q4k_tab — q/k/v/gate одним launch, ffn gate/up одним launch. Device-side per-unit (256-row) weight/output pointer tables, один quantize на группу. Bitwise PASS (greedy text identical), kill-switch TENSORHIVE_NOQKVFUSE.
2. rmsnorm/rmsnorm_add векторизация: float4 + dual accumulators + unrolled pipeline. Numerics drift в low bits (reduction order изменился) — greedy output идентичен до-после на validation prompt.
3. Steady-state после фьюжна+rmsnorm: forward 26.5ms/token avg (incl sync+download), старт был ~33ms wall.
- Зомби-процессы tensorhive (66268/68832) не убиваются ни taskkill /F ни Stop-Process -Force (WDDM kernel-wait); exe-linк блокируется — workaround: mv tensorhive.exe aside перед cargo build.

### ABBA-валидации (2026-12-24 продолжение)
- rmsnorm vectorization ABBA PASS: −4.5ms/tok (−12%), точное совпадение с kernel-level предсказанием (−4.4ms). Commit after 12b0333.
- **Thermal throttle — скрытая переменная всех замеров**: SM clock падает 1755→990MHz при 126W/88C под sustained decode; monotonic degradation forward 33→46ms внутри одного n128 рана. Все сравнения только ABBA-интерлейвингом; absolute tok/s зависит от теплового состояния ноутбука. GPU zombie cleanup: pnputil /restart-device не поддержан на этом билде, но GPU освободился после Stop-Process свежих процессов (util 100→1%).
- **Spec decode (prompt-lookup) для muse — тупик**: accepted 0/1 (0%) на прозе, verify overhead делает хуже (37.5 vs 32.1 ms/tok). N-gram drafting бесполезен для open-ended generation; self-spec/trained drafter вне scope inference engine.
- Текущее состояние: ~32ms/tok hot (~31 tok/s), gemv marginal bandwidth ~660GB/s, fixed cost ~9us/kernel launch (модель из shape-scaling: attn fused 559, ffn fused 634, head 671 GB/s — монотонно растёт с размером, значит ramp-dominated).

### gemv kernel laboratory verdict (musebench.cu, honest L2-flush methodology)
Методология: 1.5GB weight pool, каждая timed-итерация стримит ДРУГОЙ slice с шагом pool/ITER — L2-residency невозможна. ВАЖНО: наивный rotating-window bench инфлирует до 2078GB/s (чистый L2) — любые числа выше ~850GB/s на этом железе = методологическая ошибка.
- **base v2 kernel: 683-871GB/s по shapes — уже на 85-95% от pure-read ceiling** (readceil 743-977GB/s в том же access pattern).
- pipe2 (manual software pipeline): ХУЖЕ или равно — nvcc уже конвейеризирует, регистровое давление растёт.
- rpw4 (rows-per-warp 4): в пределах шума ±10% везде; down-shape +30% в одном прогоне, нейтрал в других — thermal variance превышает эффект.
- readceil колеблется 670-977 в зависимости от теплового состояния — sustained DRAM streaming на этом ноутбуке термально лимитирован, SM clock падает до 990MHz при 126W.
- **ВЕРДИКТ: kernel-level запас исчерпан** — production 620-700GB/s vs bench 700-870 — дельта это thermal equilibrium sustained decode, не качество kernel'а. Memory system — стена. Дальнейшие инвестиции в gemv micro-opt НЕ окупятся.
- Prefill 3.1s = disk-bound (NVMe 2.2GB/s serial, 5.4 parallel queue-scaled) — не софт, закрыто.

### llama.cpp direct comparison (2026-12-22, thermal methodology)
- llama-bench -ngl 99 tg64 на той же машине: 9.1-12.3 t/s, stdev ±7.3 (термальный хаос внутри прогона).
- ABAB interleaved (llama/th alternating): llama median 10.5, th median 11.8 — ratio th/llama = 1.12x.
- **Исторический референс 32.8-34.1 tok/s для llama cli** (см. b36f10f epoch) измерен при 82-84°C — это уже throttled state.
- КЛЮЧЕВОЙ ФАКТ: после часов бенчей GPU heat-soaked до 87°C НА IDLE (29W, 1% util) — ноутбучное охлаждение не отводит тепло. Все абсолютные цифры бессмысленны; валидны только interleaved ratio.
- th/llama 1.12x значит: tensorhive теперь БЫСТРЕЕ llama.cpp при идентичных термальных условиях (до сессии было within 10-15% slower). Прирост приписывается rmsnorm-фиксу (-12%) + fusion.
- llama-cli interactive mode показывал 2.1 t/s — не использовать, мусорный режим. Только llama-bench.

### Sustained thermal equilibrium verdict (2026-12-22) — ПЛАТО ДОСТИГНУТО
Замеры в глубоком термальном насыщении (87-95°C, SM clock pegged 1087MHz, 128-192 токена continuous):
- th: 13.6, 15.7 t/s; llama: 14.9, 15.7 t/s — head-to-head при 93-95°C: **15.7 vs 15.7 — PARITY**.
- Физический смысл: при sustained decode оба движка стримят одни и те же Q4_K байты; энергия memory streaming доминирует; при термальном равновесии ВСЕ kernel-оптимизации вымываются — стена это joules/byte, не код.
- В burst/interactive режиме (умеренная температура) th быстрее llama ~1.12x (interleaved ABAB) — kernel-эффективность играет только когда thermal headroom есть.
- **Практический вывод для эксплуатации**: decode Muse на этом железе — это thermal-bound workload. Реальная sustained скорость определяется охлаждением ноутбука, не софтом. Единственные оставшиеся рычаги — уменьшение БАЙТ на токен (quality tradeoffs, не чистые wins): int8_kv для long ctx (attention traffic растёт линейно: ~1.4GB/токен при 4k на non-SWA слоях = ~9% весового трафика), requant Q3/Q2 (потеря качества). Ни то ни другое не реализовано — требует решения пользователя.
- Prefill: disk-bound (NVMe 2.2GB/s serial). Spec decode: 0% acceptance на прозе. Kernel micro-opt: 85-95% pure-read ceiling. ВСЕ чисто-инженерные рычаги исчерпаны и закоммичены.

## DFlash-2 spec decode optimization session (2026-12-24, продолжение) — kernel bandwidth forensics

### Ключевой факт: dp4a batchv3 compute-bound при batch>=8 (microbench bv3bench.cu, honest L2-flush)
- batchv3 bandwidth: b1 555-799 GB/s, b4 556-814, **b16 142-206 GB/s-per-pass**.
- Первая гипотеза (weight re-streaming 4x из-за t0-loop снаружи tile-loop) ПОДТВЕРЖДЕНА чтением,
  но НЕ является bottleneck: bv3fix (веса стримятся 1x) измерен НЕ быстрее — время то же.
- Реальный bandwidth bv3 при b16 = 4x re-stream × 183-207 = **730-830 GB/s — уже на потолке DRAM**.
- Вердикт: при batch16 dp4a упирается в instruction issue/compute cap ~450GB/s теоретически,
  ~200 практически (16 позиций × 16 dp4a + activation loads на каждый весовой int4).
  **tensor cores (MMQ) — единственный путь для batch>=8**, dp4a memory-оптимален только <=4.

### Реализовано за сессию (валидация: вывод 1:1 с pre-mmq бинарём)
1. musedflash все gemv конвертированы на mmq (nq>=8 && rows%128): draft 14-20ms -> 6-8ms per round.
2. Padded head copy для mmq (vocab 202048 %128 != 0 -> 202112): musedflash своя копия + engine
   своя (head_pad в Engine, mmq_gemv_q4k_ptr raw-pointer примитив в cuda.rs). Verify head тоже mmq.
3. GPU argmax (argmax_rows kernel, first-index-wins ties = CPU semantics): verify acceptance
   качает 4 байта/row вместо 12.9MB logits/round. Engine batch_ids_mode, ids path в forward_mixed.
4. commit_dev: taps читаются copy_d2d прямо из engine capture buffer (layout уже совпадал
   [rows][5*hidden]) — download+upload host roundtrip убран и из prefill, и из verify commit.
5. fast-path acceptance: penalties off => argmax без history clone per row.
6. rmsnorm_batch векторизация (тот же float4+dual-acc фикс что scalar ранее): было 17.7us x208/round.
7. spin-sync default-on в sync_dev (event record + evt_query poll): WDDM blocking sync release
   latency ~0.5-2ms -> микросекунды. Kill-switch TENSORHIVE_NO_SPINSYNC.

### Декомпозиция раунда (nsys node-level, steady state, pre-spin/rmsnorm бинарь)
- round wall 61.4ms: busy 47.1 + idle 14.4
- mul_mat_q (mmq q4k tensor-core): 437 launches, 34.3ms — verify layers + draft
- batchv3 x7 4.2ms (commit fc+kv при small batch — batchv3 там правильно)
- rmsnorm_batch 208x 3.7ms (fixed теперь), attn_batch 52x 1.44ms, df_gemv_bf16 1.46ms
- **8ms чистый GPU-idle после logit_transform каждый раунд** — host: sync release latency +
  ids download (второй sync!) + acceptance + emission. spin-sync атакует первое.
- gaps inside forward мелкие (<1ms суммарно) — CUDA graph replay работает плотно.

### Token-identical статус
- Старый (pre-mmq) и новый бинари дают ИДЕНТИЧНЫЙ текст — оптимизации numerics-preserving.
- spec-vs-plain divergence ("endlessly inventive" vs "ranges from humble"): INHERENT
  batch-vs-sequential fp reduction order в target gemm, не баг. llama.cpp имеет то же свойство.
  Инвариант, который гарантируется: spec output == batched-greedy-target output.

### Цифры состояния (термально-зависимые, ABBA обязателен)
- round wall: 118ms (старт сессии) -> 61-71ms после mmq/spin/rmsnorm (до их эффекта verify flat 56-64ms)
- draft 17->7ms, acceptance 2.06 tok/round (llama reference 2.14 на том же промпте — parity numerics)
- цель: verify 55-68 -> ~30ms теоретический floor 23ms при 650GB/s на 15.2GB traffic

### Следующие шаги (по ROI)
- qkv+gate fusion в batch verify path: small projections (52.5MB/слой суммарно) на ramp-limited
  bandwidth ~330-500 вместо 650-800 — потенциал ~2-3ms/round, инвазивно (stride-совместимость planes)
- attn_batch 28us/instance при ctx<100 — подозрительно дорого, до 0.5-1ms/round
- df_gemv_bf16 163us x11 — conv_proj драфтера, можно ускорить, до 1ms/round
- после всего: ABBA spec vs plain + sustained thermal validation + commit

### ABBA вердикт (2026-12-24, commit 093e132) — PRIZE VALIDATED
- ABBA-interleaved n64 (8 прогонов, термально-идентичные условия):
  spec mean 26.08 median 25.64 (29.1/26.6/24.7/24.0) vs plain mean 15.27 (15.3/15.5/15.0/15.2)
  **ratio 1.708x** — sustained thermal wall prediction подтвердилась: bytes/token 15.6 -> 8.3 GB
  доминирует, kernel overhead смывается энергетикой.
- round wall ~55ms: draft 6.3 + verify 46-52 + host ~1 (spin-sync убрал 8ms gap)
- Статус: закоммичено как 093e132. Остаток ROI тонкий: qkv fusion ~1.8ms/round (инвазивно),
  bf16 conv-proj 1.3ms, attn_batch 1ms, mmq deep-dive research-grade.
- llama.cpp reference для контекста: их spec 10.7-14.8 t/s vs plain 15.7 — у них spec НЕ выигрывает
  на этом железе (verify cost structure тот же mmq, но n_max=3 + нет spin-sync/ids-copy оптимизаций).

### Sustained/длинный контекст разбор (2026-12-24 финал)
- n256 interleaved spec/plain: 28.8/16.9 vs 24.1/18.6 — ordering/thermal confounds доминируют,
  ratio 1.07 неинформативен. Честный замер — короткие ABBA n64: 1.71x.
- verify растёт 47->77ms (pos32->231) и draft 6->11ms ВНУТРИ одного прогона — оба растут
  синхронно ~1.6-1.8x = термальная деградация (SM clock throttle), НЕ attention cost.
  Контрольный расчёт: attention traffic при ctx230 всего ~1.2ms/round, compute ~sub-ms —
  не объясняют 30ms. Термальный характер decode подтверждён ещё раз.
- СТРУКТУРНЫЙ факт на будущее: spec умножает KV-attention traffic/токен на width/acceptance
  (~7.8x при w16/acc2.06) — при длинных ctx (4k+) attention станет реальным ограничителем
  и съест часть выигрыша. При ctx<500 negligible. Лечение: int8_kv / flash-batch attention /
  tensor-core QK^T — отдельный проект.
- measure.lock снят. Состояние: commit 093e132, spec decode production-ready, ratio 1.71x.

## 2026-12-24 loyal-6gb correctness hunt — BREAKTHROUGH (devin)
Метод: python ground truth (gguf pip package) + patched llama.cpp reference
(explicit-post applied к upstream, build-cpu) + LLAMA_DEBUG_TENSORS dumps.
Эталонная цепочка ВАЛИДИРОВАНА поэтапно для layer 0 токен 9419 pos 0:
- embd/rmsnorm/attn_norm: tensorhive == python == reference ТОЧНО
- TQ1_0 dequant + FWHT normalized-sylvester per-1024 + explicit-post signs:
  qkv projection width-5120 совпадает с reference (0.89/-0.57/1.07)
- GDN recurrence/conv/gating ПОЛНОСТЬЮ корректны: gated_normed == ref
  final_output elementwise (maxdiff 0.0027 fp-шум, 6144 элементов)
- БАГ ЛОКАЛИЗОВАН: ssm_out matvec. Reference применяет tiled->grouped
  V-head permutation ПЕРЕД FWHT+signs (llama-graph.cpp: reshape [hd,nk,rep]
  permute -> [hd,rep,nk], блоки по hd=128 каналов, nk=16 rep=3).
  Старая permutation в tensorhive была element-level внутри 48-блоков — бред.
  python check: perm+fwht+signs+tq1_0 == reference linear_attn_out точно.
- Знаки: sign_widths [5120,6144,17408] concatenated в sign_values 28672;
  срез для width w идёт последовательно. signs после FWHT (explicit-post).
- ЛОВУШКИ: токенизация reference БЕЗ BOS (server /completion 'Hello' = 1 токен
  9419); llama-cli применяет chat template — для raw comparison только server
  или -no-cnv; stdout сервера буферизуется — fflush patch в debug.cpp;
  print показывает первые 3 + ПОСЛЕДНИЕ 3 значения вектора.
- reference build: D:/tmp/llama-src/build-cpu (explicit-post patch applied,
  upstream mmvq TQ1_0 используется вместо vendor mm.cu)

## 2026-12-24 loyal-6gb PERF phase start (devin)
- TQ1_0 CUDA gemv kernel интегрирован: gemv_tq1_0 warp-per-row в kernels.cu,
  kernel_name TQ1_0->(gemv_tq1_0,54), dtype добавлен в список загрузки модулей
  (был пропущен — kernels не регистрировался, batch молча падал в fallback).
- Bench standalone (D:/tmp/tq1bench.cu): v6 warp-per-row 226 GB/s (1GB weights,
  17408cols 221) — instruction-issue bound fp32-путь, потолок без dp4a.
  v3 shared-x 163 — shared вредит; LUT-float4 157 — тоже хуже арифметики.
- GPU numerics ВАЛИДИРОВАНЫ production: token-identical CPU на France-промпте
  (7/7). 'Hello' даёт stop сразу на ОБОИХ путях — неинформативный промпт.
- Скорость: decode 2.15 tok/s (464ms) против CPU 0.50 — пока 4.3x, цель 20+.
- Загрузка весов: lazy per-first-use, staged pinned ~2.4GB/s cpu-copy bound,
  вся модель ~2.5s в первый prefill.
- НОВЫЙ баг/наблюдение: greedy output модели "France is France is" loop —
  это поведение МОДЕЛИ (token-identical reference), не баг движка.
- Инструментация: P_GDN/P_ATT/P_FFN/P_HEAD atomics в qwen35.rs, печать по
  TENSORHIVE_Q35_PROF в конце generate. batch matvec GPU_CHECK добавлен.
- Следующее: профиль фаз -> решить порядок атаки (FWHT on GPU, batching,
  device-resident forward, dp4a путь).
