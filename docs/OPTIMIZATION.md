# TensorHive: план максимального ускорения и улучшения

Документ — анализ текущего кода и список следующих доработок. Это план, а не
отчет о уже сделанных оптимизациях: новые ожидаемые выигрыши ниже являются
оценками и требуют замера на самом ноутбуке. Замеры на ноутбуке сильно
плавают от температуры GPU, поэтому сравнивать нужно чередующиеся прогоны
A/B/A/B и медиану, минимум одну холодную и одну готовую модель.

## 1. Что уже работает и где мы сейчас

Аппарат: RTX 5090 Laptop 24 GB VRAM + Core Ultra 9 285HX + 64 GB RAM + NVMe.
Основной тестовый образец: `qwen2.5-coder-7b-q4_k_m.gguf`.

Проверенное сейчас:

- Q2_K–Q6_K/Q8_0 GEMV, де-квантизация на GPU, f16 cuBLAS и Q8 int8 MMA
  (`gemm_q8_batch`, `mma.sync.m16n8k32.s8`, tile 128x256, cp.async double
  buffering).
- Batched prefill с чанками, flash-ядро `attn_flash`, tensor-core attention
  `attn_cublas`, батч bias Q/K/V, fused residual+RMSNorm.
- CUDA graph одиночного decode-шага в CLI.
- Paged KV: 16-token блоки, пул, таблицы блоков на последовательность.
- Непрерывный батчинг в `src/cont.rs`: все active-запросы одним смешанным
  decode-батчем через `Engine::forward_mixed` в `src/engine.rs`.
- Сервер: один engine + scheduler thread, `--parallel N` = слоты KV-пула.
- MoE пока: роутер и expert FFN на CPU, LRU/CRF RAM-кэш экспертов, SSD через
  mmap и prefetch worker (`src/tier.rs`).

Последние локально измеренные данные (7B):

| Нагрузка | Измерено |
|---|---:|
| 1 f16/cuBLAS GEMM 18944x3584, batch 512 | ~91–95 TFLOPS |
| Наш int8 `gemm_q8_batch`, та же форма | ~104 TOPS |
| Prefill 961 токенов | 414–421 ms, ~2.3–2.7k tok/s |
| CLI decode | p50 ~17–20 ms/token (температурно) |
| Сервер, 4 параллельных запроса по 48 токенов | агрегат 3–4x `--parallel 1` |
| Batched mixed decode-probe без HTTP | batch 2 ~35 ms, batch 4 ~39 ms/step, A/B нестабильно |

Главные узкие места — не «модель слишком большая», а эффективность памяти и
ядер: наш int8 GEMM уже быстрый для prefill, но де-квантизированный Q8-кэш
занимает ~2x против Q4_K, а decode-GEMV использует пропускную способность
драматично слабее cuBLAS/llama.cpp.

## 2. Приоритеты: от максимальной отдачи к долгосрочным

| Приоритет | Доработка | Главный эффект | Сложность |
|---|---|---|---|
| P0 | Переписать decode dp4a GEMV/batch GEMV | 7B decode и batch 1–4 | Средняя |
| P0 | Q4_K/Q6_K прямо в int8 MMA (`gemm_q4_batch`, mmq-few) | decode-батч 2–24, prefill, VRAM | Высокая |
| P1 | Чанковый prefill внутри текущего decode-батча | p95 сервера | Средняя |
| P1 | CUDA graph для серверного decode-батча | host launch overhead | Средняя |
| P1 | MoE routing top-k на GPU | убрать main latency MoE | Средняя |
| P1 | Expert FFN с GPU tier'а | большой MoE jump | Высокая |
| P2 | Prefix caching поверх paged KV | повторный prompt/RAG | Средняя |
| P2 | Tensor-core/paged attention с GQA reuse | длинный контекст | Высокая |
| P2 | Pinned SSD tier + f16/Q8 experts VRAM | большие MoE | Высокая |
| P3 | CPU SIMD VNNI, ARM NEON, OpenCL kernel improvements | CPU/мобильные | Средняя |
| P3 | Полноценная native hybrid-архитектура (qwen35) | только availability | Очень высокая |

Рекомендуемый следующий шаг — **P0: замерить и улучшить именно decode-GEMV,
потом новый малобатчевый Q4 MMA**. Он устраняет корень проблемы вместо замены
нейронного вычисления на более тяжелый f16-путь.

## 3. P0-A. Исправить узкое место decode-GEMV

### Где

`src/cuda/kernels.cu`:

- `gemv_q4_k_q8`, `gemv_q6_k_q8`, `gemv_q8_0_q8` — single-token dp4a GEMV.
- `gemv_q4_k_batch`, `gemv_q6_k_batch`, `gemv_q8_0_batch` — батч dp4a.
- Макросы `ROW_SPLITK_INIT/DONE`, `ROW_BATCH_INIT/DONE`.
- `gemv_q*_dp4a` и `gemv_dev_batch` host glue в `src/cuda.rs`.

### Что не так

1. **Один блок на строку, внутри 4 warps** (`warps=4`, block=128). Для крупных
   матриц это много маленьких блоков с большой стоимостью occupancy/редакции.
   Минимальные эксперименты показывают заметную разницу между GEMV и cuBLAS
   GEMM по байтам/сек. Нужен профилировочный прогон (Nsight Compute, либо
   `TENSORHIVE_GEMV_WARPS` сетка + таймеры) прежде чем выбирать форму.
2. **`ROW_BATCH_INIT` копирует целую строку в динамическую shared по одному
   байту на поток** (`smem[i] = w[row * row_bytes + i]`). Это нужно только для
   переиспользования весов среди нескольких токенов, но при batch=1–4
   перекрывает выигрыш от dp4a и создает дополнительную синхронизацию. На
   batch=128 копия выгодна, на decode обычно нет.
3. **Для каждого токена повторно декодируются одни и те же scales**:
   `h2f(blk)`, `h2f(blk + 2)`, `scale_min_k4` — внутри цикла по токенам.
   Их нужно вычислить один раз на superblock и держать в регистрах/shared.
4. **Нет векторных 16B загрузок весов**. На современном GGUF-блоке Q4_K/Q6_K
   допустимы 32-bit/128-bit чтения минимум на длину внутри superblock,
   а Q6_K/Q8_0 требуют аккуратного 2-byte load (уже сделан в других ядрах).
5. **Каждый GEMV отдельно переквантовывает активацию**. Для Q/K/V это один
   и тот же activation vector, который трижды проходит `quantize_q8*` в
   `gemv_dev_dp4a`/`gemv_dev_batch`. То же для gate/up. Есть кэш на batch
   scratch, но ключ по pointer/shape не используется.

### Как улучшать (поэтапно)

1. Сделать **single-token split-кодировку без shared round trip**:
   - warp/несколько warp на один или несколько row-блоков;
   - `__ldg`/`__restrict`, aligned 32/128-bit vector loads там где GGUF layout
     гарантирует alignment;
   - заранее вычисленные d/scales/m в регистрах, негабаритные warp IDs не
     дублировать;
   - аккумуляцию в fp32, вывод split-K через second kernel вместо
     `__syncthreads`-reduction на каждой маленькой строке.
2. Для batch 2–24 вместо `gemv_q4_k_batch` использовать новый малобатчевый
   **Q4 MMA** (следующий пункт), то есть не наращивать batch dp4a.
3. Для prefill batch kernel оставить веса в shared, но загружать векторами и
   не делать byte-by-byte copies.
4. Закэшировать Q8 активацию по `(pointer, n, generation)` и переиспользовать
   для Q/K/V и gate/up. Опционально обобщить на один multi-output QKV GEMM.
5. Проверить `TENSORHIVE_GEMV_WARPS=1,2,4,8,16` на реальных формах:
   `[3584,3584]`, `[18944,3584]`, `[3584,18944]`, `[vocab,3584]`. Для выхода
   152k vocab GEMV может требовать другой split-K, чем narrow attention-кэши.

### Проверка

- Точность против CPU `quant::dot_q8` и Python-референса на Q4_K/Q6_K/Q8_0.
- CLI p50/p95, не только avg; prefill тайминг отдельно от decode.
- Kernel metadata через `-Xptxas -v`: регистры/спиллы, local spills=0.
- Тест `batch_prefill_matches_sequential_logits` должен остаться `worst=0`
  или tolerance, который явно задокументирован.
- Не смешивать старый и новый результат без отчетной таблицы по формам.

Ожидаемый эффект: оценочно **1.5–2x** decode-single сокращение разрыва с
llama.cpp, и лучше базовая производительность batch 1 в сервере. Это оценка,
подлежит замеру.

## 4. P0-B. Нативный `gemm_q4_batch` вместо f16/Q8 weight replica

Это самая важная архитектурная доработка после исправления GEMV.

### Идея

Оставить Q4_K/Q6_K/Q8_0 веса **в исходном сжатом виде** и распаковывать их
прямо в MMA-registers. Мы уже имеем накопление `int32` через
`mma.sync.m16n8k32.s8` в `gemm_q8_batch`. Для Q4 достаточно заменить загрузку
A/weights:

- Q4_K: 256 значений в superblock 144 bytes, 8 подблоков по 32 значений.
- `sum_i q4_i * q8_i` сразу идет через int8 MMA (nibble в int8).
- Итог блока — `d * sc_quan * sum + dmin * m_correction` с `dmin*m` и суммой
  кодов activation (`qsum`), как уже реализовано в наших dp4a GEMV. Для Q6_K
  аналогично с packed 6-bit/sign offset.
- Q8 activation и его scales/sums — наш текущий `quantize_q8_batch` почти Q8_1;
  нужно также сохранять `sum(q)`, либо отдельный scale-sum kernel.

### Референсы для переноса

В `C:\Users\user\AppData\Local\Temp\opencode\research\llama.cpp\ggml\src\ggml-cuda`:

- `mmq-load-tiles.cuh` — block->tile layout и трансформация Q_K superblocks.
- `mmq-vec-dot.cuh` — как K-quant scales применяются между MMA tile outputs.
- `mma.cuh` — fragment layouts, ldmatrix, `tile<16,4,int>` A, `tile<8,4,int>` B.
- `mmq-few.cu`/`mmq-few.cuh` — ключевой паттерн именно для **2–24 колонок
  activations**, а не только для большого prefill. Это ближе к нашему серверному
  decode-batch, где `slots` обычно 2–8.
- `mmq-config-blackwell.cuh` — tile configs/occupancy для sm_120 сравнения.
- `mmid.cu` — grouped expert batching для следующего MoE-пункта.

Напрямую копировать mmq целиком не обязательно: у нас уже есть
double-buffered cp.async и рабочая эпилог-логика scaling per-32. Нужна
соответствующая loader часть + Q4 packing/fragment conversion.

### Интеграция

- Новый `Cuda::gemm_dev_q4_batch` и `weight_q4_tile` (или reuse `weight_ref`
  с новым `Kind::RawBlock`, без полной f16 копии).
- Для batch 2–24: маленький N-tile по образцу mmq-few, не наш текущий
  128x256, который теряет почти весь tile на decode. Для prefill >64/384
  использовать поверхности текущего `gemm_q8_batch` плюс упакованный Q4 loader.
- Batch=1 оставить оптимизированный single-token dp4a GEMV из P0-A.
- Не выделять f16/Q8 replica для continuous batching, если Q4-native MMA
  покрывает нужный batch. Это устранит серьезную проблему с VRAM overhead
  нынешнего `prefer_f16`.
- `TENSORHIVE_NO_Q4_MMA=1` для fallback.
- Для MoE не смешивать f16/Q4 GEMM c top-k routing, пока не гарантирован
  токен-идентичный путь и не обозначен порядок отсева.

### Ожидаемый эффект и риски

- Более низкий VRAM, отсутствие mass f16-dequantize и mass copies. Q4_K имеет
  0.5625 B/value, Q8 replica ~2x этого; cuBLAS f16 ~4x.
- Для decode-batch потенциально и лучше latency, и **3x+ throughput** — но это
  прогноз, не подтверждение. Проблема не в одной пропускной способности: нужно
  найти правильный int8 tile layout/регистры/scale epilogue.
- Легко получить правильное на 80% значение GEMM с совпадающим top-1 логитом
  на коротком prompt, которое все равно вредит длинной генерации. Поэтому
  проверка должна быть bit/NLL-level не только smoke.

Проверка:

1. Случайная Q4_K матрица: сравнить `W*x` с CPU dp4a и текущим Q8 MMA.
2. Полный 7B `worst logit diff` против sequential dp4a (target ~0 для exact
   int quantization path, или явно квантованный малую дельту).
3. 20–50 greedy tokens на разных длинных промптах, включая non-repetitive.
4. Проверка на 24B при VRAM-limited conditions — именно там текущий
   Q8/f16 replica будет самым проблемным ограничением.

## 5. P1. Непрерывный батчинг: довести до полноценного scheduler

### 5.1. Chunked prefill внутри decode-шага

**Где**: `src/cont.rs` (`admit`, `decode_step`, `step`), `src/engine.rs`
(`prefill_seq`, `forward_mixed`).

Сейчас перед первым decode-шагом вызывается полный `prefill_seq`, поэтому
второй пользователь приходящий с длинным prompt временно замораживает других.
Хотя `forward_mixed` уже умеет разбирать группы paged decode + prefill rows,
scheduler пока этим не пользуется.

План:

- Привести request к состояниям `prefilling {progress, kv}` и `active`.
- В каждом step набрать: все decode rows + ограниченный чанк prompt-токенов
  (`TENSORHIVE_PREFILL_CHUNK`, стартовый кандидат 128/256; параметризовать).
- `logit_rows` = decode rows + последняя строка последнего prefill-чанка.
- `add_batch`/`rmsnorm`/FFN batches уже работают над всеми rows; KV store
  работает paged, attention разделяет singleton groups и prefill groups,
  как реализовано в `forward_mixed`.
- Prefill group: `kv_gather_paged` + flash/cuBLAS/scalar attention по текущему
  выбору; singleton rows — один paged attention launch, желательно сгруппировать
  их отдельным вызовом, а не по одному ядру на row.
- Учитывать fairness: длинный prompt не должен монополизировать prefill
  мини-батч. Счетчик `stats.prompt_progress`, метрика inter-token step latency.

Проверка: 4 запроса одновременно + один входящий prompt на 2048 токенов, где
на long prompt не будет долгой «заморозки» decode других.

### 5.2. CUDA graph для смешанного decode-шага

**Где**: `forward_mixed` GPU path, `FwdState.graph` референс в
`forward_device`, `src/cuda.rs` graph funcs.

У нашего decode-batch уже есть данные для capture:

- batch фиксирован (можно делать кеш графов по batch sizes 1..slots);
- `pos_multi`, `tbl_multi`, embeddings upload — host-side перед replay;
- `positions`, block tables, `attn_paged_batch` токены в device памяти;
- scores/probs layout зависит только от batch, `table_stride` надо зафиксировать
  именно как `max_blocks`, а не менять со временем длины последовательности.

Ограничения:

- Графы только для чистого decode шага (нет prefill groups).
- Запрещать capture до стабилизации weight cache и `tensors_f16`/Q4___cache,
  как уже сделано в CLI.
- MoE не захватывать — там host expert work между kernels.
- При изменении slots/chunk или ошибочном capture корректный rollback.

Ожидаемый эффект: меньше launch gaps и стабильнее p95; нужен замер server HTTP.
Не утверждать, что цифры будут равны CLI single-sequence.

### 5.3. Prefix caching на paged KV

**Где**: pool/table в `src/engine.rs`, admission в `src/cont.rs`.

Для general RAG/repeated system prompt:

- Делить каждый prefix на 16-token блоки, по содержимому хэшировать
  `(model_id, tokens[..block_end])`.
- Кэш: `hash -> {physical_block, ref_count, last_used}`. Блок становится
  shareable, только когда заполнен полностью.
- Lookup должен найти самый длинный совпадающий валидный prefix (не хеш всего
  промпта, иначе проигрывается каждое малое изменение).
- Новый SeqKv заимствует table с refcount, доканчивает prefill только с
  первого miss position.
- После окончания запроса `free_seq` уменьшает refcounts, а не сразу
  возвращает shared-блоки в pool. LRU для cached но unused block keys.
- RoPE-major expectation: absolute positions сохраняются, если prefix
  совпадает ровно до block boundary. Короткий последний блок не передается.

Тесты: последовательный full-prefill vs cache hit produce same text; блоки
остаются корректными при двух одновременных запросах; нет use-after-free при
cancel/free. Это измеряемый win в TTFT, не decode tok/s.

### 5.4. Per-request metrics

Добавить (логировать при желании через env, не засорять API):

- active mini-batch, prefill tokens per step, decode tokens per step;
- prompt token throughput с/без cache;
- p50/p95 per request step latency, waiting time;
- pool free blocks, rejected queue depth (не дискардировать запросы!);
- early exit reason context/EOS/cancel/pool error.

Это упрощает будущую работу по scheduling priority и показывает реальный
прогресс пользователю.

## 6. P1/P2. MoE: перенос цена прохода слоя с CPU на GPU

### 6.1. Router top-k и routing batch на GPU

**Сейчас**: `moe_ffn`/`moe_ffn_batch` в `src/engine.rs` считает router через
CPU `Model::matvec`, softmax/sort и сбор гетерогенного `by_expert` map.
`forward_mixed` выгружает `b.norm` полностью `[batch][n_embd]` каждую MoE layer.

Порядок:

1. Считать router `ffn_gate_inp.weight` на GPU (есть `dev_gemv_batch`).
2. Одним fused top-k kernel: per token softmax, top-k выбор + сумма весов,
   опционально renormalize по `n_expert_used` (Qwen2-MoE не нормирует, значение
   `norm = 1` сохранить!).
3. Возвращать на host только `rows x top_k` ids + weights, либо строить grouped
   expert matmul прямо на device.
4. Shared expert Qwen2-MoE: текущая формула `sigmoid(ffn_gate_inp_shexp)` и
   separate `ffn_gate_shexp`/`up_shexp`/`down_shexp` должна остаться нетронутой.

Референс: `topk-moe.cu` (`topk_moe_cuda` softmax warp specialization),
`ggml-moe.cu`/`moe-weighted-reduction.cu` для масштабирования суммы
`weight * expert_out`.

Эффект: снижение объёма host sync с настоящего `[batch][n_embd]` до top-k rows.

### 6.2. Expert FFN на GPU, с сохранением RAM/SSD tiers

Самый большой оставшийся боттleneck MoE.

Вариант аккуратной интеграции:

- Класс экспертов A (горячие): VRAM/resident packed Q4 — молотить grouped Q4 MMA
  или существующий `gemv_dev_batch` на activation rows.
- Класс B: RAM packed Q4 (current tier), с prefetch worker. Поднять в VRAM
  pinned temporary buffer только для текущих routed experts (с double buffer).
- Класс C: cold SSD — продолжать тот же `madvise(WILLNEED)` +
  `PrefetchVirtualMemory`, на Windows GDS нет, требуется fallback pinned
  host-to-device, без "macOS/Linux-only" архитектурной завязки.
- Собирать разные routed experts (`by_expert`) в один grouped launch batch по
  форме mmid.cu, эксперт-weights используются всеми client rows.
- Continuous batch улучшает shape: один токен на expert per request мало,
  k tokens (несколько запросов) легче переиспользуют один GPU weight tile.

Серьезные проблемы, которые надо решить явно:

1. **Fingerprint primitives match**: Q4 GEMV cpuroute выбирает discrete
   experts; допуск f16 может перевернуть решение top-k. Сначала exact integer
   FFN (Q4 MMA/dp4a) и проверка greedy parity с CPU.
2. **Layer budget vs expert budget**: VRAM занят dense кэшем и KV. Фиксировать
   лимиты: `--vram-share`, expert-cache-mb / new VRAM experts cap,
   fallback RAM CPU path с явным предупреждением, не умирать mid-forward.
3. **Synchronization**: запуск эксперт-FFN не должен заставлять ждать
   host mmapped slice на основном stream, иначе выигрыш GPU-FLop теряется.
   Нужна параллельная upload stream и event per expert только для routed-класса.
4. Windows GDS: уже известно, что нельзя рассчитывать на него. Не строить
   план «скорее всего GDS появится»; измерить достижимую pinned+copy path.

### 6.3. MoE incremental checkpoint

**Начать с Qwen1.5-MoE-A2.7B Q4_K_M**, чтобы сравнить с текущими замерами
(~7 s prefill 86 tokens против явного старого лимита). Потом Devstral 24B;
Mixtral 8x22B 80 GB remains SSD-bound, VRAM RAM staging quality будет
определяющим.

Метрика fix:

- `prefill_ms`, `token_ms`, expert hit/miss/evict;
- сколько bytes реально прочитано SSD vs из RAM vs resident VRAM;
- время between CPU act download to expert-out upload per MoE layer;
- max expert batch share resident VRAM;
- greedy parity CPU exact vs GPU MoE.

## 7. P2. Attention: меньше стоимости длинного контекста

### 7.1. Paged decode attention

**Где**: `attn_paged_batch`, `attn_paged_int8_batch` в `kernels.cu`, CUDA
wrappers, вызов `forward_mixed` для singleton rows.

Сейчас один block per (query head, row), каждый из 7 GQA query heads
повторно читает один и тот же K/V sequence, scalar dot produkt и потом V
accumulate. При длинном контексте это дороже launch graph count.

- Плитка K/V на 16/32 позиции, shared reuse для всех query heads KV-group.
- Online flash softmax (не двойной проход через `scores`), masked causal окна
  (для paged mixed decode rows им всегда full prefix, prefill rows используют
  текущие gather+tiled и в режиме prefill+decode не смешивать корректность).
- Int8 vertex: fast int dot product dp4a K^T * Q (horizontal scale reduction
  по группам после accumulate); отдельно int8 K per-head scales.
- Один kernel мини-batch per `(kv_head, row)`, scores reduction per thread
  group — обязательная parity test с `attn_batch` scalar.

### 7.2. Tensor-core prefill attention

Текущий `attn_cublas` уже показывает tensor-core ускорение (проверено: ctx=2048
1.04 ms против flash 5.18 ms) но требует whole-context f16 K/V и scores/probs
staging. `attn_flash` пока hard-coded `hd=128` (stories15M 64 skip, многие
модели hd=64/80 excluded).

Доработки:

- Перенести FA MMA style из `fattn-mma-f16.cuh`/`fattn-tile.cu`: QK^T/PV
  tensor cores sinarily с online-softmax на K-tile. Предназначено длинным
  промптам/большим batch, где attention O(P²) начинает доминировать FFN.
- Поддержать `hd=64,96,128` без odd-head_dim fallback regression. Для
  weird dims fallback scalar доказанный корректный.
- If paged native prefill: gather K/V уже дешево, большой контекст может
  потребовать block-wise правильного chunked gather, которой нужно не терять
  фрагменты prefix.
- Когда attention мало относительно GEMMs, не делать его новым
  производительным регрессом: выбирать путь по измеренной latency, а не
  "flash is always faster".

Не приоритет по сравнению с Q4 MMA until демонстрируется bottleneck при
активно используемом ctx.

## 8. P2/P3. Loader, SSD tier и CPU fallback

### 8.1. Передача, не GDS

`src/tier.rs` уже копирует из mmap в RAM background worker + madvise + CRF. Для
Direct GPU host transfer:

- выделять постоянные pinned buffers `cuMemHostAlloc`/`cuMemHostRegister`,
  заполнять в worker и делать `cudaMemcpyAsync` на отдельном stream с
  событиями (on native CUDA available). Ограничить size, не загружать весь SSD
  рабочий массив в VRAM.
- Тестировать против pageable: PCIe latency copies попеременно recorded,
  а не claimed 2x upfront.
- Использовать тот же pinned pool для big act/expert hand-offs, пока MoE GPU FFN
  реализован.
- On Linux опционально GDS O_DIRECT уже убереть из сторонней задачи; Windows
  fallback не блокируется.

### 8.2. CPU GEMV батч path

- `QuantMatrix::matvec_multi` (`src/tier.rs`) уже читает expert weight row один
  раз и считает dot-product для всех client activations. На CPU при batch > 1
  это обязательный minimum; важно не возвращаться к N раз decode матрицы.
- Общий `Model::matvec` (`src/model.rs`) проходит rows через rayon, но temp
  буферы пересоздаются. Проверить VNNI/dot-product dispatch по реальным CPU
  flags: AVX2/AVX512-VNNI при поддержке; нужен отдельный NEON путь.
- Не оставлять неявное `unwrap_or(0.0)` на CPU integer dot (model.rs) —
  неподдержанный/поврежденный вес должен быть ошибкой, а не нулевым слоем.
- CPU `forward_cpu_at` сейчас всегда вычисляет logits (`output.weight` или
  `token_embd.weight`) даже для prefill rows, чьи logits не нужны. Разделить
  hidden forward и LM head: `logit_rows` уже содержит нужные позиции. На CPU
  это особенно дорого, vocab 152k.
- Fallback coding: не заставлять CPU paths лезть в GPU scratch и vice versa;
  текущее `!gpu_ok` выделенно host-KV, и его нужно сохранить как clean fallback
  для бюджета VRAM и типов, не поддерживаемых new MMA.

### 8.3. Benchmark harness и алгоритм правильности

До оптимизаций добавить в отчеты автоматическую таблицу по формам,
а не один общий bench:

```
shape [rows, cols, batch], ctx, dtype | kernel1 ms | kernel2 ms |
effective GB/s | effective TFLOPS | max logit error |
```

Контролировать:

- warmup устройства + повторы + медиана;
- не запускать параллельные тяжелые тесты GPU;
- никаких "ускорений" по bench со скрытым старым кэшем/новой f16 replica;
- отдельно время first weight upload/dequantize и steady-state;
- prefill vs decode vs mixed batch vs server HTTP latency;
- `cargo test --release` и `verify.ps1`, отдельно `--nocapture` output для
  цифр worst logit diff (не только `PASS`).

Полезно сделать не юнит-мок, а проверочный **offline-набор текстов**:
fixed prompts с exact greedy и perplexity/KL(current_weights), где low-bit
weight reproduction это не просто расстояние матриц, a model quality.

## 9. Собственные найденные оптимизации (не перенос из референсов)

Это отдельные найденные проблемы именно нашего runtime/design. Часть из них
может дать больший совокупный эффект, чем еще одна публикация нового ядра.

### 9.1. Пул VRAM вместо `cudaMalloc/cudaFree` на горячем пути

**Где**: `Cuda::alloc`, `alloc_buf`, host weight upload/dequantize
(`upload_f16_gpu`, `weight_q8`, `upload_raw`), `FwdBatch` caps, `scratch`.

Сейчас CUDA runtime allocation используется напрямую под временные source
буферы, весовые replica и изменение batch-capacity. Это:

- дорого само по себе;
- может синхронизировать device (`cudaFree` исторически вмешивался в async
  work), поэтому первый prefill/weight prep тормозил сильнее, чем реальный
  алгоритм;
- делает время появления нового batch размера на сервере непредсказуемым.

**Идея**: собственный VRAM suballocator:

- большие блочные сегменты например 64/256 MB, выровненные по 256 B;
- free lists размерных классов для маленьких scratch/int буферов;
- persistent allocations (weights, KV) живые всё время engine;
- временные allocations возвращаются в pool с stream-generation marker
  (reuse только после event за этим stream), а не `cudaFree`;
- accounting остаётся в тех же `used`/`budget`, чтобы не превысить
  `--vram-share`, и pool добровольно cash-reclaims на memory pressure.

Это разом дает звонкий лаг first-model-warmup, частые mixed-batch размеры и
MoE/exact GPU stage uploads. Делать до MoE GPU FFN, потому что там
потребность в transient expert pool станет основной.

### 9.2. Асинхронное мелкое host->device staging

**Где**: `forward_device`: `upload_bytes(&f.pos, 4)` и `upload(&f.x, embedding)`
каждый токен; `forward_mixed`: positions, block tables, embeddings в каждом step.

Много малогабаритных `cudaMemcpy` host-to-device стоят на нашем главном
стриме и способны делать host+device wait. Решение:

- pinned ring buffer маленьких слотов (pos 4B, table 16 KB, embeddings
  Nx15 KB), записи `cuMemcpyAsync` в stream;
- слот нельзя повторно использовать до event completion, кольцо слотов
  по нескольким decode steps вместо sync wait для каждого;
- граф по-прежнему может ссылаться на fixed device buffers, а не на pinned,
  поэтому capture-safe.

Переводить fused `positions`/`tables`/embedding upload на один batched copy
вместо нескольких мелкие copies. Это удобно замерить по inter-token latency
и enqueue time, а не общему bench.

### 9.3. Кэшировать Q8/f16-активацию один раз на входной буфер

**Где**: `dev_gemv_batch`, `dev_gemv`, `gemm_dev_q8_batch` и scratch.

На входе Q/K/V слоя стоит один и тот же `b.norm` после attention RMSNorm,
а на входе gate/up — общий `b.norm` после FFN RMSNorm. Но наш wrapper
конвертирует одинаковый вход почти для каждого GEMM повторно: Q/K/V
повторно вызывают `quantize_q8*`, gate/up снова делают то же самое, a F32
to f16/Q8 преобразования идут отдельно в соответствующих ветках.

Добавить scratch staging `(input_ptr, elems, stage_generation)` с Q8
кодами/scales/sum и отдельно f16 staging. Тогда Q/K/V и gate/up используют
одну общую конверсию вместо трех/двух за слой. При записи в norm
инкрементировать `stage_generation`, чтобы не прочитать устаревший буфер
после `add_batch`/следующего слоя. Ключ по имени тензора здесь не подходит:
меняется именно входной activation buffer.

Профит: сотни меньше конвертов/launches на batch, без изменения математики.
Отдельный тест на stale-стадии нужен: ни один батч не должен получить
Q8/f16-представление norm от предыдущего слоя.

### 9.4. Слить следующие операции в заданном plan

Не обязательно «паттерн fused-attention» из референсов — можно слить наши
простые activation path:

1. **QKV**: одна подготовка activation и один batch-plan call на три проекции.
   Если Q/K/V-веса не лежат подряд в GGUF, используем три указателя весов
   с общим activation буфером, а не воображаемую единую длинную матрицу.
2. **Gate/Up/SwiGLU**: `silu_mul_batch` можно слить с подготовкой следующего
   GEMM входа. Это уменьшит число промежуточных чтений/переквантований по
   сравнению с полностью отдельными gate/up GEMM и последующим silu.
3. **O-projection/down/residual** пока оставить раздельными: любое слияние
   должно пройти численный паритет и доказать выигрыш на реальной форме.

Для continuous decode это особенно важно: на 1–8 rows каждое маленькое
отдельное ядро — существенная часть step latency, а не бесплатная деталь.

### 9.5. Precompute RoPE (убрать `powf` per value per layer)

**Где**: `rope`, `rope_batch`, `rope_batch_pos`, `rope` CPU.

На 7B `hd=128`, per row (28+4)*64=2048 `powf` + `sincosf` на layer и forward.
Это ~57k `powf` per token + RoPE kernel, и для всего decode-batch может
оказаться заметной компонентой, которая не отражена в GEMM профилировке.

Вместо вычисления на слое:

- однократно `freq[i] = theta^(-2i/hd)` на host при загрузке модели;
- найти синусы/cosines для max_ctx на GPU, или частоты и sincosf на GPU, но
  не powf каждый раз;
- upload lookup table одновременно с norm weights (`FwdState`/shared model,
  не отдельный кэш per sequence);
- `rope_gpu_lut`: доступ `[pos,i]`, опционально вычисление по cntx/threads
  shared reuse для GQA.

Проверка parity vs existing solution с long ctx; частота может отличаться на
последний bit f32 sin/cos, поэтому замерить not just "same shape" а копировать
host/GPU native sine where bit exact needed. Замерить pointwise delta, потом
объявить остаётся ли опция bitwise default.

### 9.6. Cost-based auto-tune вместо константных порогов в коде

**Где**: `TENSORHIVE_F16_MIN_BATCH`, `TENSORHIVE_Q8_MIN_BATCH`,
`TENSORHIVE_FLASH_MIN_BATCH`, attention `est_work >= 55_000`, prefill chunk,
`TENSORHIVE_GEMV_WARPS`, new Q4 MMA small-tile selection.

Жесткие пороги были хорошим быстрым experimental tuning, но смена GPU/типа
тензора/ctx/thermal состояние all shifts. Лучше:

- при первой загрузке модель/GPU калибруется серия одинаковых kernel calls
  (tiny microbench, однократно, <1 s) для основ matvec rows;
- оцениваем варианты по моделе стоимости:
  `bytes/GBps_effective + kernel_launch_cost` против
  `FLOPS/TFLOPS_effective + tile_padding_penalty`;
- хранить победившую конфигурацию per model config + GPU arch, не GPU-unique
  host full spec (можно json cache рядом с model, или повторить calibration
  при GPU reinit);
- runtime choose в паттерне `f16/dp4a/Q4` и flash/cublas/scalar, без
  длинной цепи environment flags ручных production tuning;
- необучаемый initial default остаётся fallback/profiled config file отсутствует.

Это даст прозрачное объяснение почему такой путь выбран и логируемый cost.
Здравый guard: не degradation при calibration failure, и `TENSORHIVE_*` env
продолжают override для тестов.

### 9.7. Adaptive mixed-precision cache: по тензору, а не всё сразу f16

`prefer_f16` помог continuous batching, но порождает дублирующую копию Q4+f16
и не работает для крупных моделей, куда и нужен offload.

Вместо глобального выбора:

- кэш типов по тензору (`Kind::Quant/F16/Q8/Q4Native` с general capacity
  planner, not sure separate maps until VRAM accounting global);
- первые/горячие матрицы в Q4/native, LM head и attention output возможен f16
  при available capacity / user preference / profiled benefit;
- `weight_generation` global generation should invalidate only graphs for
  changing buffers, not wipe entire cache: dynamic weight path prohibits
  CUDA graph for those layers unless pointer remains same allocated slot;
- MVP rule: never separate f16 and quant copy for same tensor in steady state
  (explicitly relocate and release on transition if budget pressure).

Это отличие от default llama.cpp mmq (который по dtype выбирает сразу весь
набор тензоров): наш memory-tier нужен именно под per-model limits, нельзя
считать все модели Q4 7B.

### 9.8. Делаем sampling не 152k-словарной sync problem

**Где**: logits finalization `forward_mixed` (vocab downloads), `ContEngine`
с native `Sampler`.

Сейчас на каждом decode step скачиваем `selected_count * vocab * 4` floats
со всего GPU (для Qwen ~0.6 MB/request). При batch 8 до 5 MB/step + sync.

- Greedy: GPU partial argmax kernel per row -> đem 1 index + logit scalar
  (`nselected*8 B`), все logits вычисления на device остаются stable.
- Top-k: GPU segmented reduction выдать K candidates (top1 ×32 covers top-k
  40?) в host (index + value only), CPU sampler receieve limited top set.
- Temperature/top-p по-прежнему полный logits if need full cumulative
  probability, optional host policy not hidden lossy reduction.
- On `logit_rows` обработка grouped LM head batched is preserved.

Greedy exact matches host argmax, не только coherent. Меньше host round-trip
это значимо когда мы начнем уменьшать single-step GEMM в sub-ms territory.

### 9.9. Memory-pressure preemption/recompute вместо KV pool error

**Где**: `ContEngine::admit/grow_seq`, `Engine::free_seq`, `SeqKv`.

Сейчас `parallel=slots` ограничивает число активных последовательностей,
а пул имеет `slots * ceil(ctx / 16)` блоков. Это защищает от простого
OOM, но не управляет очередью из большого числа длинных prompts/деловой
нагрузки и не объясняет пользователю, когда он получит очередь снова.

План:

- Пересмотреть queue limit и заранее контролировать `<slots` tokens, но если
  `free_blocks < needed_blocks`, вместо `fail` кандидат:
  - снимает с активного самую низкоприоритетную последовательность (FIFO или
    short/long cost metric), освобождает её blocks;
  - сохраняет `ids=history+output`, флаг progress, sampler/state, stop filter;
  - restart re-prefill когда есть resources (как recomputation, не fake
    "evicted-but-validates-late").
- Возобновление проверяется выходом token-for-token с non-preempted run,
  управление table refcounts для prefix sharing (когда появится ref cache).
- Не использовать silent truncation / drop history.

Это дало бы сервису упругость даже если slots/concurrency в настройках выше
физического VRAM. vm metric already have `free_kv_blocks`, `total_kv_blocks`.

### 9.10. Adaptive request-level speculative decoding без learned MTP

Сейчас prompt lookup draft только greedy ngram. Мы можем не обучать draft, но
control algorithm:

- Адаптировать `draft_n`/`draft_k` по rolling acceptance последних 20/100
  проверок и wall-time результату (принятых токенов/секунду, не просто hit-rate
  длиннющего draft). На бесполезном creative prompt выключать draft branch,
  на повторяющемся коде увеличивать совершенно обоснованно.
- Candidate tree, где один forward содержит несколько альтернативных suffix'ов;
  verification math остаётся точной greedy, потому что сохраняются только те,
  которые совпадают target top-1. Реальный output token-identical.
- С paged KV rollback это `seq.len` назад, allocation остаётся (спекулятивная
  вера не записывает историю shared kv blocks), без cross-seq cache pollution.
- В сервере объединять verify rows активных requests через `forward_mixed`,
  иначе prompt-lookup verification по одному request'у превращается в серию
  микробатчей. Включать speculative только когда его собственная wall-time
  accounting побеждает обычный decode.
- **Не вводить approximate logits replacement** other than exact verify: это
  сохранит output equality guarantee.

### 9.11. Конкурентный memory/work overlap для сервера

Один model, один stream можно преобразить в две очереди work items:

- compute stream: обычный transformer GEMM/attention/residual;
- transfer stream: загрузка next dense layer/expert prefills на page pool
  (`Pinned`) и upload weight;
- event per layer/dependency selected: GEMM on layer ждет только tensor event,
  не global sync. Для main dense weights already resident, это primarily MoE
  и SSD tier.
- CPU sampling/stop фильтры/run JSON handling отдельно от device enqueues
  по дошедшим logits batch, no long allocation hold locks.

Смысл: из-за slow expert layer не тормозить streaming hook ни одного другого
active sequence. Если MoE engine just returns CPU sync, это пока гипотеза,
нужен end-to-end профиль.

### 9.12. CPU/GPU batching только там, где latency реально выигрывает

Существующий `--gpu-share` делит rows per matvec. Не нужно гнаться за
нативным split для весь service, но есть два реальных use cases:

- модель не помещается VRAM: dense либо expert weights выполняются только
  на host, GPU batch per row remain с активацией on device, static
  ordinary row partition and minimal host roundtrip;
- RAM/SSD-tiered MoE: CPU считает routed-only эксперт, а GPU основной денс
  блок. Делить work по фактическим `host_ms`, `gpu_ms`, `pcie_ms`, и
  прекращать sharing, если оно замедляет шаг. Near-zero CPU share тоже
  решение, не ошибка: иногда меньше CPU — быстрее общий поток.

Практический порядок: сначала P0+Q4 native resident, потом
VRAM overflow strategy, а не globally forcing gpu_share=0.85.

### 9.13. Тепловой режим как переменная видимости, не утвилитера

Текущий `--util-cap` является duty-cycle, не hardware meter (и это правильно
документировано). Для реального sustained server load можно:

- динамически загружать NVML (`nvml.dll`/libnvidia-ml.so, optional dependencies)
  и читать GPU temp/power/SM clocks, и show them if bench JSON requested;
- опциональная `--thermal-cap`: if SM clock drops below last stable threshold,
  scheduler уменьшает active mini-batch/prefill chunk (не меняет tokens),
  мягкое временное throttling vs uncontrolled thermal jump; after cooldown
  restore.
- Логировать `gpu_temperature at bench start/end` в отчетных таблицах, чтобы
  перестать искать "мистический speedup" от пост-температуры, скрывающей
  degradations.

Важно: никакой "лжевой hardware utilization meter", показания NVML настоящие,
локальной duty cycle отдельный policy.

## 10. Правило следующего выбора

Перед каждым optimization subproject раскладывать время шага по реальным
категориям:

`quant_activation` → `weight_load/transfer` → `gemm/gemv` → `attention` →
`elementwise` → `logits+sampling` → `host allocations/syncs`.

Если гипотеза не подтверждается профилем на этих категориях, тему не
разрабатывать дальше "по инерции" просто потому, что уже есть GEMM kernel.
Для нового MMA важны не только TFLOPS, но VRAM-бюджет и batch=1..24 latency;
tile 128x256 не следует продолжать использовать для микробатчей по той же
причине, что там преобладает padding.

## 11. Сквозной план работ (фазы 23–28)

| Фаза | Что реализовать | Какой gate закрыть |
|---|---|---|
| 23 | VRAM pool + async small upload + host cleanup + GEMV profile | first-latency, stable single decode, `worst logit diff` паритет |
| 24 | Q4 native int8 MMA small 2–24 + prefill | exact CPU/dp4a match + no VRAM replica path |
| 25 | Chunked prefill в scheduler + graph для mixed decode | concurrent long prompt, p95 stable |
| 26 | Top-k MoE router GPU + grouped FFN GPU/Q4 | parity Qwen1.5 MoE, hit/miss/stats preserve |
| 27 | Prefix cache + sampling GPU + memory preemption | repeat prompt TTFT, cancellation safety/fast greedy |
| 28 | Long-attention MMA + auto-tune + thermal tools | long ctx timing, auto-tune.json, thermal visibility |

После каждого шага: `cargo test --release`, real-model greedy parity p50/p95,
`verify.ps1`, prefill/decode/server benches, обновления README/docs/registry.
Если ускорение не подтверждено — revert данного experiment, а не включать
дополнительную опцию, которая "иногда быстрее, но в целом хуже".

## 12. Чего не делать (антивыигрыши)

- Не разрабатывать еще один tile 128x256-batch кернела до конкретного профиля:
  batch один device не обеспечивает tensor-core efficiency.
- Не усиливать f16/Q8 replicas по умолчанию для крупных моделей: это
  безграничный дополнительный VRAM-budget, а ошибка посредине forward
  недопустима. Сначала рабочий fallback, потом native resident optimization.
- Не применять approximate топ-k MoE routing/нормировку, которая меняет
  выбор экспертов незаметно для пользователя. Exact integer path остаётся
  эталоном, особенно на GPU-MoE.
- Не ставить GDS/NPU/LLMLingua/learning MTP draft как сейчас следующий
  приоритет: GDS отсутствует на Windows, NPU ограничен dynamic-shape frontend,
  а другой draft-model самостоятельная research task (не free speedup).
- Не менять tokenization API и предтокенизацию ради непроверенных ускорений:
  код совместимости с реальными GGUF-файлами здесь важнее условных долей
  процента runtime. Изменения возможны только при round-trip тестах.
- Не принимать random Q4-matrix unit test как доказательство model quality.
  Случайные матрицы полезны проверке kernel layout, но качество оценивается
  реальными логитами и текстом модели.

## 13. Дополнительный аудит ресурсных границ (наш риск)

Это не просто оптимизация: перед тем как идти на смешанный prefill/decode,
нужно закрыть выделенные риски, которые видны коду конкретно.

### 13.1. Capacity должна проверяться до kernel launch

`forward_mixed` принимает произвольные `BatchRow` и пишет positions/tables в:

- `FwdState.pos_multi = ctx + slots + 64` ints;
- `FwdState.tbl_multi = (slots + 1) * max_blocks` ints;
- `FwdBatch.scores/probs` с cap вычисленной по batch;
- `FwdState.kscr/vscr = ctx * n_kv * hd`.

Сейчас seq positional checks есть: `pos < ctx`, table covers logical block,
a `logit_rows` проверен range. Но следующая mixed-prefill strategy должна
гарантировать перед upload/attention:

```
batch * sizeof(int) <= pos_multi.bytes
batch * table_stride * sizeof(int) <= tbl_multi.bytes
pos0 + prefill_group_len <= ctx
```

Если данные не помещаются, надо либо разбить вызов на меньшие rows
заведомой корректной формой, либо увеличить buffer с учетом budget, а не
падать поздно. Это типичное место hot-redevelop regression:
`same_table == false` увеличивает таблицы rows*stride, особенно при
нескольких разных prefill groups.

Группы в `forward_mixed` нужно рассчитывать с проверкой последовательной
causal-chain внутри prefill group (`rows[j].pos == rows[j-1].pos+1`) — уже
предусмотрено — и выбирать attention only если группа fits scratch.
Не предполагать что все rows имеют одну table по глобальному `same_table`.

### 13.2. Убрать ежедневный host overhead в настройках

В `batch_supported()` на каждый mixed call:

- итерируются все слои модели;
- каждый раз создаются строки `blk.{l}.attn_q/k/v` и `ffn_gate/up/down`;
- `.cloned().collect::<Vec<_>>()` добавляет allocation-level work;
- выполняется `model.tensor()` lookup и `gguf.tensor_bytes()` для всех этих
  weights, а символьные dtypes не меняются, пока модель неизменна.

`dev_gemv_batch` на каждом GEMM читает `TENSORHIVE_F16_MIN_BATCH`,
`TENSORHIVE_Q8_MIN_BATCH`, `TENSORHIVE_NO_*`; `dev_gemv` также читает env.
`forward_mixed` читает кроме них attention `force`, phase/flash preferences
per layer. Один decode step запускает эти ветки много раз.

Исправление (сразу высокий местный возврат):

- определить конфигурацию модели и режимов в `Engine` один раз: результат
  `batch_supported()`, `moe_ffn`, dtype mask, имена тензоров по слоям;
- положить env-based RuntimeConfig в `OnceLock` (production flags read once),
  оставить явный тестовый `reconfigure_from_env()` если нужны изменения
  env mid-process в ignored tests;
- логировать config в `TENSORHIVE_GPU_DEBUG` одной строкой, а не повторять
  200 lookups на каждом шаге;
- пересобирать feature/layout plan только если batch size, KV-layout,
  models or backend changed.

Это не теоретический bandwidth GEMM, а настоящая утилизация CPU time в main
thread decode scheduler, особенно если в следующем этапе мы не захватываем
каждый batch в CUDA graph.

### 13.3. Текущие `*_NS` counters — launch-enqueue time, не честное GPU time

`ATTN_NS` increment оборачивает `launch_2d` и `Instant::elapsed()` без
обязательного `sync_dev()`. Поэтому в `[prefill] attn ...` легко измерить
host enqueue cost, а не время выполнения attention kernel. `GEMM_NS` в debug
phase с `sync` точнее, но общие counters нужно интерпретировать осторожно.

Для будущих improvement reports:

- явно разделить `host_enqueue_ms`, `gpu_kernel_ms`, `sync_wait_ms`;
- на диагностике использовать CUDA events на stream (если kernels перегруппируются
  в CUDA graph — маркировка фазы по event blocks);
- предпочтение end-to-end wall time, p50/p95 and client-observed HTTP metrics;
  debug counters только объясняют distribution, не являются основным доказательством.
- при MoE calls время RAM/SSD worker надо читывать отдельным actual load timer,
  тогда только можно утверждать, что «host overlap помог».

## 14. Дополнительные собственные идеи для дальнейшего прокачки

### 14.1. Persistent tiled compile/cache для runtime kernels

При сборке без nvcc `src/cuda/kernels.cu` превращается в PTX, который JIT-ится
driver'ом на конкретный SM каждый процесс. Это дополнительная startup
стоимость перед первым prompt.

- fatbin SASS для установленных Ampere/Ada/Hopper/Blackwell plus PTX fallback
  для новых arch;
- official driver JIT cache caching без хранения platform-incompatible cubins;
- warmup main kernels at model load while GPU we already load norm/embedding
  fields, so first real generate не платит JIT latency on public bench;
- preload не должен менять timing честности bench сообщает cold vs warm run.

### 14.2. Пропускная способность в VRAM tier matrix вместо «родных флагов файлов»

Вместо разных flat HashMaps `tensors`/`tensors_f16`/`tensors_q8` с явным
cache dispersion, сделать tensor block descriptor in one place:

- source dtype,
- resident kind/address/generation,
- loaded_bytes,
- last use and why it was chosen,
- copies transferable between tiers if memory pressure.

Это позволит не превращать `prefer_f16` в вторую модельную копию, а вести
single ownership per tensor и освобождать прежний format на transition.
Особенно нужно при future per-tensor Q4/Q8/f16 choice и graph pointer state.

### 14.3. MoE prefetch budget с ценой, а не только марковским score

В `tier.rs` default prediction использует переходы прошлого layer, тип
`predict(layer, 8, 0.3)` всегда фиксированный порог. Добавить оценщик:

```
expected_gain = probability(expert_really_routed) * avoided_miss_cost
expected_cost = bytes_to_read * tier_bandwidth + worker_queue_delay
```

- при 99% cache hit прекратите prefetch (avoid wasting thrashing!);
- worker queue already >N: не ставить более низкую probability очередь;
- оценивать probability по последним `prefetch_useful`/`prefetch_wasted`, и
  separate layer hash per model.
- Честная метрика gain of prefetch only реальный wait-at-use reduction,
  not transition_count bigger.

Это сохраняет тот же RoutePredictor benefit, но не заменяет slow missing IO
на unrequested SSD amplifications at wrong guesses.

### 14.4. Состояние сервисного long-run, отдельное от throughput

Полезные параметры, которые сейчас нельзя оценить одинаково хорошо по `bench`:

- cold start/first weight prep/jit;
- 100 sequential resets in same process, проверка стаб пул memory, stats;
- 1000 requests with cancel/disconnect mid-prefill and mid-decode:
  active=0, pending released, каждый `Done` один раз, обратно free pool blocks;
- long-running `prefill/decode` mix: no unbounded FwdBatch cap realloc,
  All APIs don't garble stream utf-8 at split multi-byte punctuation;
- `pending` размер: bounded admission/backpressure вместо безлимитной очереди
  prompt IDs и sinks, пока GPU busy.

Для постоянного server важнее стабилизация step p95 и бюджета суммарной
памяти, чем один очень быстрый нагретый rollout.

## 15. Итоговая архитектура максимального улучшения

1. **Память и планирование буферов**: Q4 оставить родным resident-format,
   KV/pinned pool и stream-aware allocator, один descriptor на tensor format,
   без скрытого doubling/copies между quant/f16/Q8.
2. **GPU compute profile**: быстрый GEMV для batch=1, Q4-int8 small MMA для
   batch 2–24, native MMA для prefill, paged attention с GQA reuse вместо
   чтения одного K/V всеми query heads.
3. **План исполнения**: готовая модельная конфигурация и kernel plan на batch,
   без повторного `batch_supported()`, `format!` и env parsing на каждом шаге;
   CUDA graph только там, где layout действительно статичен, а смешанный
   prefill/decode-batch выполняется обычными запусками.
4. **Планировщик**: chunked prefill внутри decode шага, prefix caching и
   очередь + backpressure. Непрерывный батчинг расширяется одним экземпляром
   engine со shared pool, не новыми engines с конкуренцией за mutex GPU.
5. **MoE**: routing top-k на GPU и packed-Q4 expert FFN с
   VRAM/RAM/SSD-иерархией. Точность routing проверяется до заявления о
   resident expert fFN path, затем растёт residency по реальным hit-rates.
6. **Честные эксперименты**: wall-clock, `worst logit diff`, p50/p95 на клиенте,
   свобода/утечки KV-блоков и memory correctness. TFLOPS только вспомогательный
   профиль, не главная метрика завершения.

Главный выигрыш находится не в одной отдельной сложной MMA-шахте: потребуется
связать **allocate → load → convert → compute → attention → reduce → sample**
признанным plan pipeline, и убрать дубли VRAM, повторяющиеся host lookups,
буферное powf/RoPE-вычисление, повторное activation-conversion и ненужные
синхронные transfers. На том же железе это усиливает и single-token latency,
и aggregate throughput непрерывного батчинга без удорожания VRAM.


---

## Статус реализации (обновлено после фаз P0-A и P1-graph)

**Сделано и замерено (RTX 5090, CUDA 13.5, WDDM, qwen2.5-coder-7b-q4_k_m):**

1. **P0-A закрыт (коммит 4505198)**: decode dp4a GEMV переписан — warp-per-row
   с int4-векторными загрузками и `__ldcs`-стримингом. Микробенч: 836-843 GB/s
   против 604-629 у старого ядра (~100% потолка HBM 815-834 GB/s, +37%).
   Численно не хуже: rel err против f64-референса 1.07e-7 (старое 1.35e-7).
   Batch-ядра (`gemv_q4_k_batchv2`/`gemv_q6_k_batchv2`) переписаны с тем же
   lane-маппингом, что сохраняет битовую идентичность batch/decode путей
   (`batch_prefill_matches_sequential_logits`: diff=0). End-to-end decode
   p50: ~14.5ms -> ~10-11ms. Старое ядро доступно по флагу для A/B.

2. **P1 CUDA-graph для серверного mixed decode (коммит abda8a5)**: decode-only
   смешанные шаги захватываются в CUDA-граф, ключ по batch size, padded
   fixed-stride block table, захват после стабилизации weight generation.
   Mixed batch=1: 24.5 -> 11.6 ms/step (2.1x), batch=2: 95 tok/s (было ~63-86
   в зависимости от теплового состояния). Битовая идентичность graph/eager
   подтверждена тестом `continuous_batch_graph_matches_eager`.

3. **Исправлена диспетчеризация f16 (в том же коммите)**: prefer_f16/f16_cached
   заставляли decode-батчи идти через cuBLAS f16 GEMM, где веса в 4 раза больше
   байт — decode memory-bound, поэтому это было 2x медленнее (24.9 vs 11.2 ms
   на batch=1). Теперь dense GEMM-путь только при batch >= min_batch_f16
   (prefill-чанки), где он compute-bound и реально выигрывает.

**Ключевой инсайт про WDDM**: launch overhead вне графа ~45-60% шага —
любая серверная работа без CUDA graph теряет больше половины производительности.

**Следующее по ценности**: scaling batchv2 на batch 2-4 (16.5ms vs 11.2 на
batch=1 — dp4a compute в shared memory становится узким местом, это территория
P0-B native MMA); RoPE LUT; GPU argmax; lazy physical KV (VMM) из MEMORY.md.


### batchv3 decode-once (коммит 67c9273)

Мотивация P0-B пересмотрена после измерений. Тезис «нужен native MMA» опирался
на предположение о dp4a compute-лимите, но interleaved-замеры и L2-mикробенч
показали реальную картину: batchv2 был instruction-issue-bound из-за
warp-per-token структуры, где каждый токен заново загружал и декодировал
одни и те же сжатые веса. batchv3 (warp-per-row, токены внутренним циклом,
декод один раз на строку) снял большую часть проблемы без tensor-core MMA:
L2-ceiling при batch=4 вырос с 445 до 671-765 GB/s-эквивалента, серверный
aggregate throughput 71 -> 80-82 tok/s (+15%), кумулятивно против исходного
baseline 30-36 -> 80-82 tok/s (2.2-2.7x). Битовая идентичность сохранена:
per-token fp32-порядок неизменен, integer dp4a точны при любом порядке.

Отклонённые после замера оптимизации (важно не возвращаться):
- qsum/dp4a-elimination (прекомпьют сумм байт активации): не показал выигрыша
  ни в v2-, ни в v3-структуре — dp4a не является узким местом
- mma.sync tensor-core для decode batch 2-8: избыточен, узкое место не в
  compute-плотности; пересмотреть только если batchv3-подход упрётся в
  issue-bound на batch 8+


### Фьюжн ядер — отклонён после замера (важный негативный результат)

Гипотеза «зависимая цепочка ядер теряет bandwidth на границах» проверена и
**не подтвердилась**:

1. batchv3 при batch=1 даёт 844 GB/s даже на холодной памяти (L2-evasion
   тест с циклическим проходом по 240 МБ — исключает L2-кэширование). Ядра
   сами по себе стримят на роofline, 836 GB/s в исходном бенче — не артефакт
   L2.
2. Фьюжн gate+up в одно ядро (batchv3x2, битово идентичный, реализован и
   измерен) не дал никакого выигрыша: interleaved A/B с раздельными
   захваченными графами batch=2 — fused 16.90ms vs unfused 16.88ms.
   batch=1: 14.95 vs 14.84. Внутри CUDA-графа запуски ядер практически
   бесплатны, поэтому уменьшение количества ядер ничего не даёт; единственная
   реальная экономия (одна квантизация вместо двух) — ниже шума измерений.
   Реализация откачена по дисциплине measure-or-revert.

Методологическая ловушка, пойманная в процессе: env-флаги не действуют на
уже захваченный CUDA-граф — A/B внутри одного движка с переключением флага
меряет один и тот же граф дважды. Валидный протокол: раздельные движки с
раздельными захваченными графами (как в fused-ab секции probe).

Оставшийся разрыв (in-graph шаг ~10.6ms при memory-floor ~5.5-6ms) требует
per-kernel timeline профилировки (nsys/nvprof или CUDA events в eager-режиме)
— ни одна из проверенных теорий (bandwidth ядер, launch boundaries, fusion)
его не объясняет. Кандидаты на будущее: стоимость small-kernel latency floor
внутри графа, memory rampup на границах зависимых ядер, quantization/attention
overheads. Расхождение mixed-vs-single batch=1 в interleaved-замере —
артефакт 3 движков в одном процессе (VRAM pressure), в чистом замере они на
паритете (~11.2ms оба).


## 2026-04: MoE tiering для Mixtral-8x22B — VRAM/RAM frequency cache, физические потолки (незакоммиченное → коммит)

### Что построено

Mixtral-8x22B (141B, 85.6GB Q4_K_M): attention на GPU, 8 экспертов top-2 на слой × 56 слоёв.
Экспертный трафик — 19.5GB на токен при полном промахе — главная и единственная ось битвы.

1. **Zero-copy expert path** (`TENSORHIVE_MOE_ZC`, теперь дефолт): matvec прямо из mmap,
   без копирования в tier-кэш. 0.03 → 0.07 tok/s.
2. **VRAM hot-expert cache** (`TENSORHIVE_EXPERT_GPU_MB`, дефолт 8GB): три матрицы эксперта
   в VRAM, весь FFN-chain на GPU (dp4a gemv + silu_mul + axpy-fusion, 5 ядер на эксперта).
   Frequency-hysteresis admission (seen≥3 + margin над холоднейшим резидентом) — убил
   upload-churn (105s → 3.4s за 20 токенов). Без hysteresis LRU вытеснял экспертов раньше
   повторного использования — upload-шторм съедал весь выигрыш.
3. **RAM frequency cache** (`TENSORHIVE_EXPERT_RAM_MB`): pinned копии в RAM, admission
   после прогрева страниц compute-проходом. ВНИМАНИЕ: при seen≥2 churn повторился —
   admission cost конкурирует за ту же память/диск.
4. Пинning роутеров/norms в RAM при загрузке — router cost 77ms/слой → 0.16ms/слой.
5. Частотная инструментация: `[moe-freq]` coverage, `[moe-cpu]` гистограмма времени,
   `[moe-ram]` статистика.

### Честные измерения (interleaved, ctx 2048)

| Конфигурация | tok/s | Примечание |
|---|---|---|
| baseline copy-tier 512MB | 0.03 | каждый expert load — промах |
| zc mmap | 0.07 | load 0.02s, но 77ms/слой router |
| zc + router pinning | 0.13-0.19 | disk-cold reads доминируют |
| + VRAM cache 8GB hysteresis | ~0.19 | upload 3.4s, gpu-hit 23-74% |
| + RAM cache churn | 0.05 | admission storm — хуже |

### Физический потолок — почему это конец для Q4_K_M на этом железе

- **Диск измерен насыщенным: 99% util при 2063 MB/s во время генерации**
- Рабочее множество экспертов 78GB против ~45-50GB доступной RAM — thrashing неизбежен
- Частотное распределение плоское: покрытие 80% uses требует 236 экспертов (41GB),
  95% — 354 (62GB). Кэширование имеет жёсткий предел.
- Steady-state disk traffic floor: ~2-4GB/токен даже при идеальном кэше → 1-2s/токен
  минимум. Измеренные 5-7s/токен — в 3-5x от потолка, но потолок сам — 0.5-1 tok/s максимум.

### Реальный путь к usable speed (2-5+ tok/s)

Переквантование в ~52GB (Q2_K): весь рабочий набор влезает в RAM, disk traffic → 0.
Compute floor: 112 uses × ~70MB при 35GB/s parallel ≈ 220ms/токен + VRAM-tier.
- Q2_K dequant поддерживается движком (CPU float path, verified bit-exact vs reference)
- gemv_q2_k/gemv_q3_k ядра существуют в kernels.cu (float path)
- Для VRAM-cache chains нужен dp4a-вариант gemv_q2_k_q8 — TODO

## 14. Mixtral-8x22B tiering: measured physics and the Q2_K pivot (Dec 15)

### The disk wall (Q4_K_M, 85.6GB)

dolphin-2.9.2-mixtral-8x22b Q4_K_M: 56 layers, 8 experts/layer top-2,
174.38MiB per expert, 78.12GB of routed expert bytes total. Progression:

| stage | tok/s |
|---|---|
| baseline copy-tier (512MB cache) | 0.03 |
| zero-copy mmap experts | 0.07 |
| + router pinning, frequency-hysteresis VRAM cache, warming OFF | 0.10-0.19 |

The ceiling is physical, not architectural: during decode the disk sits at
99% utilization streaming ~2GB/s (measured sequential maximum 1.93-2.15GB/s
on this RAID0). Expert traffic is ~19.5GB/token theoretical minimum, and
78GB of experts cannot fit in ~48GB of free RAM - page-cache thrashing is
inherent at this size. Measured disk traffic ~15GB/token (some VRAM/page
cache hits), hence ~7-9s/token no matter what caching policy is applied.

Frequency analysis of routing (`[moe-freq]`): ~428-441 distinct experts
touched per 20 tokens; 50% coverage needs ~100 experts, 80% needs ~230
(40GB), 99% needs ~400. Caching has a hard ceiling - the heavy hitters are
few, the tail is long.

Things measured and rejected:
- **Expert prefetching/warming is counterproductive when the disk is
  saturated.** Interleaved A/B: warming ON 0.09 tok/s vs OFF 0.125 tok/s.
  Prefetch cannot create bandwidth; it only spends it on mispredictions.
  The transition predictor is trained on adjacent layers, so lookahead
  beyond layer+1 is noise by construction. Now opt-in (TENSORHIVE_MOE_WARM).
- **Explicit RAM pinning of hot experts** (frequency admission): no
  capacity added - pinned bytes subtract from the OS page cache 1:1, and
  admission copies compete for the same saturated disk. Worse in practice.
- llama.cpp calibration on the same box: also couldn't finish 16 tokens
  in 5+ minutes. TensorHive is at the hardware floor for this quant, not
  above it.

### SIMD kernels: the compute ceiling, not memory, was the binding constraint

Microbenchmarks showed parallel expert matvec capped at ~20GB/s for BOTH
cache-resident and RAM-resident working sets - i.e. compute-bound. The
"avx2" dot path was scalar unpacking feeding one SIMD multiply.

True AVX2 kernels (nibble extraction in SIMD, maddubs/madd integer dots,
lane-wise fp accumulation, one horizontal reduction per block):

| kernel | before | after |
|---|---|---|
| q4k single-thread | 1.9 GB/s | 6.2 GB/s |
| q4k parallel RAM-resident | 20.7 GB/s | 75.6 GB/s (3.6x) |
| q2k parallel RAM-resident | (float fallback) | ~30 GB/s, ~100G vals/s |

q2k note: per-BYTE throughput is lower than q4k because the same values
are packed in half the bytes; per-VALUE throughput (~100G vals/s) is what
matters and both kernels are within ~30% of each other. Machine-wide the
limit is SIMD op throughput, not memory bandwidth. Thermal noise on this
laptop is ±20% across repeated runs - microbenchmark validation below
that scale is meaningless here.

### The Q2_K pivot

Q2_K quant of the same model: 52GB total, experts ~45GB - fits in the
~48GB free RAM, so the disk leaves the decode loop entirely. Projected
expert compute: 33.8G weight-values/token at ~100G vals/s -> ~340ms/token
before attention/overheads, i.e. ~2.5-3 tok/s vs 0.1 at Q4.

Enabling work landed: q2k int8-activation dot path (AVX2), GPU gemv q2k
fallback wiring, model-derived expert sizing in the VRAM cache admission,
synthetic end-to-end q2k MoE test, zc matvec validation.

Open risks at arrival: RAM fit is tight (48.4 free vs ~45 needed);
prefill streams most experts through RAM once per prompt (inherent);
thermal throttling degrades sustained throughput below burst numbers.

