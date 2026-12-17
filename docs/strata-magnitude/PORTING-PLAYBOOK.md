# Porting playbook — Magnitude + Strata research (2024-12-17)

> ## ⚠ CORRECTION (session 5, 2024-12-17) — layer-major МЁРТВ, читать с поправкой
>
> Центральная рекомендация этого документа (layer-major prefill по Strata lm_run)
> **опровергнута измерением на нашей машине**: single-pass c4096 ≈ c2048 на полном
> prefill (interleaved, noise ±3s). Причина расхождения со Strata: их bottleneck —
> re-streaming volume (у них experts маленькие, cyclic redundancy — чистая цена);
> наш bottleneck — COLD first-touch page faults уникальных байт (1.6-3 GB/s против
> 10.5 возможных). Re-streaming тёплых страниц при втором pass почти бесплатен,
> поэтому его устранение ничего не даёт. Layer-major также имеет скрытую цену у нас:
> planes scaling с шириной (частично снято scap-фиксом, но gate/up/act остаются).
>
> Что из этого документа ОСТАЁТСЯ валидным и ценным:
> - readiness-tier ordering (resident первыми, streamed упорядоченно)
> - prefetch-all+skip для wide passes — наш prefetch-ahead это частный случай
> - WDDM sparse events discipline
> - cost-model gates Magnitude для любых speculative reads
> - device-spin exchange для decode (будущее)
>
> Правильная цель атаки (не было известно на момент написания): streaming pipeline
> parallelism — GPU starved at 1% utilization, streaming 3.05 GB/s fault-bound.
> См. MASTER-PLAN session-5 update.


Источники: `D:\kali_blackarch_tools\research\magnitude` (Rust, MoE streaming)
и `D:\kali_blackarch_tools\research\Strata` (C++/CUDA, layer-major MMQ prefill).
Оба проекта решают ту же проблему, что tensorhive: большие MoE на машине,
где эксперты не помещаются в VRAM/RAM. Ниже — что подтверждено их production
опытом и как это ложится на нашу специфику (8 больших экспертов/слой × 109MB,
56 слоёв, Mixtral-8x22B, Windows/WDDM, RTX 5090 laptop).

## Подтверждённые чужим production архитектурные ответы

### 1. Layer-major prefill — ГЛАВНЫЙ ответ (Strata lm_run, validated in production)

Strata делает именно то, что мы вывели из своих замеров: super-chunk весь
промпт, цикл `for layer { for subchunk { attn } ; experts(layer, ALL chunks) }`.
Эксперты стримятся ОДИН раз на super-chunk — циклическая избыточность (у нас
87GB вместо 33.6GB на prefill) исчезает полностью.

Ключевые детали их реализации (prefill.cpp:9044-10199):
- Correctness: sub-chunks идут в порядке токенов внутри каждого слоя; каждый
  делает kv_append затем attend — chunk c видит KV всех c'<c на том же слое.
  Семантика идентична sequential — бит-эквивалентность by design.
- Expert residual write слоя l ОТЛОЖЕН до начала обработки слоя l+1 каждым
  sub-chunk (gr_write) — позволяет expert combine оставаться полностью async.
- Per-super-chunk state: R rows [S×D], mixed [S×N], acc [S×N], router ids/w
  [S×K] — для нас при S=4096, embd 6144: ~300MB на 3 главных буфера — влезает
  в VRAM или pinned RAM (host-mode R rotation с double-buffer если VRAM тесно).
- ОДИН host sync на слой (router ids download) — амортизирован на весь
  super-chunk, против наших 2+ sync на слой НА CHUNK.
- Prefetch-all+skip: в начале слоя l стартуют Stager jobs на ВСЕ нерезидентные
  эксперты слоя — до того как routing вообще посчитан. Обоснование: при
  super-chunk ширине почти все эксперты маршрутизируются (у нас width 1024:
  точно все 8). Пропущенные routing'ом помечаются skip().
- Readiness-tier ordering: VRAM-resident первыми (compute стартует мгновенно),
  pinned RAM вторым, file-tier последним — к моменту очереди у них максимум
  runway. Для нас: hit-chain уже первый, но wide-miss не упорядочен.
- Device ring + cross-stream events: copied[slot]/used[slot] — переиспользование
  слотов без host waits; issuer thread делает enqueue чтобы launch thread
  никогда не блокировался на stager->wait().
- WDDM sparse events: eventRecord стоит 45-80µs submission под WDDM — записывать
  events каждые N копий, ждать покрывающий event. Прямо бьётся с нашими
  замерами ~0.9ms/слой pipeline latency.

### 2. Честные cost-model gates вместо магических констант (Magnitude)

- PathAdmission::break_even: speculative read допускается iff p >= w_net/s_demand;
  p=1.0 отвергается когда read стоит больше чем экономит. Два отдельных pricer:
  Drive (NVMe→RAM) и Link (RAM→VRAM).
- Calibration по ИЗМЕРЕННОЙ точности предсказателя, не raw estimate — хронически
  неточный предсказатель сам себя выключает (наш статистический prefetch со
  слабой предсказуемостью 38.7% — корректно бы отключился).
- Cancellations first, due-never-behind-ahead, knee-depth bound — misprediction
  никогда не вредит demand traffic.
- Victim eviction: fewest expected-uses-within-horizon — cyclic scan имеет
  ноль expected uses → никогда не вытесняет ценное. Landing admission: только
  если strictly-better-than-victim. Прямой ответ на наш cyclic thrash.

### 3. Device-resident decode — Magnitude exchange protocol (decode-side, будущее)

Routing на GPU; device пишет miss-list в host-mapped ring; kernel SPIN-WAIT
на host words вместо возврата на host — весь decode step resident на GPU.
Убирает наш per-layer host roundtrip структурно. Большая переделка — отдельный
проект, не первый шаг. Caveat: их топовые числа на Apple unified memory —
на dGPU+WDDM не переносится напрямую.

### 4. CPU-share calibration (Strata — обе стороны измеряются)

pcie-frac/CPU-share подбирается по ИЗМЕРЕННОЙ скорости CPU pool и PCIe link:
share = L/(L+kR), k=1.85 при 30GB/s падающий к 0.8 при 12GB/s, refinement в
первых decode windows, максимум 3 изменения. У нас crossover зашит константой
(width>=8) — перенести measurement-based подбор.

### 5. Router look-ahead (Strata L3_PF): прогнать router слоя L+1 на входе
слоя L на CPU workers пока GPU работает — +5.8-6% decode. Дешёвый трюк,
применим когда layer-major даст предсказуемый streaming schedule.

## Что НЕ переносится / честные caveats

- Strata/Magnitude эксперты МЕЛКИЕ (тысячи на слой, KB-MB каждый) — у нас 8
  гигантских по 109MB. Их MMQ group formation (16 experts/launch) нам не нужен;
  группа = слой. Их per-expert ring slots — у нас слот = целый эксперт.
- Их stream-k bit-exactness concern не aplicable — мы контролируем свой
  reduction order в MMQ.
- Apple unified memory 56 tok/s — недостижимо на dGPU+WDDM; их discrete path
  тоже платит CE DMA.
- Magnitude device-spin — CUDA на Windows возможен (pinned+mapped), но это
  большой проект; WDDM pipeline latency у нас уже измерена 0.9ms/слой.

## План портирования (по убыванию ценности)

### Фаза A — layer-major prefill restructure (ГЛАВНАЯ, multi-hour)
1. Super-chunk = весь промпт (или куски по VRAM budget). Per-chunk состояние:
   x-hidden [chunks × width × embd] на device (4×1024×6144×4B = 100MB) + per-chunk
   pos/table bookkeeping.
2. Цикл for layer { for chunk { rmsnorm/attn/oproj — enqueue только } ;
   route-download ОДИН на слой; experts-all-chunks }.
3. Expert FFN residual accumulation deferred (acc буфер per chunk) — write
   в начале следующего слоя.
4. Wide-miss streaming union across chunks: каждый эксперт стримится один раз,
   MMQ width суммируется до ~1000 — бонус по throughput curve (6.7→10.7 TMAC/s).
5. Порядок: hit-chain первым, затем wide-miss; prefetch next-layer experts
   в page cache фоновым потоком во время expert compute.
6. Ожидаемый эффект: streaming volume 87→33.6GB, sync-дрены 448→56 на prefill,
   MMQ width вверх — целевая стена max(kernel 5.1s, streaming) ~8-11s против
   текущих 20-30s.

### Фаза B — cheap orthogonal (можно до/вместе)
- cudaMalloc elimination: batch-scratch prealloc на max width один раз —
  934 mallocs × 2.6ms implicit sync внутри prefill.
- WDDM sparse events: record every N копий.
- CPU-share crossover measurement-based вместо width>=8 константы.

### Фаза C — decode-side (отдельная ветка, после)
- Device-resident routing + ring protocol по Magnitude — убирает host roundtrips.
- break_even admission для любого speculative traffic.
- expected-uses eviction вместо чистого LCNU.

## Anti-references (не повторять их ошибок / не копировать слепо)
- Strata BATCHED_DMA: submission latency -82% but e2e neutral — batch copies
  не являются bottleneck когда copies и так async. У нас то же ожидание.
- STRATA_ROUTE_PRIOR (router bias к resident) — +37% decode но KL cost и
  деградация в long agent runs — НЕ делать, routing менять нельзя.

## Дополнение — llama-modchip (CPU lane, изучен 2024-12-17)

Проект: модифицированный llama.cpp для CPU-only MoE inference. Реальность
vs маркетинг: 111 tok/s — на Threadripper PRO 8-channel; на обычном
dual-channel 16-core Zen5 — 25-32 tok/s на 30B-A3B. Их bandwidth arithmetic
сходится с нашей — они у той же стены. Портативное для нас (AVX2+VNNI-256,
без AVX-512):

1. **L2-quadrature rescale при truncation top-K** (zero-cost quality fix):
   при отсечении экспертов резкейлить веса sqrt(Σw²/Σw_kept²) вместо линейного
   Σw — expert outputs near-orthogonal, KL -58%. Применить к TENSORHIVE_TOPK_DECODE.
   ВАЖНО их предупреждение: Top-K=2 у них катастрофически collapses — наш topk=1
   уже за cliff'ом качества, документировать как experimental.
2. **madd-fused sub-scale** в dot kernel: _mm256_madd_epi16(p01, vmult01) —
   rescale+accumulate за один vpmaddwd вместо отдельного widening. Проверить
   фьюзит ли наш q2k kernel (src/simd или quant).
3. **{8,4,3,2} ragged-width decomposition** для multi-column GEMV — у нас
   dot_q2k_q8k_multi есть, но zero-remainder decomposition для ragged widths
   и atomic expert work queue — дельта.
4. **NTA prefetch** в weight dots — у них -9% cycles; требует A/B на Arrow Lake
   (inclusive L3 семантика отличается от Zen5 victim).
5. Независимое подтверждение: hugepages -32.8% token latency (у нас 28→58 GB/s),
   core pinning, статистический speculation на MoE даёт лишь +3-5% — наше
   dead-end измерение подтверждено их WallGain моделью (>42.8% precision needed).
6. НЕ переносится: sparse-relu2 (Mixtral SwiGLU), VQ3/FRACTAL formats (требуют
   requant от bf16 + AVX-512 VBMI для скорости), их 1.6bpw MaxQ — model surgery.
