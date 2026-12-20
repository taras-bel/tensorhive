# Windows implementation plan — tensorhive qwen4exp
# (извлечено из strata + адаптировано под нашу архитектуру, декабрь 2026)

## Почему windows — единственный путь к 120+ tok/s

Измеренный per-token GPU budget (nsys graph-node census, pinning active):
- dense projections ~4.8ms (gemv_q8_0_v2 3.4 + q8_0 0.86 + f32 0.53)
- expert multi-gemv ~1.2ms, hc_norm ~0.5ms, gdn/qsa/misc ~1ms
- total ~7-8ms + misses/orchestration → 17ms/токен wall → 46-51 tok/s

Per-token traffic floor single-token архитектуры: ~2.4GB dense + 0.6GB experts
= 3GB/токен. Chain уже bandwidth-executing (attn_q: 17.8MB/21us = 850GB/s).
Single-token потолок ~80-100 tok/s даже при идеальной инженерии.

В окне ширины N все memory-bound веса (dense + experts + lm_head 540MB)
читаются ОДИН раз на N позиций → per-position traffic падает ~N-fold.
Memory-bound gemv: window-N стоит ~1.1-1.3x single, значит throughput
растёт почти линейно даже при acceptance=1 (rejected позиции не вредят,
потому что verify позиции дают correction token бесплатно).

## Архитектура strata (референс, извлечено полностью)

Draft sources (src трекинг per-source): 0=MTP chain (обученная однослойная
голова — отдельный файл весов MTP.strata, cotrained), 1=suffix lookup,
2=numeric progression, 3=grammar. DynDraftKController: k* в {2,3,4,6,8}
EMA cost-model argmax_k (1+E_k)/(t_draft(k)+t_verify(k+1)).
Verify: batch-invariant arithmetic — reducированный порядок операций
не зависит от ширины окна — bitwise-совпадение с decode.

## Наша имплементация — slices

### Slice 1: multi-row expert gemv kernels (VALIDATED primitive)
Вариант gemv_multi_{q4k,q5k,q6k,q8_0} где warp читает weight row ОДИН раз
и применяет к N activation векторам (N≤4 регистровые аккумуляторы).
Output layout: y[pos][mat][row]. Микробенч: cost(N)/cost(1) должен быть
~1.1-1.3x — подтверждение memory-bound амортизации.

### Slice 2: multi-row dense gemv (q8_0/f32) + batched projections
То же для dense gemv — q/k/v/ssm projections, hc projections, lm_head.

### Slice 3: window forward pass (the big one)
Текущий forward single-position с deeply intertwined state:
- GDN recurrent state: sequential per position — в окне: batched projections
  для всех позиций, потом sequential state-stepping (state math дешёвая)
- QSA attention: causal внутри окна — position i attends context + positions <i
  — KV cache append per position; rollback = truncation (KV indexed by pos)
- hc machinery (4 residual streams): batched через rows
- PLE conv state: sequential shift per position — checkpoint/restore
- Per-layer CUDA graphs перестают работать — окно переменной ширины:
  prebuilt graphs per window size (strata делает verify/commit графы)
  или non-graphed initially

### Slice 4: verification + acceptance + rollback
Greedy verify: accept пока argmax(logits[i]) == draft[i+1].
Positions accepted = k+1 (включая correction). Rollback state:
- KV cache: truncate to committed length (просто перезапись — KV indexed by pos)
- SSM/GDN state: checkpoint copy at window start, restore partial — НУЖНА
  per-position state history ИЛИ re-stepping от checkpoint (cheap — state math)
- PLE conv ring: checkpoint small

### Slice 5: drafting — suffix lookup v1
ngram match: последнее вхождение текущего суффикса в контекст → followers.
strata src-1 acceptance tracked — на репетитивном тексте работает.
MTP-heads нет в GGUF (strata-specific cotrained artifact) — нейронный
draft невозможен без обучения/конвертации их весов — future work.

### Slice 6: CUDA graphs per window size + cost-model dynamic k

## Порядок работ и критерии
1. Slice 1+2 kernels + microbench → доказать cost(N)≈cost(1) на hardware
2. Slice 3 — самый большой — validate bit-exactness window-1 == decode
3. Slice 4 acceptance machinery — validate greedy-identity: windowed output
   == single-token output byte-exact (greedy determinism)
4. Slice 5 suffix drafts → measure acceptance на реальных генерациях
5. Интеграция tuning: k, cost-model

## Открытые вопросы
- GDN state re-stepping vs checkpoint storage: state size per layer?
  (ssm_d_state×ssm_dt_rank×40 слоёв — считать; если мал — checkpoint all positions)
- PLE в оконном режиме: host-roundtrip сейчас раз на токен — в окне должен
  стать device-side иначе bubbles убьют выигрыш
- batch-invariance: наши fp reductions не bitwise-stable по ширине —
  greedy-identity сломается на fp-noise уровне — приемлемо если не
  влияет на acceptance статистически (strata точны, мы будем приблизительны)

## Ревизия 2026-07-24c — measure-first результаты и DFlash2 путь (A→B→C принят)

### Измеренные факты (эта сессия)
- gemv_multi cost scaling на production shapes: q4k npos2=1.01x npos4=1.34x;
  q8_0_w после int4-оптимизации активаций: npos2=1.33x npos4=1.33x (плоско!) npos8=2.2x,
  bitwise-identity PASS npos1-4 (wvalid.cu harness, 8192x2048 shape)
- acceptance adaptive suffix drafting на реальной генерации (512tok temp0.7 rp1.1,
  strata-faithful longest-match симуляция): coverage 5-11%, cond-accept 0.9-4.2,
  throughput x1.07-1.16 creative/code — маргинально, НО не ноль
- DFlash2 чекпоинт RadixArk/Qwen4-35B-A3B-Dflash2 скачан в D:/models/qwen4/dflash2.safetensors
  (395M params BF16, 5 sliding-attention слоёв hidden 2048, 16Q/2KV heads head_dim 128,
  intermediate 6144, conv_kernel 2 group 16, selector rank 256 top-k 16, block_size 8,
  mask_token 248077, taps target layers [19,23,27,31,35], has_embed_tokens FALSE —
  embeddings и lm_head берутся у target-модели). Измеренный AL (токенов/verify-step):
  MT-Bench 2.8-3.0, pooled 4.35-4.66, code 3.9-4.9 — для нашего use-case 1.5-1.8x decode.
- config: D:/models/qwen4/dflash2-config.json

### Готовые строительные блоки (закоммичено)
- gemv_multi_q4k_w (kernels.cu:645) — windowed expert gemv, npos≤4
- gemv_multi_q8_0_w (kernels.cu) — windowed dense gemv, npos≤8, bitwise-validated
- cuda.rs gemv_multi_w dispatch — dtype-select q4k_w/q8_0_w, npos params
- НЕТ production callers — это infrastructure для windowed forward

### План фаз (принят пользователем 2026-07-24c)
Phase A — windowed forward pass, валидация на prefill (lossless):
  A1. батчинг dense-проекций через gemv_multi_w (qkv+beta fusion → windowed variant,
      router+shexp merge → windowed variant, ssm_out+combine epilogue → windowed)
  A2. GDN recurrence: проекции батчатся по N позициям, state stepping sequential —
      либо rec3 xN launch'ей, либо fused multi-step kernel с state-resident в регистрах
      (state 64KB/head — читать/писать 1 раз на окно вместо N)
  A3. conv state (PLE) — per-position stepping, checkpointed
  A4. QSA full-attention слои: causal-in-window — позиция i видит cache + позиции <i окна
  A5. hc machinery батчинг (hc=4 streams независимы per position)
  A6. MoE: routing per position, expert application сгруппирован по экспертам —
      gemv_multi_q4k_w батчит позиции одного эксперта
  A7. prefill driver: chunked windows по 4-8 позиций, logits только последней позиции
  Validation: prefill-then-decode parity vs sequential (approximate — batch-invariance
  fp caveat), wall-time 3-6x на prefill
Phase B — verify+rollback+adaptive suffix drafting:
  KV rollback = truncation, SSM state checkpoint per window-start + re-stepping,
  acceptance-aware controller (strata priors {0.35,0.6,0.8,0.92} по длине матча)
Phase C — DFlash2 integration:
  C1. конвертер safetensors→tensorhive формат (bf16→f16/f32, 81 tensor)
  C2. drafter forward: 5 sliding-window attention слоёв, mask-token block input,
      embeddings/head от target — маленькая модель, 2-4% стоимости окна
  C3. tap export: hidden states target layers [19,23,27,31,35] во время verify
  C4. block verification width 8 (anchor+7), acceptance length target 2.8+
