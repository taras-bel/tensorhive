# Windowed forward pass — op inventory + layout design (Phase A, 2026-07-24d)
# Источник: полный разбор forward_dev/gdn_attn_part/hc_chain_kernels + GGUF tensor shapes

## Конфигурация модели (замерено из GGUF)
40 слоёв: 30 GDN (blk i%4!=3-ish, полный интервал full_attention_interval=4 → QSA на l%4==3),
embd 2048, hc=4 streams (residual [4×2048] f32), hc_lr 256.
GDN shapes: nkh=16 key heads, nvh=32 value heads, hd=128. key_dim 2048, val_dim 4096,
conv_ch 8192 (q2048+k2048+v4096), z-gate 4096. SSM state: 32 heads × 128×128 f32 = 2MB/слой.
QSA shapes: q [8192,2048] q8_0, k/v [512,2048] q8_0 each, output [2048,4096] q8_0,
indexer q_proj [512,2048] BF16 k_proj [128,2048] BF16 (sparse top-k attention!).
MoE: router ffn_gate_inp [256,2048] F32, experts gate/up Q4_K [512,2048], down Q6_K [2048,512],
shexp q8_0. lm_head output.weight [248320,2048] q8_0 (~510MB!).
hc gemvs: up [8192,256] q8_0, down_inject [260,8192] q8_0 (260=hc_lr256+4 streams).

## GDN layer op sequence (single position, production order)
1. hc_chain_kernels(attn): hc_norm(res,gamma)→xn; fused down_inject+up gemvs → ws.mixed[2048] f32
   — маленькие gemvs в 256-dim latent + elementwise — ВСЕ position-independent
2. quantize_q8(mixed→q8v/q8s) — position-independent
3. qkv_gate gemv [12288,2048]q8_0 + beta_alpha [64,2048]q8_0 (fused gemv2_q8_0_q8) → proj,proj2
   — position-independent — ГЛАВНАЯ цель gemv_multi_w (12.5MB весов на слой!)
4. gdn_conv(proj[0:8192], convw[8192,4], hist) → convout — causal width-4 per-channel
   — В ОКНЕ НЕ sequential: out[t]=Σw[i]x[t-3+i] — позиции независимы при известных входах;
     hist обновляется последними 3 входами окна — batched-conv kernel тривиален
5. gdn_rec3(convout, z=proj[8192:12288], ba=proj2, dt, a, gamma, S) → recout
   — ЕДИНСТВЕННЫЙ truly sequential узел: S_t = decay⊙S_{t-1} + outer-ish; out_t=f(S_t,q_t)
6. quantize_q8(recout) + ssm_out gemv [2048,4096]q8_0 + combine epilogue (hc inject+res update)
7. hc_chain(ffn) + router gemv F32 + shexp merge → logits в pinned; host softmax top-8
8. expert chain: quantize mixed → phaseA fused gate/up Q4_K → silu_mul → downcomb Q6_K
   → weighted combine → res update

## Классификация узлов для windowing
BATCH-FREE (просто шире): hc_norm, quantize, все gemvs, silu, elementwise, combine
CONV: переписывается batched (позиции независимы, граница окна из hist)
SEQUENTIAL: gdn_rec3 только. Варианты:
  (a) rec3 ×N launches: ~5.4us каждый in-stream — N=8: 43us/слой — просто, корректно
  (b) fused multi-step: state rows в lane registers (float4/lane, 128 lanes=head row),
      state читается/пишется 1 раз на окно: экономия ~(N-1)×4MB state traffic/слой
      (32 heads × 64KB × 2 × (N-1) ≈ 28MB при N=8 → ~30us/слой экономии)
  РЕШЕНИЕ: сначала (a) для корректности, затем (b) — выигрыш доказан арифметикой
QSA слои (10 из 40): causal-in-window attention + indexer per position — см. ниже
MoE: routing per-position; expert application сгруппирован по экспертам через
  gemv_multi_q4k_w (npos≤4 — разбивать позиции эксперта на чанки по 4)

## LAYOUT РЕШЕНИЕ (шаг 2 — до кода)
Активации позиций: position-major slabs — pos_stride = размер одного position-слоя.
  xn/res/mixed: [npos][hc×2048] f32, pos stride hc*2048
  q8 активации: [npos][cols+scales], pos stride = cols+pad — gemv_multi_w(act_pos_stride)
  proj: [npos][12288] f32; proj2 [npos][64]; convout/recout [npos][4096+]
Почему position-major: (1) gemv_multi_w специфицирован именно так (act_pos_stride);
  (2) per-position sequential узлы (rec3, attention) работают с непрерывным position-слоем
      без gather — тот же layout что single-position код;
  (3) existing kernels не меняются — указатель base + p*stride даёт position slice.
Веса: не меняются. State (SSM/conv/KV): не меняется layout, checkpoint для rollback — Phase B.
Workspace: один большой arena buffer per npos-max=8, аллоцирован один раз (cudaMalloc дорог).

## Batch-invariance caveat (важно для parity)
gemv_multi_w per-position bitwise-identical single-pos (доказано wvalid). НО: узлы с
cross-position reduction отсутствуют; rec/conv per-position математика идентична.
ЕДИНСТВЕННЫЙ источник fp-divergence — none expected для GDN! QSA attention: causal-in-window
softmax reduction order может отличаться от sequential — approximate parity там.
ИТОГ: GDN слои могут быть bitwise, QSA approximate. Prefill parity test: logits cosine/maxdiff.

## Объём работ по kernels (по убыванию трафика)
W1. gemv_multi_w уже есть для q8_0/q4k. НУЖНО: вариант с prologue/epilogue fusion?
    — НЕТ на первом проходе: unfused windowed цепочка, fusion переносить после parity
W2. quantize_q8 batched: trivial width extension (grid уже по строкам)
W3. batched gdn_conv kernel (новый, ~40 строк)
W4. gdn_rec3 per-position launches (reuse) → потом gdn_rec_multi fused
W5. hc_norm/hc gemvs: width extensions + gemv_multi_w на up/down_inject
W6. MoE: routing N позиций на host (N logits slabs) или device; expert grouping
W7. QSA: attn projecciones batch; core attention causal-in-window kernel или per-position
    loop (медленнее но корректно для старта); indexer per-position
W8. ssm_out+combine epilogue — сначала unfused (gemv_multi_w + отдельный combine kernel),
    потом epilogue fusion перенос

## Стратегия валидации (безопасная инкрементация)
V1. standalone chain harness: windowed GDN layer на реальных весах vs sequential — но это
    требует extraction весов — сложно. ВМЕСТО:
V2. in-engine A/B: env TENSORHIVE_Q4_WIN prefill-only — prefill windowed, decode sequential;
    сравнение итоговых logits первого decode-токена + ids всей генерации vs baseline.
    Drift-localization: per-layer download compare на первом окне (TENSORHIVE_Q4_WINDBG).

## Валидация kernels (2026-07-24d, harnesses в C:\Users\user)
- gdn_conv_win+histupd: BITWISE PASS npos4/8 — outputs и hist state идентичны sequential
- gdn_rec_multi: BITWISE PASS npos4/8 — outputs+final state идентичны rec3×N;
  COST: rec3×8 = 87.2us vs rec_multi 23.2us = 26.7% (3.76x) — fused state-resident окупается
- quantize_q8_batch — уже существует (batch param), windowed-ready
- build-паттерн: buildcv.bat/buildrv.bat + vcvars64, inc extraction скриптом

## ORCHESTRATION DESIGN (forward_dev_win) — спецификация реализации

### Интеграционная точка
Новый метод forward_dev_win(st, tokens: &[u32]) -> Result — обрабатывает окно до 8 позиций.
Prefill driver (main.rs generate/bench prefill loop): chunked вызовы по 4-8 позиций когда
TENSORHIVE_Q4_WIN=1. Decode single-position НЕ трогаем в Phase A.
Env gates: TENSORHIVE_Q4_WIN (вкл), TENSORHIVE_Q4_WINN (размер, default 4),
TENSORHIVE_Q4_WINDBG (per-position download compare vs sequential на первом окне).

### Workspace windowed slabs (выделять один раз, cudaMalloc дорог)
По образцу hcws но с pos-stride размерностью, max npos=8:
  res_w/res2_w: [8][hc*2048] f32 — hc residual streams per position
  xn_w: [8][hc*2048]; mixed_w: [8][2048]; q8v_w/q8s_w: [8][2048+scales]
  proj_w: [8][12288]; proj2_w: [8][64]; convout_w/recout_w: [8][4096+]
  attnout_w: [8][2048]; logits_w pinned: [8][257]
Total ~8*(8K+8K+2K+2K+12K+4K+4K+2K)*4B ≈ 1.3MB — тривиально.

### Layer processing order (GDN слой, windowed)
1. hc_chain windowed: hc_norm grid hc*npos (width ext — kernel trivially position-strided),
   down_inject/up gemvs через gemv_multi_w (q8_0_w) — pos stride = hc*2048
   — hc_norm kernel требует small width-extension variant (grid per position-stream)
2. quantize_q8_batch(mixed_w, npos) — есть
3. qkv+beta gemv: gemv_multi_w q8_0_w — proj_w [8][12288], proj2_w [8][64]
   — UNFUSED сначала (два отдельных gemv_multi_w вызова), fusion перенос позже
4. gdn_conv_win(proj_w, ...) → convout_w; gdn_conv_histupd — есть, validated
5. gdn_rec_multi(convout_w, zslab=proj_w+8192 offsets per pos, ba=proj2_w, ...) → recout_w
   — есть, validated. ВАЖНО: conv stride учитывает q/k/v offsets внутри position slice
6. quantize recout_w batch; ssm_out gemv_multi_w q8_0_w → attnout_w
7. combine: пока UNFUSED separate combine kernel width-extended (per-position loops ok
   как first pass — elementwise дёшево), epilogue fusion перенос после parity
8. MoE per-position loop (Phase A first pass): router gemv per position (или batched),
   host resolution per position, expert chain per position — sequential внутри окна.
   Корректность сначала; MoE batching = отдельный инкремент A6.
9. QSA слои (10/40): per-position fallback loop (существующий single-pos код) —
   корректность сначала; windowed attention = отдельный инкремент A4.
10. PLE host layer: per-position loop — как есть.

### Ожидаемая экономика Phase A first-pass (prefill, window 8)
Batched per layer: hc gemvs ~0.5MB + qkv 12.5MB + ssm_out 4.2MB weights streamed once per
window vs 8x sequential; recurrence 23us vs 87; serialization nodes ~same count for the
window vs 8x. Sequential per-position: MoE + QSA-attention + host resolution.
Грубая оценка: dense chain 126us/слой/token → windowed ~40-50us/window+rec23+MoE-sequential…
Prefill не disk-bound как decode (experts streaming first-touch) — измерять реально.

### Порядок инкрементации (по риску)
I1. workspace + forward_dev_win skeleton с per-position fallback для ВСЕГО (=sequential
    clone) — доказывает driver/plumbing без numerical risk; prefill parity exact
I2. windowed dense chain (шаги 1-3,6-7) — gemv bitwise-safe, parity exact expected
I3. conv_win+histupd+rec_multi интеграция (шаги 4-5) — harness-validated уже
I4. prefill driver switch + end-to-end ids compare + wall measurement
I5+. MoE batching (A6), QSA windowed attention (A4), epilogue fusions перенос

## Критическое уточнение dataflow (2026-07-24d, прочитан hc_downlo)
- hc gemvs (down_inject/up) используют F32 активации (x[b*32+lane] float), НЕ q8!
  gemv_multi_w неприменим — нужен gemv_multi_q8_0_xf32_w (оконный f32-act вариант)
  ИЛИ оконные варианты fused hc_downlo/hc_upmix. Веса hc: ~4.4MB/слой×2 вызова(attn+ffn)
  — значимая доля dense трафика. Production fusion: silu-epilogue в downlo, stream-mix
  в up — на первом проходе unfused (gemv+elementwise), fusion перенос после parity.
  ВНИМАНИЕ bitwise: hc gemv fp32-mul НЕ dp4a — windowed вариант сохраняет fp32 math
  (иначе parity сломается — разные округления).
- router ffn_gate_inp F32 weights — gemv_multi_w не покрывает F32-веса вообще:
  нужен f32-weight multi gemv или батчить router отдельно (маленький, 0.5MB).
- indexer q/k proj BF16 — третья dtype-семья для QSA слоёв (A4 инкремент).
- qkv_gate/beta_alpha/ssm_out/shexp — q8 activations + q8_0 weights — gemv_multi_w ГОТОВ.
- experts Q4_K/Q6_K — gemv_multi_q4k_w готов (npos≤4), q6k multi НЕ написан (нужен для
  down-proj batching в A6 — отдельная работа, образец gemv_multi_q6k single-pos есть).

## Status update (session cont., commit 976ef91)

DONE:
- I1 complete: forward_win chunked prefill driver behind TENSORHIVE_Q4_WIN=1,
  per-position sequential fallback internally (bitwise by construction).
  Same-binary A/B ids byte-identical. Interface proven end-to-end.
- hc_downlo_win / hc_upmix_win kernels written + harness-validated bitwise
  (hcwvalid.cu: downlo npos 1/2/4/8 PASS incl. lo_inj tail rows; upmix npos
  1/2/4 PASS, register cap npos<=4 — chunk wider windows in pairs/quads).
  Layout note: kernels index lo/lo_inj by ABSOLUTE row with a single position
  stride — allocate both slabs with stride rows per position (lo wastes
  rows-hclr floats per position, negligible).

REMAINING for I2 (windowed dense chain), in dependency order:
1. hc_norm batched variant (grouped rmsnorm per stream — reductions within
   one position only, trivially batchable; grid hc x npos blocks).
2. Windowed workspace struct (slab layout per ORCHESTRATION DESIGN above)
   with the hc slab strides as noted. xn slab stride hc*embd per position,
   lo/lo_inj stride rows_d, mixed stride embd.
3. forward_dev_win internals: embedding gather per position (trivial),
   hc chain via win kernels, quantize_q8_batch for qkv inputs,
   gemv_multi_w q8_0 for qkv_gate/ssm_out/attention-out projections.
   GDN layer path first (bitwise achievable); QSA layers stay per-position
   fallback in v1 (approximate anyway).
4. I3: conv_win+histupd+rec_multi integration behind the same interface.
5. TENSORHIVE_Q4_WINDBG per-position download compare on first window —
   the parity harness after every increment.
