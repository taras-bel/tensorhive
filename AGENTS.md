# tensorhive — машинные факты и методология (Arrow Lake / RTX 5090 / 64GB)

## Аппаратная калибровка (измерено, не теория)
- Чистое VNNI-ядро q2_K: 58.5 GMAC/s/ядро, **1162 GMAC/s машина** (24 паралл. процесса)
- Production tiled GEMM: ~450-520 GMAC/s — упор в память/драйвер, НЕ в ALU
- AVX-VNNI есть, AVX-512 нет (avxvnni: true, avx512vnni: false)
- Диск NVMe: direct positioned reads 13.1 GB/s (8 потоков x 32MB), mmap demand-paging 6.9 GB/s
- Single-stream reads значительно медленнее — queue depth критична

## Модель dolphin-mixtral-8x22b-Q2_K (52.1GB НЕ помещается в 64GB RAM с системой)
- embd 6144, expert_ff 16384, 8 experts/top-2, 56 слоёв
- Эксперт = 109MB (gate/up Q2_K 33MB каждый, down Q3_K 43MB)
- Decode bytes/token all-miss: 12.2GB; routing почти UNIFORM (top-150/448 ключей = 49.7% массы)
- Предсказуемость routing слабая: static top-2 = 38.7%, prev-token = 36.9% (random 25%)
  → статистический prefetch НЕ окупается в disk-bound режиме
- Pagefile peak 27GB — машина swap'ит под давлением; RAM-copies tier вызывает thrashing
  при больших бюджетах (pressure_evict с floor 5GB/target 8GB теперь защищает)

## Потолки decode в disk-режиме
- bytes/token = (1 - gpu_hit_rate) × 112 × 109MB; gpu-hit ~35% → ~8GB → при 13GB/s потолок ~1.6 tok/s
- topk=1 (TENSORHIVE_TOPK_DECODE=1) halves bytes; измеренный выигрыш ~40% не 2x —
  есть фиксированный per-layer overhead floor ~10-18ms/слой (декомпозиция не завершена)

## Методологические ловушки
- llama-bench pp-числа НЕВОСПРОИЗВОДИМЫ честным AVX2 compute — использовать llama-cli
- Windows cargo: mtime source-файлов после python-write может не обновляться —
  touch перед rebuild, проверять timestamp exe
- exe заблокирован во время прогонов — сборка падает на link молча-ish
- bench warmup-pass загаживает [prof] счётчики: делить на 2 для per-pass

## Текущее состояние (commit после acaab24)
- prefill 8.2 tok/s (270 tok), decode ~0.5-1 tok/s disk-bound, batch prefill по умолчанию
- greedy batch == sequential валидировано
