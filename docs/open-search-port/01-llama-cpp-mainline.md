# llama.cpp mainline: проблемный класс поглощён upstream

Источник: `ggml-org/llama.cpp`, `docs/moe-cache.md`, `src/llama-moe-cache.{h,cpp}` (2647 строк реализации). Сканировано 2026-07.

## Главный факт

**llama.cpp mainline теперь содержит production-реализацию всего нашего проблемного класса**: device-side expert cache, CPU share misses, direct I/O для oversized-моделей на трёх платформах, in-graph resolution, эмпирический offline tuner. Ниша «дисковый streaming MoE на consumer» больше не занята только независимыми движками — baseline-движок её поглотил.

Это не делает tensorhive бессмысленным (ниже), но меняет benchmark-нарратив: сравниваться надо с **современным** llama.cpp с `-cmoe --moe-cache-*`, а не с mmap-collapsed версией.

## Архитектура llama.cpp moe-cache (валидации)

Каждый пункт — независимое подтверждение из самого распространённого inference-движка мира:

1. **Device-side expert cache** в VRAM для small batches; large batches грузят экспертов напрямую — то же batch-size разделение, что у binarius (потолок 32 токена) и kt.
2. **`--moe-cache-cpu-share F`** — CPU вычисляет долю F misses из host-экспертов, пока GPU считает hits и грузит остальные misses. Их квалификация когда это выигрывает: «когда CPU читает host-экспертов быстрее, чем GPU может upload'ить — быстрая RAM, PCIe 4 линк, или неpinned эксперты». И обратное: «device uploads pinned experts at the full speed of the link, so the CPU share often does not help then». **Конвергентно с binarius expert_split** — арбитраж по относительным скоростям двух путей.
3. **Direct I/O для oversized**: когда unpinned mmap'd эксперты > 1.2× доступной RAM — чтение direct I/O вместо page faults: Linux `O_DIRECT`, **Windows unbuffered overlapped reads**, iOS `F_NOCACHE`; staging pinned 64 MiB на GPU; **8 потоков читают в ring of slots, каждый slot upload'ится сразу по готовности** — read/upload overlap. Та же архитектура, что weaver/infernix, теперь в mainline. Порог 1.2× — измеренная эмпирика.
4. **«Closer to the limit mmap stays faster»** — когда page cache держит большинство decode-экспертов, mmap выигрывает. **Уточнение mmap-вердикта**: mmap смертелен при oversubscription, но при высоком coverage он и есть кэш. Не противоречие — граница режимов.
5. **In-graph cache lookup на CUDA**: batches ≤8 токенов делают lookup и копирование missing experts **внутри CUDA-графа** без host round-trip — два прохода (slots с −1 для копируемых, затем второй проход за копиями). Условия: pinned host experts (`-lm none/mlock/dio`), не mmap'd. То же device-side resolution, что krasis `d_expert_ptrs` и ninfer cpu_plan_kernel.
6. **Windows-специфика**: с `-lm auto` (mmap) на CUDA/Windows кэш **pin'ит экспертов in-place без второй копии, до половины RAM минус 4 GiB** — WDDM-aware pinning бюджет, конвергентно с Microsoft 1792 MiB floor и ninfer pin-лимитами.
7. **Prefetch'а нет вообще.** Крупнейший движок не счёл нужным — ещё один голос в счётчик.
8. **Constraints**: `-ub`/`-np` ≤ 32 обязательны; repacked CPU-буферы не читаются обратно — их слои не кэшируются (format visibility constraint — наш аргумент за нативный Q2_K end-to-end).

## moe-cache-tune.py — официальный offline tuner

`scripts/moe-cache-tune.py`: запускает сервер 6 раз (2 размера кэша × shares {0, 0.5, 0.95}), замеряет генерацию, **fit'ит скорости upload/CPU машины, затем replay'ит routing всех прогонов через копию cache-logic** для других размеров и долей, печатает predicted t/s и рекомендацию («lowest share within 5% of fastest»).

**Это ровно measure-first методология tensorhive, изобретённая независимо в llama.cpp mainline**: измерить машину → replay трейсов через симулятор политики → выбрать конфиг. Валидация подхода + формат интерфейса, с которым пользователи уже знакомы.

## Позиционирование tensorhive после этого факта

llama.cpp — generic движок; его moe-cache встроен в scheduler-архитектуру общего назначения. Наши дифференциалы остаются:

1. **100MB-класс эксперты vs их 1–10MB**: гранулярность Mixtral-8x22B меняет экономику на порядок — cost of miss, prefetch-арифметика, batching width. llama.cpp тюнится под мелкоэкспертные Qwen/DeepSeek.
2. **CPU lane первого класса** с нативными Q2_K AVX2/AVX-512 ядрами против их «share»-костыля поверх generic ggml CPU path.
3. **Нативный Q2_K end-to-end** (их repacked-буферы невидимы кэшу — format constraint признан ими самими).
4. **Спекуляция traffic-aware** — у них нет вообще.
5. **Windows-first**: их Windows-путь работает, но WDDM-глубина (residency handles, spill, priority) — наша специализация.
6. Rust single-binary против их Python-tuner-вокруг-C++.

## Действия

- Benchmark matrix обязан включать **llama.cpp latest с `--moe-cache-mib X --moe-cache-cpu-share F -cmoe`** как главный baseline. Старые «N× vs llama.cpp» сравнения экосистемы делались против mmap-mode — теперь это недопустимый strawman.
- Их constraint `-ub ≤ 32` — читать как проектное ограничение ggml-архитектуры, не физики; нам не наследовать.
- Формат tuning-интерфейса (fit-then-replay) — ориентир UX для нашего measure-first harness.
