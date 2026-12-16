# solomon-cli study — compact report (closed source, nothing transferable)

Source: `Roholevs/solomon-cli` (1★, closed source — docs-only repo, no code published). Scan time ~15 minutes.

## What it is

A closed-source single-binary local LLM runner (macOS Metal / Linux+Windows CPU-only). Its one distinctive feature, `solomon optimize`, converts a GGUF into a smaller lossy copy (e.g. 35B Q4_K_M 20.6 GB → 11.7 GB) so the model **fits in memory wholesale** — then everything runs conventionally.

## Why nothing transfers

1. **No source, no mechanism documentation** — nothing to mine even in principle.
2. **Wrong problem class**: the optimize-to-fit approach is quantization compression, not memory tiering or streaming. It does not scale to our regime: dolphin-Mixtral-8x22B is *already* at Q2_K (the practical quality floor — their own lossy copy "can differ in wording" and publishes no KL/perplexity validation at all), and 52 GB does not compress into a comfortable 64 GB working envelope with KV and runtime overhead. Even if it did, "fits in RAM" is not the interesting version of our problem — the tier architecture is what makes the solution general.
3. **Benchmark methodology fails the ninfer-06 bar by their own admission**: "Only the cases where Solomon is faster, or where llama.cpp cannot run the model, are listed" — selective reporting verbatim; warm-up + median-of-3 with no aged-disk control, no variance, no acceptance criteria. The wins that remain after that filter are noise-level (65.8 vs 63.8 tok/s) or implementation-efficiency on small models (27.5 vs 21.8 on a 7B).
4. Windows is CPU-only in their world — no WDDM/CUDA knowledge to borrow.

## Banked value

Zero. Recorded only so the scan doesn't get repeated. The diminishing-returns signal from the hako scan is confirmed: individual small closed/craft repos are not where the remaining research value lives.
