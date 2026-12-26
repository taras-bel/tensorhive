// cont.rs — continuous batching scheduler on top of the paged KV engine.
//
// Many requests share one engine and one block pool. Each request keeps its
// own block table, sampler and stop filter. Every step forwards one token per
// decoding request plus one bounded prefill chunk of a pending prompt as a
// single mixed batch, so the weight matrices are read once per step and a
// long prompt no longer freezes the requests already generating.

use crate::engine::{BatchRow, Engine, SeqKv, KV_BLOCK};
use crate::sample::{apply_util_cap, GenParams, Sampler, StopFilter};
use anyhow::Result;
use std::collections::VecDeque;
use std::time::Instant;

/// Events a request's sink receives. `Done` is always the last event.
pub enum ContEvent {
    /// (token id, decoded piece)
    Token(u32, Vec<u8>),
    Done {
        prompt_tokens: usize,
        generated: usize,
        error: Option<String>,
        /// Why generation ended: "stop" (eos/eot/stop-string), "length"
        /// (max_tokens or context full), "cancel" (client disconnect or
        /// shutdown). Admit-failure errors report "error".
        finish: &'static str,
    },
}

pub struct ContRequest {
    pub ids: Vec<u32>,
    pub params: GenParams,
    pub sink: Box<dyn FnMut(ContEvent) + Send>,
}

impl ContRequest {
    pub fn new<S>(ids: Vec<u32>, params: GenParams, sink: S) -> Self
    where
        S: FnMut(ContEvent) + Send + 'static,
    {
        Self { ids, params, sink: Box::new(sink) }
    }
}

/// FNV-1a chain hash over 16-token prompt blocks. Including the previous
/// chain hash means a block hit also proves the whole prefix hash chain.
fn block_hash(prev: u64, tokens: &[u32]) -> u64 {
    let mut h = prev ^ 0x9e37_79b9_7f4a_7c15u64;
    h = h.wrapping_mul(0x1000_0000_01b3);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^= tokens.len() as u64;
    h.wrapping_mul(0x1000_0000_01b3)
}
const HASH_SEED: u64 = 0xcbf2_9ce4_8422_2325;

struct Active {
    kv: SeqKv,
    params: GenParams,
    sampler: Sampler,
    stopf: StopFilter,
    history: Vec<u32>,
    prompt_tokens: usize,
    generated: usize,
    last_id: u32,
    eos: Option<u32>,
    /// Tokens of the prompt already forwarded into KV (including a matched
    /// cached prefix).
    prompt_cursor: usize,
    /// Number of complete prompt blocks already registered in the prefix cache.
    cached_blocks: usize,
    /// Prefix chain hash up to `cached_blocks` blocks.
    prefix_hash: u64,
    /// Token to forward for the next decode step.
    feed: Option<u32>,
    /// Why generation ended, recorded at the stop decision (A07).
    stop_reason: &'static str,
    sink: Box<dyn FnMut(ContEvent) + Send>,
}

#[derive(Debug, Default, Clone)]
pub struct ContStats {
    pub prompts: u64,
    pub decode_steps: u64,
    /// Token rows forwarded in steps (decode + prefill chunk rows).
    pub batch_tokens: u64,
    /// Rows forwarded in decode-only steps count; kept as the maximum row
    /// count of any single step.
    pub max_batch: usize,
    pub completed: u64,
    /// Number of steps that carried a prompt chunk.
    pub prefill_steps: u64,
    pub prefill_tokens: u64,
}

pub struct ContEngine {
    engine: Engine,
    active: Vec<Active>,
    pending: VecDeque<ContRequest>,
    /// Max prompt tokens forwarded per step (chunked prefill).
    prefill_chunk: usize,
    pub stats: ContStats,
}

impl ContEngine {
    pub fn new(mut engine: Engine) -> Self {
        // A decode step is one GEMM over all active sequences; cuBLAS f16 is
        // much faster per weight byte than the dp4a batch GEMV, but only if
        // the f16 weight replica fits together with KV and workspace.
        let f16 = engine.prefer_f16_fits();
        engine.set_prefer_f16(f16);
        if std::env::var("TENSORHIVE_NO_PREFIX_CACHE").is_ok() {
            engine.set_prefix_cache(false);
        }
        let prefill_chunk = std::env::var("TENSORHIVE_CONT_PREFILL_CHUNK")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(256usize).max(1);
        Self {
            engine,
            active: Vec::new(),
            pending: VecDeque::new(),
            prefill_chunk,
            stats: ContStats::default(),
        }
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Override the per-step prompt chunk (default 256, also settable through
    /// TENSORHIVE_CONT_PREFILL_CHUNK before construction).
    pub fn set_prefill_chunk(&mut self, tokens: usize) {
        self.prefill_chunk = tokens.max(1);
    }

    pub fn submit(&mut self, req: ContRequest) {
        self.pending.push_back(req);
    }

    pub fn active(&self) -> usize {
        self.active.len()
    }

    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    pub fn has_work(&self) -> bool {
        !self.active.is_empty() || !self.pending.is_empty()
    }

    fn cancelled(params: &GenParams) -> bool {
        params
            .cancel
            .as_ref()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false)
    }

    /// Flush the stop filter and tell the client this request is done.
    fn finish(&mut self, a: &mut Active) {
        let tail = a.stopf.flush();
        if !tail.is_empty() {
            (a.sink)(ContEvent::Token(a.last_id, tail));
        }
        self.engine.free_seq(&mut a.kv);
        (a.sink)(ContEvent::Done {
            prompt_tokens: a.prompt_tokens,
            generated: a.generated,
            error: None,
            finish: a.stop_reason,
        });
        self.stats.completed += 1;
    }

    fn fail(&mut self, a: &mut Active, msg: String) {
        self.engine.free_seq(&mut a.kv);
        (a.sink)(ContEvent::Done {
            prompt_tokens: a.prompt_tokens,
            generated: a.generated,
            error: Some(msg),
            finish: "error",
        });
        self.stats.completed += 1;
    }

    /// Admit one pending request as a prefilling sequence. The prompt is
    /// forwarded in chunks by subsequent steps.
    fn admit(&mut self, req: ContRequest) {
        let ContRequest { ids, params, mut sink } = req;
        let pt = ids.len();
        let fail = |sink: &mut Box<dyn FnMut(ContEvent) + Send>, pt: usize, msg: String| {
            sink(ContEvent::Done { prompt_tokens: pt, generated: 0, error: Some(msg), finish: "error" });
        };
        if ids.is_empty() {
            fail(&mut sink, 0, "empty prompt".into());
            return;
        }
        if params.max_tokens == 0 {
            sink(ContEvent::Done { prompt_tokens: pt, generated: 0, error: None, finish: "length" });
            return;
        }
        if ids.len() > self.engine.ctx {
            fail(
                &mut sink,
                pt,
                format!("prompt is {} tokens, context is {}", ids.len(), self.engine.ctx),
            );
            return;
        }
        let eos = self.engine.model.tok.eos;
        let last = *ids.last().unwrap_or(&0);
        // Match complete cached prompt blocks in chain order.
        let mut table: Vec<u32> = Vec::new();
        let mut prefix_hash = HASH_SEED;
        while (table.len() + 1) * KV_BLOCK < pt {
            let b = table.len();
            let toks = &ids[b * KV_BLOCK..(b + 1) * KV_BLOCK];
            let h = block_hash(prefix_hash, toks);
            match self.engine.lookup_prefix_block(h, toks) {
                Some(phys) => {
                    table.push(phys);
                    prefix_hash = h;
                }
                None => break,
            }
        }
        let matched = table.len();
        self.stats.prompts += 1;
        self.active.push(Active {
            kv: SeqKv { table, len: matched * KV_BLOCK },
            sampler: Sampler::new(params.seed),
            stopf: StopFilter::new(&params.stop),
            params,
            history: ids,
            prompt_tokens: pt,
            generated: 0,
            last_id: last,
            eos,
            prompt_cursor: matched * KV_BLOCK,
            cached_blocks: matched,
            prefix_hash,
            feed: None,
            stop_reason: "stop",
            sink,
        });
    }

    /// Register prompt blocks that became complete (all 16 tokens forwarded
    /// into KV) in the engine's prefix cache.
    fn cache_completed_prompt_blocks(&mut self, idx: usize) {
        loop {
            let (hash, phys, toks, new_hash, next_done) = {
                let a = &self.active[idx];
                let b = a.cached_blocks;
                let end = (b + 1) * KV_BLOCK;
                // Blocks past the prompt are generated text — registering them
                // too is what lets the next chat turn reuse the assistant's
                // previous responses, not just the original prompt. kv.len
                // already bounds registration to positions actually forwarded.
                if end > a.history.len() || end > a.kv.len || b >= a.kv.table.len() {
                    break;
                }
                let toks = a.history[b * KV_BLOCK..end].to_vec();
                let h = block_hash(a.prefix_hash, &toks);
                (a.prefix_hash, a.kv.table[b], toks, h, b + 1)
            };
            let _ = hash;
            self.engine.register_prefix_block(new_hash, &toks, phys);
            let a = &mut self.active[idx];
            a.prefix_hash = new_hash;
            a.cached_blocks = next_done;
        }
    }

    /// One step: every active decoding sequence forwards its pending token,
    /// and at most one prefilling sequence advances by one prompt chunk. All
    /// of it is a single mixed `forward_mixed` batch.
    fn run_step(&mut self) -> Result<()> {
        let t0 = Instant::now();
        // Pre-pass: cancellations, full contexts, and growing block tables
        // before any row borrows a table.
        let n_active = self.active.len();
        let mut done_idx: Vec<usize> = Vec::new();
        let mut fail_idx: Vec<(usize, String)> = Vec::new();
        let mut prefill_idx: Option<usize> = None;
        let mut chunk_len = 0usize;
        for i in 0..n_active {
            let prefilling = self.active[i].prompt_cursor < self.active[i].prompt_tokens;
            if Self::cancelled(&self.active[i].params) {
                self.active[i].stop_reason = "cancel";
                done_idx.push(i);
                continue;
            }
            if prefilling {
                // Reservation deferred until after participant selection
                // (A04): growing every waiting prefill here evicted useful
                // cached prefixes for rows that do not run this step.
                if prefill_idx.is_none() {
                    prefill_idx = Some(i);
                    let a = &self.active[i];
                    chunk_len = (a.prompt_tokens - a.prompt_cursor).min(self.prefill_chunk);
                }
            } else if self.active[i].feed.is_some() {
                let a = &mut self.active[i];
                if a.kv.len >= self.engine.ctx {
                    a.stop_reason = "length";
                    done_idx.push(i);
                    continue;
                }
                let need = a.kv.len + 1;
                if let Err(e) = self.engine.grow_seq(&mut a.kv, need) {
                    fail_idx.push((i, format!("{e}")));
                }
            }
        }
        if !done_idx.is_empty() || !fail_idx.is_empty() {
            let old = std::mem::take(&mut self.active);
            for (i, mut a) in old.into_iter().enumerate() {
                if let Some((_, msg)) = fail_idx.iter().find(|(j, _)| *j == i) {
                    self.fail(&mut a, msg.clone());
                } else if done_idx.contains(&i) {
                    self.finish(&mut a);
                } else {
                    self.active.push(a);
                }
            }
            // Indices shifted after filtering; recompute the prefilling pick.
            prefill_idx = None;
            chunk_len = 0;
            if let Some((i, a)) = self.active.iter().enumerate().find(|(_, a)| {
                a.prompt_cursor < a.prompt_tokens
            }) {
                prefill_idx = Some(i);
                chunk_len = (a.prompt_tokens - a.prompt_cursor).min(self.prefill_chunk);
            }
        }
        // Atomic prefill reservation for the selected participant only.
        // grow_seq failure fails just this request; its partially grown table
        // is returned to the pool with the sequence's other blocks in fail().
        if let Some(pi) = prefill_idx {
            let need = {
                let a = &self.active[pi];
                a.prompt_cursor + chunk_len
            };
            let mut grow_err = None;
            if pi < self.active.len() {
                let a = &mut self.active[pi];
                if a.prompt_cursor < a.prompt_tokens {
                    if let Err(e) = self.engine.grow_seq(&mut a.kv, need) {
                        grow_err = Some(format!("{e}"));
                    }
                }
            }
            if let Some(msg) = grow_err {
                let mut a = self.active.remove(pi);
                self.fail(&mut a, msg);
                prefill_idx = None;
                chunk_len = 0;
            }
        }
        if self.active.is_empty() {
            return Ok(());
        }
        // Build the mixed row list: decode rows first, then the prefill chunk.
        let (decode_owners, prefill_meta, logits) = {
            let mut rows: Vec<BatchRow> = Vec::new();
            let mut decode_owners: Vec<usize> = Vec::new();
            for (i, a) in self.active.iter().enumerate() {
                if let Some(tok) = a.feed {
                    if a.prompt_cursor >= a.prompt_tokens {
                        rows.push(BatchRow { token: tok, pos: a.kv.len, table: &a.kv.table });
                        decode_owners.push(i);
                    }
                }
            }
            let decode_rows = rows.len();
            let prefill_meta = match (prefill_idx, chunk_len) {
                (Some(pidx), n) if n > 0 => {
                    let a = &self.active[pidx];
                    let start = a.prompt_cursor;
                    for k in 0..n {
                        rows.push(BatchRow {
                            token: a.history[start + k],
                            pos: start + k,
                            table: &a.kv.table,
                        });
                    }
                    Some((pidx, decode_rows, start, n))
                }
                _ => None,
            };
            if rows.is_empty() {
                return Ok(());
            }
            let mut logit_rows: Vec<usize> = (0..decode_rows).collect();
            if let Some((pidx, _, _, n)) = prefill_meta {
                let last_chunk = self.active[pidx].prompt_cursor + n >= self.active[pidx].prompt_tokens;
                if last_chunk {
                    logit_rows.push(decode_rows + n - 1);
                }
            }
            let out = self.engine.forward_mixed(&rows, &logit_rows)?;
            (decode_owners, prefill_meta, out)
        };
        self.stats.decode_steps += 1;
        self.stats.batch_tokens += (decode_owners.len() + prefill_meta.map(|m| m.3).unwrap_or(0)) as u64;
        self.stats.max_batch = self
            .stats
            .max_batch
            .max(decode_owners.len() + prefill_meta.map(|m| m.3).unwrap_or(0));
        let mut finished: Vec<usize> = Vec::new();

        // Decode rows: kv already stored the token, sample the next token.
        for (ri, &si) in decode_owners.iter().enumerate() {
            let a = &mut self.active[si];
            a.kv.len += 1;
            let next = a.sampler.sample(&logits[ri], &a.params, &a.history);
            a.history.push(next);
            a.generated += 1;
            a.last_id = next;
            let piece = self.engine.model.tok.decode_bytes(&[next]);
            let out = a.stopf.push(&piece);
            if !out.is_empty() || self.engine.model.tok.is_control(next) {
                (a.sink)(ContEvent::Token(next, out));
            }
            let eot = Some(next) == a.eos
                || a.stopf.hit()
                || self.engine.model.tok.is_stop(next);
            let stop = eot
                || a.generated >= a.params.max_tokens
                || a.kv.len >= self.engine.ctx;
            if stop {
                a.stop_reason = if eot { "stop" } else { "length" };
                finished.push(si);
            } else {
                a.feed = Some(next);
            }
        }

        // Generation may have completed 16-token blocks in the decode region;
        // register them so follow-up requests (chat turns) hit the prefix
        // cache through the assistant's own text.
        for &si in &decode_owners {
            self.cache_completed_prompt_blocks(si);
        }

        // Prefill chunk: advance the cursor; on the final chunk sample the
        // first generated token from the logits of the last prompt token.
        if let Some((pidx, _row_start, start, n)) = prefill_meta {
            self.stats.prefill_steps += 1;
            self.stats.prefill_tokens += n as u64;
            let last_chunk = self.active[pidx].prompt_cursor + n >= self.active[pidx].prompt_tokens;
            let first_logit = if last_chunk {
                Some(&logits[logits.len() - 1])
            } else {
                None
            };
            let a = &mut self.active[pidx];
            a.kv.len = start + n;
            a.prompt_cursor = start + n;
            if let Some(lg) = first_logit {
                let next = a.sampler.sample(lg, &a.params, &a.history);
                a.history.push(next);
                a.generated += 1;
                a.last_id = next;
                let piece = self.engine.model.tok.decode_bytes(&[next]);
                let out = a.stopf.push(&piece);
                if !out.is_empty() || self.engine.model.tok.is_control(next) {
                    (a.sink)(ContEvent::Token(next, out));
                }
                let eot = Some(next) == a.eos
                    || a.stopf.hit()
                    || self.engine.model.tok.is_stop(next);
                let stop = eot
                    || a.generated >= a.params.max_tokens
                    || a.kv.len >= self.engine.ctx;
                if stop {
                    a.stop_reason = if eot { "stop" } else { "length" };
                    finished.push(pidx);
                } else {
                    a.feed = Some(next);
                }
            }
            self.cache_completed_prompt_blocks(pidx);
        }

        if !finished.is_empty() {
            finished.sort_unstable();
            let old = std::mem::take(&mut self.active);
            let mut fi = 0usize;
            for (i, mut a) in old.into_iter().enumerate() {
                if fi < finished.len() && finished[fi] == i {
                    fi += 1;
                    self.finish(&mut a);
                } else {
                    self.active.push(a);
                }
            }
        }
        let cap = self.active.iter().map(|a| a.params.util_cap).fold(1.0f32, f32::min);
        if cap < 1.0 {
            apply_util_cap(cap, t0.elapsed());
        }
        Ok(())
    }

    /// One scheduling iteration: admit at most one pending request, then run
    /// one mixed decode + prefill-chunk step. Returns false when idle.
    pub fn step(&mut self) -> Result<bool> {
        let mut worked = false;
        if self.active.len() < self.engine.slots {
            if let Some(req) = self.pending.pop_front() {
                worked = true;
                self.admit(req);
            }
        }
        if !self.active.is_empty() {
            worked = true;
            self.run_step()?;
        }
        Ok(worked)
    }

    /// Drive the scheduler to completion (tests, single-process batch runs).
    pub fn run_until_idle(&mut self) -> Result<()> {
        while self.step()? {}
        Ok(())
    }

    /// Report an error to every active request and free their blocks (used
    /// when a whole batched step fails, e.g. a device error).
    pub fn fail_all(&mut self, msg: &str) {
        let old = std::mem::take(&mut self.active);
        for mut a in old {
            self.fail(&mut a, msg.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Device;
    use crate::model::Model;
    use std::sync::{Arc, Mutex};

    // GPU tests are serialized process-wide through the shared engine lock:
    // several 7B contexts in parallel exceed the 24 GB card, and parallel
    // env mutation (NO_PSK/NO_MMQ pins) would race mid-forward.
    use crate::engine::tests::GPU_TEST_LOCK;


    /// Restore mutated process env at scope end: tests share one process, and
    /// a leaked TENSORHIVE_* variable silently reconfigures the engines of
    /// later tests (the cancel-flag regression failure was exactly this).
    struct EnvGuard(Vec<(&'static str, Option<String>)>);
    impl EnvGuard {
        fn set(vars: &[&'static str]) -> Self {
            let saved = vars.iter().map(|v| (*v, std::env::var(v).ok())).collect();
            EnvGuard(saved)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in &self.0 {
                unsafe {
                    match v {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
    }

    fn model_path() -> Option<&'static str> {
        let p = r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf";
        if std::path::Path::new(p).exists() {
            Some(p)
        } else {
            None
        }
    }

    fn encode(model: &Model, prompt: &str) -> Vec<u32> {
        let mut ids = model.tok.encode(prompt);
        if let Some(b) = model.bos_token() {
            ids.insert(0, b);
        }
        ids
    }

    type Out = Arc<Mutex<(String, Option<(usize, usize, Option<String>)>)>>;
    fn collect() -> (impl FnMut(ContEvent) + Send + 'static, Out) {
        let out = Arc::new(Mutex::new((String::new(), None)));
        let out2 = out.clone();
        let sink = move |ev: ContEvent| {
            let mut g = out2.lock().unwrap();
            match ev {
                ContEvent::Token(_, b) => g.0.push_str(&String::from_utf8_lossy(&b)),
                ContEvent::Done { prompt_tokens, generated, error, .. } => {
                    g.1 = Some((prompt_tokens, generated, error));
                }
            }
        };
        (sink, out)
    }

    /// A continuous batch of two requests must produce the same tokens as
    /// running both sequentially, and must actually batch them.
    #[test]
    fn continuous_batch_graph_matches_eager() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let prompts = ["The capital of France is", "The capital of Japan is"];
        let params = GenParams { max_tokens: 24, temperature: 0.0, seed: 7, ..Default::default() };
        let run = |graphs: bool| -> Vec<String> {
            if graphs {
                unsafe { std::env::remove_var("TENSORHIVE_NO_MIXED_GRAPH") };
            } else {
                unsafe { std::env::set_var("TENSORHIVE_NO_MIXED_GRAPH", "1") };
            }
            let engine = Engine::new_batched(model.clone(), 256, 2, false, 0).unwrap();
            let mut cont = ContEngine::new(engine);
            let mut outs = Vec::new();
            for p in prompts {
                let ids = encode(&model, p);
                let (sink, out) = collect();
                cont.submit(ContRequest::new(ids, params.clone(), sink));
                outs.push(out);
            }
            cont.run_until_idle().unwrap();
            outs.iter()
                .map(|out| out.lock().unwrap().0.clone())
                .collect()
        };
        let eager = run(false);
        let graphed = run(true);
        assert_eq!(graphed, eager, "graph replay diverged from eager continuous batching");
    }

    #[test]
    fn continuous_batch_matches_sequential() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Prefill numerics must match the sibling test's integer path:
        // batched f16/cuBLAS prefill diverges from single-token decode at
        // fp tie-breaks, which is numerics noise, not batching error.
        let _env = EnvGuard::set(&["TENSORHIVE_NO_PREFILL_F16", "TENSORHIVE_ATTN", "TENSORHIVE_NO_PSK", "TENSORHIVE_NO_MMQ"]);
        unsafe { std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1") };
        unsafe { std::env::set_var("TENSORHIVE_ATTN", "batch") };
        // The fp tie-break noise noted above is exactly decomposed: split-K
        // decode attention (attn_paged_sk) and mmq tensor-core GEMM. Pinning
        // both off aligns reduction orders, making exact-text comparison a
        // true batching-correctness signal (see batch_prefill tests).
        unsafe { std::env::set_var("TENSORHIVE_NO_PSK", "1") };
        unsafe { std::env::set_var("TENSORHIVE_NO_MMQ", "1") };
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let prompts = ["The capital of France is", "The capital of Japan is"];
        let params = GenParams { max_tokens: 6, temperature: 0.0, seed: 7, ..Default::default() };
        // Reference: one engine, two sequential greedy generations.
        let mut eng = Engine::new_shared(model.clone(), 256, false, 0).unwrap();
        eng.set_cuda_graph(false);
        let mut reference = Vec::new();
        for p in prompts {
            eng.reset();
            let ids = encode(&model, p);
            let mut bytes = Vec::new();
            eng.generate(&ids, &params, |_, b| bytes.extend_from_slice(b)).unwrap();
            reference.push(String::from_utf8_lossy(&bytes).to_string());
        }
        // Continuous batching: two slots, both requests in one decode batch.
        let engine = Engine::new_batched(model.clone(), 256, 2, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
        let mut outs = Vec::new();
        for p in prompts {
            let ids = encode(&model, p);
            let (sink, out) = collect();
            cont.submit(ContRequest::new(ids, params.clone(), sink));
            outs.push(out);
        }
        cont.run_until_idle().unwrap();
        assert!(cont.stats.max_batch >= 2, "requests were not batched: {:?}", cont.stats);
        assert!(cont.stats.prefill_steps > 0 && cont.stats.prefill_tokens > 0, "prompt was not chunked-prefilled: {:?}", cont.stats);
        assert_eq!(cont.active(), 0);
        assert_eq!(cont.pending(), 0);
        assert_eq!(cont.engine().free_kv_blocks(), total_blocks, "KV blocks leaked");
        for (i, out) in outs.iter().enumerate() {
            let g = out.lock().unwrap();
            let (pt, gen_, err) = g.1.clone().expect("request never finished");
            assert!(err.is_none(), "request failed: {err:?}");
            assert_eq!(gen_, 6);
            assert!(pt > 0);
            assert_eq!(g.0, reference[i], "request {i} text differs from sequential");
        }
    }

    /// A03 regression: decode batches wider than the attention scores cap
    /// (default 64) must not corrupt memory — before the fix the paged kernel
    /// indexed scores by batch row and rows past the cap overwrote the
    /// neighboring planes. 65 concurrent sessions force a 65-wide decode
    /// batch, and every output must match its sequential greedy reference.
    #[test]
    fn decode_batch_wider_than_scap() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::set(&["TENSORHIVE_NO_PREFILL_F16", "TENSORHIVE_ATTN", "TENSORHIVE_ATTN_SCAP", "TENSORHIVE_NO_PSK", "TENSORHIVE_NO_MMQ"]);
        unsafe { std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1") };
        unsafe { std::env::set_var("TENSORHIVE_ATTN", "batch") };
        // Exact text equality requires aligned numerics: split-K decode
        // attention and mmq tensor-core GEMM are production fast paths whose
        // fp32 reduction-order noise can flip near-tie greedy tokens. The
        // memory-corruption regression this test guards is orthogonal to
        // the attention/gemm reduction order (see batch_prefill tests).
        unsafe { std::env::set_var("TENSORHIVE_NO_PSK", "1") };
        unsafe { std::env::set_var("TENSORHIVE_NO_MMQ", "1") };
        // The overflow condition is batch width > scores cap; shrinking the
        // cap exercises the slicing without needing 65 overlapping decodes.
        // TENSORHIVE_ATTN_SCAP is read in FwdBatch::new, before the engine.
        unsafe { std::env::set_var("TENSORHIVE_ATTN_SCAP", "4") };
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        const SESSIONS: usize = 16;
        let params = GenParams { max_tokens: 3, temperature: 0.0, seed: 5, ..Default::default() };
        // Sequential references.
        let mut eng = Engine::new_shared(model.clone(), 64, false, 0).unwrap();
        eng.set_cuda_graph(false);
        let mut reference = Vec::new();
        for i in 0..SESSIONS {
            let ids = encode(&model, &format!("Question number {i}: the capital of France is"));
            eng.reset();
            let mut bytes = Vec::new();
            eng.generate(&ids, &params, |_, b| bytes.extend_from_slice(b)).unwrap();
            reference.push(String::from_utf8_lossy(&bytes).to_string());
        }
        // Batched: 65 slots, all requests admitted before the first step.
        let engine = Engine::new_batched(model.clone(), 64, SESSIONS, false, 0).unwrap();
        let mut cont = ContEngine::new(engine);
        let mut outs = Vec::new();
        for i in 0..SESSIONS {
            let ids = encode(&model, &format!("Question number {i}: the capital of France is"));
            let (sink, out) = collect();
            cont.submit(ContRequest::new(ids, params.clone(), sink));
            outs.push(out);
        }
        cont.run_until_idle().unwrap();
        assert!(
            cont.stats.max_batch > 4,
            "decode batch never exceeded the shrunk scores cap: {:?}",
            cont.stats
        );
        for (i, out) in outs.iter().enumerate() {
            let g = out.lock().unwrap();
            let (_, gen_, err) = g.1.clone().expect("request never finished");
            assert!(err.is_none(), "request {i} failed: {err:?}");
            assert_eq!(gen_, 3, "request {i} token count");
            assert_eq!(g.0, reference[i], "request {i} text differs from sequential");
        }
    }

    /// The CPU path shares the paged KV code and must also batch correctly.
    #[test]
    fn continuous_batch_cpu_matches_sequential() {
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cpu") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let prompts = ["The capital of France is", "The capital of Germany is"];
        // Three tokens are needed for the two requests to overlap in a decode
        // step: a request with two tokens finishes in the step it is admitted.
        let params = GenParams { max_tokens: 3, temperature: 0.0, seed: 3, ..Default::default() };
        let mut eng = Engine::new_shared(model.clone(), 64, false, 0).unwrap();
        let mut reference = Vec::new();
        for p in prompts {
            eng.reset();
            let ids = encode(&model, p);
            let mut bytes = Vec::new();
            eng.generate(&ids, &params, |_, b| bytes.extend_from_slice(b)).unwrap();
            reference.push(String::from_utf8_lossy(&bytes).to_string());
        }
        let engine = Engine::new_batched(model.clone(), 64, 2, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
        let mut outs = Vec::new();
        for p in prompts {
            let ids = encode(&model, p);
            let (sink, out) = collect();
            cont.submit(ContRequest::new(ids, params.clone(), sink));
            outs.push(out);
        }
        cont.run_until_idle().unwrap();
        assert!(cont.stats.max_batch >= 2);
        assert!(cont.stats.prefill_steps > 0);
        assert_eq!(cont.engine().free_kv_blocks(), total_blocks);
        for (i, out) in outs.iter().enumerate() {
            let g = out.lock().unwrap();
            let (_, gen_, err) = g.1.clone().expect("request never finished");
            assert!(err.is_none(), "request failed: {err:?}");
            assert_eq!(gen_, 3);
            assert_eq!(g.0, reference[i]);
        }
    }

    fn small_model_path() -> Option<String> {
        if let Ok(p) = std::env::var("TENSORHIVE_TEST_MODEL") {
            if std::path::Path::new(&p).exists() {
                return Some(p);
            }
        }
        for p in [
            "C:/Users/user/AppData/Local/Temp/llmtest/gemma3-1b-q4km.gguf",
            "C:/Users/user/AppData/Local/Temp/llmtest/llama32-1b-q4km.gguf",
        ] {
            if std::path::Path::new(p).exists() {
                return Some(p.to_string());
            }
        }
        None
    }

    /// Multi-turn chat pattern: turn 2's prompt re-tokenizes turn 1's prompt
    /// plus the generated answer plus a new question. With decode blocks in
    /// the prefix cache, most of that prompt must NOT re-prefill, and the
    /// output must match a cache-disabled reference exactly (greedy).
    #[test]
    fn chat_followup_reuses_prefix() {
        let Some(path) = small_model_path() else { return };
        let Ok(dev) = Device::parse("cpu") else { return };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(&path), dev, 1.0, 0.82) else { return };
        let model = Arc::new(model);
        let params = GenParams { max_tokens: 40, temperature: 0.0, seed: 5, ..Default::default() };

        let build = |cache: bool| {
            let engine = Engine::new_batched(model.clone(), 1024, 1, false, 0).unwrap();
            let mut cont = ContEngine::new(engine);
            cont.engine_mut().set_prefix_cache(cache);
            cont
        };

        let p1 = "The quick brown fox jumps over the lazy dog near the river bank. Every morning the fox wakes up early and runs through the forest looking for food. The dog prefers to sleep until noon and then walks slowly around the garden. List three colors.";

        // Turn 1.
        let mut cont = build(true);
        let ids1 = encode(&model, p1);
        let (sink, out1) = collect();
        cont.submit(ContRequest::new(ids1.clone(), params.clone(), sink));
        cont.run_until_idle().unwrap();
        let text1 = out1.lock().unwrap().0.clone();
        assert!(!text1.is_empty(), "turn 1 generated nothing");

        // Turn 2: re-tokenized concatenation, as a chat client renders it.
        let p2 = [p1, &text1, " And what about a fourth color? "].concat();
        let ids2 = encode(&model, &p2);
        let full2 = ids2.len();
        let before = cont.stats.prefill_tokens;
        let (sink, out2) = collect();
        cont.submit(ContRequest::new(ids2, params.clone(), sink));
        cont.run_until_idle().unwrap();
        let delta = cont.stats.prefill_tokens - before;
        let text2_cached = out2.lock().unwrap().0.clone();
        let reused = full2 as i64 - delta as i64;
        eprintln!("[prefix-test] turn2 prompt {full2} tokens, prefilled {delta}, reused ~{reused}");
        assert!(
            reused >= 3 * KV_BLOCK as i64,
            "expected at least 3 blocks of reuse, got ~{reused} tokens (prefill {delta} of {full2})"
        );

        // Reference: same two turns with the cache disabled — the second
        // turn's text must be identical under greedy sampling.
        let mut cont_ref = build(false);
        let ids1 = encode(&model, p1);
        let (sink, outr1) = collect();
        cont_ref.submit(ContRequest::new(ids1, params.clone(), sink));
        cont_ref.run_until_idle().unwrap();
        let text1_ref = outr1.lock().unwrap().0.clone();
        assert_eq!(text1, text1_ref, "turn 1 diverges with cache on");
        let p2 = [p1, &text1_ref, " And what about a fourth color? "].concat();
        let ids2 = encode(&model, &p2);
        let (sink, outr2) = collect();
        cont_ref.submit(ContRequest::new(ids2, params.clone(), sink));
        cont_ref.run_until_idle().unwrap();
        let text2_ref = outr2.lock().unwrap().0.clone();
        assert_eq!(text2_cached, text2_ref, "turn 2 diverges: cached vs reference");
    }

    /// A prompt longer than the chunk size prefills over several steps while
    /// another request is decoding, and must match sequential generation.
    #[test]
    fn chunked_prefill_matches_sequential() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Exact text equality requires reduction-order alignment: split-K
        // decode attention and mmq tensor-core GEMM noise flips near-tie
        // greedy tokens (see batch_prefill tests).
        let _env = EnvGuard::set(&["TENSORHIVE_NO_PSK", "TENSORHIVE_NO_MMQ"]);
        unsafe { std::env::set_var("TENSORHIVE_NO_PSK", "1") };
        unsafe { std::env::set_var("TENSORHIVE_NO_MMQ", "1") };
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let long_prompt = "The quick brown fox jumps over the lazy dog. ".repeat(12);
        let prompts = [long_prompt.as_str(), "The capital of France is"];
        let params = GenParams { max_tokens: 2, temperature: 0.0, seed: 11, ..Default::default() };
        // Sequential reference with the native quantized path (token-by-token
        // forward) so this test does not build the 15 GB f16 replica while
        // other GPU tests run in parallel.
        let mut eng = Engine::new_shared(model.clone(), 512, false, 0).unwrap();
        eng.set_cuda_graph(false);
        let mut reference = Vec::new();
        for p in prompts {
            eng.reset();
            let ids = encode(&model, p);
            let mut logits = Vec::new();
            for &t in &ids {
                logits = eng.forward(t).unwrap();
            }
            let mut history = ids.clone();
            let mut bytes = Vec::new();
            for step in 0..2 {
                let next = crate::sample::greedy(&logits, &params, &history);
                history.push(next);
                bytes.extend_from_slice(&model.tok.decode_bytes(&[next]));
                if step + 1 < 2 {
                    logits = eng.forward(next).unwrap();
                }
            }
            reference.push(String::from_utf8_lossy(&bytes).to_string());
        }
        drop(eng);
        let engine = Engine::new_batched(model.clone(), 512, 2, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
        cont.engine_mut().set_prefer_f16(false);
        cont.set_prefill_chunk(64);
        let mut outs = Vec::new();
        for (pi, p) in prompts.iter().enumerate() {
            let ids = encode(&model, p);
            if pi == 0 {
                assert!(ids.len() > 64, "prompt must span multiple chunks");
            }
            let (sink, out) = collect();
            cont.submit(ContRequest::new(ids, params.clone(), sink));
            outs.push(out);
        }
        cont.run_until_idle().unwrap();
        assert!(cont.stats.prefill_steps >= 2, "prompt was not chunked: {:?}", cont.stats);
        assert!(cont.stats.max_batch >= 2, "no mixed decode+prefill step: {:?}", cont.stats);
        assert_eq!(
            cont.engine().free_kv_blocks() + cont.engine().cached_prefix_blocks(),
            total_blocks
        );
        for (i, out) in outs.iter().enumerate() {
            let g = out.lock().unwrap();
            let (_, gen_, err) = g.1.clone().expect("request never finished");
            assert!(err.is_none(), "request failed: {err:?}");
            assert_eq!(gen_, 2);
            assert_eq!(g.0, reference[i], "request {i} text differs from sequential");
        }
    }

    /// A repeated prompt must reuse its cached complete KV blocks instead of
    /// recomputing them, and produce identical output.
    #[test]
    fn prefix_cache_reuses_blocks_and_keeps_output() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(8);
        let params = GenParams { max_tokens: 2, temperature: 0.0, seed: 5, ..Default::default() };
        let engine = Engine::new_batched(model.clone(), 512, 1, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
        cont.engine_mut().set_prefer_f16(false);
        let ids = encode(&model, &prompt);
        assert!(ids.len() >= 2 * KV_BLOCK, "prompt must span cache blocks");
        let mut texts = Vec::new();
        for _ in 0..2 {
            let (sink, out) = collect();
            cont.submit(ContRequest::new(ids.clone(), params.clone(), sink));
            cont.run_until_idle().unwrap();
            let g = out.lock().unwrap();
            let (_, gen_, err) = g.1.clone().expect("request never finished");
            assert!(err.is_none(), "request failed: {err:?}");
            assert_eq!(gen_, 2);
            texts.push(g.0.clone());
        }
        assert_eq!(texts[0], texts[1], "cached-prefix output differs");
        assert!(cont.engine().prefix_hits >= (ids.len() / KV_BLOCK) as u64,
            "prefix blocks were not reused: hits={}", cont.engine().prefix_hits);
        assert_eq!(
            cont.engine().free_kv_blocks() + cont.engine().cached_prefix_blocks(),
            total_blocks
        );
    }

    /// A sequence that fills the context stops cleanly and frees its blocks.
    #[test]
    fn context_limit_finishes_and_frees_blocks() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let engine = Engine::new_batched(model.clone(), 32, 1, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
        cont.engine_mut().set_prefer_f16(false);
        let ids = encode(&model, "The capital of France is");
        let pt = ids.len();
        let params = GenParams { max_tokens: 64, temperature: 0.0, ..Default::default() };
        let (sink, out) = collect();
        cont.submit(ContRequest::new(ids, params, sink));
        cont.run_until_idle().unwrap();
        let g = out.lock().unwrap();
        let (got_pt, generated, err) = g.1.clone().expect("request never finished");
        assert!(err.is_none(), "unexpected error: {err:?}");
        assert_eq!(got_pt, pt);
        // Prefill stores pt tokens and samples one; each further token needs
        // one more position, so the run stops when the context is full.
        assert_eq!(generated, 32 - pt + 1);
        // Blocks retained by the prefix cache are not free, but they are not
        // leaked either: the pool invariant is free + cached == total.
        assert_eq!(
            cont.engine().free_kv_blocks() + cont.engine().cached_prefix_blocks(),
            total_blocks
        );
    }

    /// A cancelled request ends without generating and returns its blocks.
    #[test]
    fn cancelled_request_frees_blocks() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let engine = Engine::new_batched(model.clone(), 64, 2, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
        cont.engine_mut().set_prefer_f16(false);
        let ids = encode(&model, "Hello");
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let params = GenParams {
            max_tokens: 8,
            temperature: 0.0,
            cancel: Some(cancel),
            ..Default::default()
        };
        let (sink, out) = collect();
        cont.submit(ContRequest::new(ids, params, sink));
        cont.run_until_idle().unwrap();
        let g = out.lock().unwrap();
        let (_, generated, err) = g.1.clone().expect("request never finished");
        assert!(err.is_none());
        assert_eq!(generated, 0);
        assert_eq!(cont.engine().free_kv_blocks(), total_blocks);
    }
}
