// cont.rs — continuous batching scheduler on top of the paged KV engine.
//
// Many requests share one engine and one block pool. Each request keeps its
// own block table, sampler and stop filter. Every decode step forwards one
// token per active request as a single mixed batch, so the weight matrices
// are read once per step regardless of how many requests are active. A new
// request is prefilled (chunked internally) when a slot is free and joins the
// decode batch from the next step on.

use crate::engine::{BatchRow, Engine, SeqKv};
use crate::sample::{apply_util_cap, GenParams, Sampler, StopFilter};
use anyhow::Result;
use std::collections::VecDeque;
use std::time::Instant;

/// Events a request's sink receives. `Done` is always the last event.
pub enum ContEvent {
    /// (token id, decoded byte piece)
    Token(u32, Vec<u8>),
    Done {
        prompt_tokens: usize,
        generated: usize,
        error: Option<String>,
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
    /// Token to forward at the next decode step.
    feed: Option<u32>,
    sink: Box<dyn FnMut(ContEvent) + Send>,
}

#[derive(Debug, Default, Clone)]
pub struct ContStats {
    pub prompts: u64,
    pub decode_steps: u64,
    /// Token rows forwarded in decode steps (sum of batch sizes).
    pub batch_tokens: u64,
    pub max_batch: usize,
    pub completed: u64,
}

pub struct ContEngine {
    engine: Engine,
    active: Vec<Active>,
    pending: VecDeque<ContRequest>,
    pub stats: ContStats,
}

impl ContEngine {
    pub fn new(mut engine: Engine) -> Self {
        // A decode step is one GEMM over all active sequences; cuBLAS f16 is
        // much faster per weight byte than the dp4a batch GEMV, but only if
        // the f16 weight replica fits together with KV and workspace. For
        // large models (e.g. 24B) keep the native quantized path instead of
        // accumulating a partial f16 cache.
        let f16 = engine.prefer_f16_fits();
        engine.set_prefer_f16(f16);
        Self {
            engine,
            active: Vec::new(),
            pending: VecDeque::new(),
            stats: ContStats::default(),
        }
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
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
        });
        self.stats.completed += 1;
    }

    fn fail(&mut self, a: &mut Active, msg: String) {
        self.engine.free_seq(&mut a.kv);
        (a.sink)(ContEvent::Done {
            prompt_tokens: a.prompt_tokens,
            generated: a.generated,
            error: Some(msg),
        });
        self.stats.completed += 1;
    }

    /// Admit one pending request: prefill its prompt and sample the first
    /// token. Finished or failed requests are reported and their blocks freed.
    fn admit(&mut self, req: ContRequest) {
        let ContRequest { ids, params, mut sink } = req;
        let pt = ids.len();
        let fail = |sink: &mut Box<dyn FnMut(ContEvent) + Send>, pt: usize, msg: String| {
            sink(ContEvent::Done { prompt_tokens: pt, generated: 0, error: Some(msg) });
        };
        if ids.is_empty() {
            fail(&mut sink, 0, "empty prompt".into());
            return;
        }
        if params.max_tokens == 0 {
            sink(ContEvent::Done { prompt_tokens: pt, generated: 0, error: None });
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
        let mut kv = self.engine.alloc_seq();
        let logits = match self.engine.prefill_seq(&mut kv, &ids) {
            Ok(l) => l,
            Err(e) => {
                self.engine.free_seq(&mut kv);
                fail(&mut sink, pt, format!("prefill failed: {e}"));
                return;
            }
        };
        self.stats.prompts += 1;
        let mut a = Active {
            kv,
            sampler: Sampler::new(params.seed),
            stopf: StopFilter::new(&params.stop),
            params,
            history: ids.clone(),
            prompt_tokens: pt,
            generated: 0,
            last_id: *ids.last().unwrap_or(&0),
            eos,
            feed: None,
            sink,
        };
        if Self::cancelled(&a.params) {
            self.finish(&mut a);
            return;
        }
        let next = a.sampler.sample(&logits, &a.params, &a.history);
        a.history.push(next);
        a.generated += 1;
        a.last_id = next;
        let piece = self.engine.model.tok.decode_bytes(&[next]);
        let out = a.stopf.push(&piece);
        if !out.is_empty() {
            (a.sink)(ContEvent::Token(next, out));
        }
        let stop = Some(next) == a.eos
            || a.stopf.hit()
            || self.engine.model.tok.is_control(next)
            || a.generated >= a.params.max_tokens
            || a.kv.len >= self.engine.ctx;
        if stop {
            self.finish(&mut a);
        } else {
            a.feed = Some(next);
            self.active.push(a);
        }
    }

    /// One batched decode step over every active sequence.
    fn decode_step(&mut self) -> Result<()> {
        let t0 = Instant::now();
        // Pre-pass: grow block tables (or note cancellations / full contexts)
        // before any immutable row borrow is taken.
        let n_active = self.active.len();
        let mut done_idx: Vec<usize> = Vec::new();
        let mut fail_idx: Vec<(usize, String)> = Vec::new();
        for i in 0..n_active {
            let a = &mut self.active[i];
            if a.feed.is_none() {
                continue;
            }
            if Self::cancelled(&a.params) || a.kv.len >= self.engine.ctx {
                done_idx.push(i);
                continue;
            }
            let need = a.kv.len + 1;
            if let Err(e) = self.engine.grow_seq(&mut a.kv, need) {
                fail_idx.push((i, format!("{e}")));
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
        }
        if self.active.is_empty() {
            return Ok(());
        }
        // Build the mixed batch: one row per active sequence. The rows only
        // borrow the block tables for the duration of the engine call.
        let (row_seq, logits) = {
            let mut rows: Vec<BatchRow> = Vec::with_capacity(self.active.len());
            let mut row_seq: Vec<usize> = Vec::with_capacity(self.active.len());
            for (i, a) in self.active.iter().enumerate() {
                let tok = match a.feed {
                    Some(t) => t,
                    None => continue,
                };
                rows.push(BatchRow { token: tok, pos: a.kv.len, table: &a.kv.table });
                row_seq.push(i);
            }
            if rows.is_empty() {
                return Ok(());
            }
            let logit_rows: Vec<usize> = (0..rows.len()).collect();
            let l = self.engine.forward_mixed(&rows, &logit_rows)?;
            (row_seq, l)
        };
        self.stats.decode_steps += 1;
        self.stats.batch_tokens += row_seq.len() as u64;
        self.stats.max_batch = self.stats.max_batch.max(row_seq.len());
        let mut finished: Vec<usize> = Vec::new();
        for (ri, &si) in row_seq.iter().enumerate() {
            let a = &mut self.active[si];
            a.kv.len += 1;
            let next = a.sampler.sample(&logits[ri], &a.params, &a.history);
            a.history.push(next);
            a.generated += 1;
            a.last_id = next;
            let piece = self.engine.model.tok.decode_bytes(&[next]);
            let out = a.stopf.push(&piece);
            if !out.is_empty() {
                (a.sink)(ContEvent::Token(next, out));
            }
            let stop = Some(next) == a.eos
                || a.stopf.hit()
                || self.engine.model.tok.is_control(next)
                || a.generated >= a.params.max_tokens
                || a.kv.len >= self.engine.ctx;
            if stop {
                finished.push(si);
            } else {
                a.feed = Some(next);
            }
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
    /// one batched decode step. Returns false when there is nothing to do.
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
            self.decode_step()?;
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
        if let Some(b) = model.tok.bos {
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
                ContEvent::Done { prompt_tokens, generated, error } => {
                    g.1 = Some((prompt_tokens, generated, error));
                }
            }
        };
        (sink, out)
    }

    /// A continuous batch of two requests must produce the same tokens as
    /// running both sequentially, and must actually batch them.
    #[test]
    fn continuous_batch_matches_sequential() {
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
        assert!(cont.stats.max_batch == 2, "requests were not batched: {:?}", cont.stats);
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
        assert_eq!(cont.stats.max_batch, 2);
        assert_eq!(cont.engine().free_kv_blocks(), total_blocks);
        for (i, out) in outs.iter().enumerate() {
            let g = out.lock().unwrap();
            let (_, gen_, err) = g.1.clone().expect("request never finished");
            assert!(err.is_none(), "request failed: {err:?}");
            assert_eq!(gen_, 3);
            assert_eq!(g.0, reference[i]);
        }
    }

    /// A sequence that fills the context stops cleanly and frees its blocks.
    #[test]
    fn context_limit_finishes_and_frees_blocks() {
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let engine = Engine::new_batched(model.clone(), 32, 1, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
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
        assert_eq!(cont.engine().free_kv_blocks(), total_blocks);
    }

    /// A cancelled request ends without generating and returns its blocks.
    #[test]
    fn cancelled_request_frees_blocks() {
        let Some(path) = model_path() else { return; };
        let Ok(dev) = Device::parse("cuda") else { return; };
        let Ok(model) = Model::open_device_shares(std::path::Path::new(path), dev, 1.0, 0.82) else { return; };
        let model = Arc::new(model);
        let engine = Engine::new_batched(model.clone(), 64, 2, false, 0).unwrap();
        let total_blocks = engine.total_kv_blocks();
        let mut cont = ContEngine::new(engine);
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
