// tier.rs — expert hot-cache with SSD-backed cold weights.
//
// The GGUF file is mmap'd, so untouched expert tensors live in the page cache
// or on disk. This cache keeps dequantized expert FFNs in RAM up to a budget
// and asks the OS to read ahead (madvise WILLNEED) before a miss.

use crate::model::Model;
use crate::quant;
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// One expert projection kept in its packed GGML form.
///
/// A Q4 expert is ~0.5 bytes/value; dequantizing it to f32 before caching made
/// the RAM tier 8x larger than the weights it holds, so the hot set was much
/// smaller than the budget suggested. The dot product dequantizes on the fly
/// (integer path where available).
pub struct QuantMatrix {
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl QuantMatrix {
    /// y = M x, using the Q8 activation path when the type supports it.
    ///
    /// Errors are propagated: an inference engine must never return zeros for
    /// a corrupt or truncated weight slice.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        if x.len() != self.cols {
            anyhow::bail!(
                "expert matvec: expected {} inputs, got {}",
                self.cols,
                x.len()
            );
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let int_act = if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        let out: Result<Vec<f32>> = (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &self.data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(self.dtype, row, act),
                        None => quant::dot_buf(self.dtype, row, x, buf),
                    }
                },
            )
            .collect();
        out
    }
}

pub struct ExpertWeights {
    pub gate: QuantMatrix, // [expert_ff x n_embd]
    pub up: QuantMatrix,   // [expert_ff x n_embd]
    pub down: QuantMatrix, // [n_embd x expert_ff]
    pub bytes: usize,
}

#[derive(Default)]
pub struct TierStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Bytes for which the OS read-ahead hint was issued. This is not a
    /// measurement of physical disk reads - Windows/Linux do not expose that
    /// per process without ETW/eBPF counters.
    pub advised_bytes: u64,
}

pub struct ExpertTier {
    budget: usize,
    /// Bytes promised to an in-flight batch: those experts are alive even if
    /// the LRU evicts them, so the cache must not plan to reuse that space.
    reserved: usize,
    used: usize,
    cache: HashMap<(usize, usize), Arc<ExpertWeights>>,
    order: VecDeque<(usize, usize)>,
    pub stats: TierStats,
}

impl ExpertTier {
    pub fn new(budget_mb: usize) -> Self {
        Self {
            budget: budget_mb.saturating_mul(1024 * 1024),
            reserved: 0,
            used: 0,
            cache: HashMap::new(),
            order: VecDeque::new(),
            stats: TierStats::default(),
        }
    }

    pub fn cached_bytes(&self) -> usize {
        self.used
    }

    /// Announce that `n` experts of `bytes_each` will be alive at once. The
    /// cache shrinks its effective budget for the duration so the real peak
    /// stays within --expert-cache-mb.
    pub fn begin_batch(&mut self, n: usize, bytes_each: usize) {
        self.reserved = n.saturating_mul(bytes_each);
    }

    pub fn end_batch(&mut self) {
        self.reserved = 0;
    }

    fn effective_budget(&self) -> usize {
        self.budget.saturating_sub(self.reserved)
    }

    fn gate_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_gate_exps.weight")
    }
    fn up_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_up_exps.weight")
    }
    fn down_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_down_exps.weight")
    }

    /// Ask the OS to read the selected experts ahead of use. Called once per
    /// MoE layer for all routed experts, so their SSD reads overlap with the
    /// compute of the first expert instead of serializing behind it.
    pub fn prefetch_experts(&mut self, model: &Model, layer: usize, experts: &[usize]) {
        for &expert in experts {
            if self.cache.contains_key(&(layer, expert)) {
                continue;
            }
            for name in [Self::gate_name(layer), Self::up_name(layer), Self::down_name(layer)] {
                if let (Ok((off, len)), Ok(t)) = (model.expert_byte_range(&name, expert), model.tensor(&name)) {
                    model.gguf.advise_range(t, off, len);
                    self.stats.advised_bytes += len;
                }
            }
        }
    }

    pub fn get_or_load(&mut self, model: &Model, layer: usize, expert: usize) -> Result<Arc<ExpertWeights>> {
        if let Some(w) = self.cache.get(&(layer, expert)) {
            self.stats.hits += 1;
            if let Some(pos) = self.order.iter().position(|k| *k == (layer, expert)) {
                self.order.remove(pos);
            }
            self.order.push_back((layer, expert));
            return Ok(w.clone());
        }
        self.stats.misses += 1;
        let gate_t = Self::gate_name(layer);
        let up_t = Self::up_name(layer);
        let down_t = Self::down_name(layer);
        // Read-ahead from SSD/page cache before dequantizing.
        for name in [&gate_t, &up_t, &down_t] {
            if let Ok((off, len)) = model.expert_byte_range(name, expert) {
                model.gguf.advise_range(model.tensor(name)?, off, len);
                self.stats.advised_bytes += len;
            }
        }
        let (gd, gc, gr, gb) = model.expert_matrix_raw(&gate_t, expert)?;
        let (ud, uc, ur, ub) = model.expert_matrix_raw(&up_t, expert)?;
        let (dd, dc, dr, db) = model.expert_matrix_raw(&down_t, expert)?;
        let gate = QuantMatrix { dtype: gd, rows: gr, cols: gc, data: gb.to_vec() };
        let up = QuantMatrix { dtype: ud, rows: ur, cols: uc, data: ub.to_vec() };
        let down = QuantMatrix { dtype: dd, rows: dr, cols: dc, data: db.to_vec() };
        let bytes = gate.data.len() + up.data.len() + down.data.len();
        let w = Arc::new(ExpertWeights { gate, up, down, bytes });
        if self.budget == 0 || w.bytes > self.effective_budget() {
            return Ok(w);
        }
        while self.used + w.bytes > self.effective_budget() {
            match self.order.pop_front() {
                Some(k) => {
                    if let Some(old) = self.cache.remove(&k) {
                        self.used = self.used.saturating_sub(old.bytes);
                        self.stats.evictions += 1;
                    }
                }
                None => break,
            }
        }
        self.cache.insert((layer, expert), w.clone());
        self.order.push_back((layer, expert));
        self.used += w.bytes;
        Ok(w)
    }
}
