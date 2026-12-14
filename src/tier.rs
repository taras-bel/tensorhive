// tier.rs — expert hot-cache with SSD-backed cold weights.
//
// The GGUF file is mmap'd, so untouched expert tensors live in the page cache
// or on disk. This cache keeps dequantized expert FFNs in RAM up to a budget
// and asks the OS to read ahead (madvise WILLNEED) before a miss.

use crate::model::Model;
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

pub struct ExpertWeights {
    pub gate: Vec<f32>, // [expert_ff x n_embd]
    pub up: Vec<f32>,   // [expert_ff x n_embd]
    pub down: Vec<f32>, // [n_embd x expert_ff]
    pub bytes: usize,
}

#[derive(Default)]
pub struct TierStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetched_bytes: u64,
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
                    self.stats.prefetched_bytes += len;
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
                self.stats.prefetched_bytes += len;
            }
        }
        let gate = model.expert_matrix(&gate_t, expert)?;
        let up = model.expert_matrix(&up_t, expert)?;
        let down = model.expert_matrix(&down_t, expert)?;
        let bytes = (gate.len() + up.len() + down.len()) * 4;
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
