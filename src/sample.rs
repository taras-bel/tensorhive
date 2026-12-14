// sample.rs — token sampling (greedy, temperature, top-k, top-p, repetition).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub speculative: bool,
    pub draft_n: usize,
    pub draft_k: usize,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
            speculative: false,
            draft_n: 3,
            draft_k: 4,
        }
    }
}

pub struct Sampler {
    rng: StdRng,
}

pub fn greedy(logits: &[f32], p: &GenParams, recent: &[u32]) -> u32 {
    let mut scores = logits.to_vec();
    apply_penalty(&mut scores, p, recent);
    argmax(&scores) as u32
}

fn apply_penalty(scores: &mut [f32], p: &GenParams, recent: &[u32]) {
    if p.repeat_penalty == 1.0 || p.repeat_last_n == 0 {
        return;
    }
    let start = recent.len().saturating_sub(p.repeat_last_n);
    for &t in &recent[start..] {
        let i = t as usize;
        if i < scores.len() {
            if scores[i] > 0.0 {
                scores[i] /= p.repeat_penalty;
            } else {
                scores[i] *= p.repeat_penalty;
            }
        }
    }
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self { rng: StdRng::seed_from_u64(seed) }
    }

    pub fn sample(&mut self, logits: &[f32], p: &GenParams, recent: &[u32]) -> u32 {
        let mut scores = logits.to_vec();
        apply_penalty(&mut scores, p, recent);
        if p.temperature <= 0.0 {
            return argmax(&scores) as u32;
        }
        let inv = 1.0 / p.temperature;
        let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        if p.top_k > 0 && p.top_k < idx.len() {
            idx.select_nth_unstable_by(p.top_k, |&a, &b| {
                scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.truncate(p.top_k);
        }
        let mut probs: Vec<(usize, f32)> = idx
            .into_iter()
            .map(|i| (i, ((scores[i] - max) * inv).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if !(sum > 0.0) {
            return argmax(&scores) as u32;
        }
        for (_, p) in probs.iter_mut() {
            *p /= sum;
        }
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        // nucleus
        if p.top_p > 0.0 && p.top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = probs.len();
            for (i, (_, pr)) in probs.iter().enumerate() {
                cum += pr;
                if cum >= p.top_p {
                    keep = i + 1;
                    break;
                }
            }
            probs.truncate(keep);
        }
        let total: f32 = probs.iter().map(|(_, p)| *p).sum();
        let mut r = self.rng.gen::<f32>() * total;
        for (i, pr) in &probs {
            r -= pr;
            if r <= 0.0 {
                return *i as u32;
            }
        }
        probs.last().map(|(i, _)| *i as u32).unwrap_or(0)
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_argmax() {
        let mut s = Sampler::new(1);
        let p = GenParams { temperature: 0.0, ..Default::default() };
        assert_eq!(s.sample(&[0.1, 2.0, 1.0], &p, &[]), 1);
    }

    #[test]
    fn top_k_limits_choices() {
        let mut s = Sampler::new(7);
        let p = GenParams { temperature: 1.0, top_k: 2, top_p: 1.0, repeat_penalty: 1.0, ..Default::default() };
        let logits = [0.0, 10.0, 9.0, -10.0];
        for _ in 0..100 {
            let t = s.sample(&logits, &p, &[]);
            assert!(t == 1 || t == 2);
        }
    }
}
