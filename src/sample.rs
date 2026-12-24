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
    /// Stop sequences: generation ends as soon as one appears in the output,
    /// and the sequence itself is never emitted (OpenAI `stop` semantics).
    pub stop: Vec<String>,
    /// Duty-cycle cap (0..1): generation sleeps between tokens so the average
    /// device load stays at or below this fraction. 1.0 = no throttle.
    pub util_cap: f32,
    /// Set from another thread to stop generation early (client disconnect).
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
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
            stop: Vec::new(),
            util_cap: 1.0,
            cancel: None,
        }
    }
}

/// Streaming stop-sequence filter.
///
/// Token pieces are fed in arbitrary byte chunks, so a stop string can span
/// several tokens. We hold back the longest suffix that is still a prefix of
/// some stop string and emit everything before it; on a full match the rest is
/// dropped and `hit` becomes true.
pub struct StopFilter {
    stops: Vec<Vec<u8>>,
    pending: Vec<u8>,
    hit: bool,
}

impl StopFilter {
    pub fn new(stops: &[String]) -> Self {
        Self {
            stops: stops
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| s.as_bytes().to_vec())
                .collect(),
            pending: Vec::new(),
            hit: false,
        }
    }

    pub fn active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// Feed a piece; returns the bytes that are safe to emit.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<u8> {
        if self.hit {
            return Vec::new();
        }
        if self.stops.is_empty() {
            return bytes.to_vec();
        }
        self.pending.extend_from_slice(bytes);
        // Earliest complete stop match wins.
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = find(&self.pending, s) {
                earliest = Some(match earliest {
                    Some(e) => e.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let out = self.pending[..pos].to_vec();
            self.pending.clear();
            self.hit = true;
            return out;
        }
        let hold = self.holdback();
        let emit = self.pending.len() - hold;
        self.pending.drain(..emit).collect()
    }

    /// Longest suffix of the pending buffer that could still grow into a stop.
    fn holdback(&self) -> usize {
        let mut best = 0;
        for s in &self.stops {
            let max = s.len().min(self.pending.len());
            for l in (best + 1)..=max {
                if self.pending[self.pending.len() - l..] == s[..l] {
                    best = l;
                }
            }
        }
        best
    }

    pub fn hit(&self) -> bool {
        self.hit
    }

    /// Emit whatever is still held back when generation ends normally.
    pub fn flush(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

pub struct Sampler {
    rng: StdRng,
}

/// Sleep so that a busy period occupies at most `cap` of wall time.
///
/// Device "utilization" is not directly settable, but a duty cycle is: after
/// each token we know how long the work took and how long the gap should be
/// for the average load to stay at `cap`. Returns the time slept.
pub fn apply_util_cap(cap: f32, busy: std::time::Duration) -> std::time::Duration {
    if !(0.01..1.0).contains(&cap) {
        return std::time::Duration::ZERO;
    }
    let busy_s = busy.as_secs_f64();
    let target = busy_s / cap as f64;
    let sleep_s = target - busy_s;
    if sleep_s <= 0.0 {
        return std::time::Duration::ZERO;
    }
    let d = std::time::Duration::from_secs_f64(sleep_s);
    std::thread::sleep(d);
    d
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
        // fast top-k: single pass with a fixed-capacity min-heap keyed by
        // score. The previous select_nth_unstable_by over the full vocab
        // re-scanned ~150k logits through an indirect comparator on every
        // partition step — over a millisecond per token on this machine.
        // The heap costs one compare per element in the common case plus
        // rare log-k insertions, and selects the same top-k set (ties are
        // broken by scan order, matching the prior unstable ordering closely
        // enough for sampling: exact-tie logits measure zero in practice).
        let k = if p.top_k > 0 && p.top_k < scores.len() { p.top_k } else { scores.len() };
        let idx: Vec<usize> = if k == scores.len() {
            (0..scores.len()).collect()
        } else {
            topk_indices(&scores, k)
        };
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


/// Indices of the `k` largest logits in one cache-friendly pass: a
/// fixed-capacity min-heap (as a small sorted-unsorted hybrid — plain binary
/// heap on (score, index) pairs). Elements worse than the current heap root
/// are rejected with one comparison.
fn topk_indices(scores: &[f32], k: usize) -> Vec<usize> {
    use std::collections::BinaryHeap;
    use std::cmp::Ordering;
    // inverted wrapper so the BinaryHeap (max-heap) evicts the SMALLEST score
    struct Ent(f32, usize);
    impl PartialEq for Ent {
        fn eq(&self, o: &Self) -> bool { self.0 == o.0 }
    }
    impl Eq for Ent {}
    impl PartialOrd for Ent {
        fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
    }
    impl Ord for Ent {
        fn cmp(&self, o: &Self) -> Ordering {
            // reversed: larger score = smaller ordering priority, so peek/pop
            // yield the minimum-score entry
            o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal)
        }
    }
    let mut heap: BinaryHeap<Ent> = BinaryHeap::with_capacity(k + 1);
    let mut cutoff = f32::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        if heap.len() >= k && s <= cutoff {
            continue;
        }
        heap.push(Ent(s, i));
        if heap.len() > k {
            heap.pop();
        }
        if heap.len() >= k {
            if let Some(top) = heap.peek() {
                cutoff = top.0;
            }
        }
    }
    heap.into_iter().map(|e| e.1).collect()
}

pub fn argmax(v: &[f32]) -> usize {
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

    #[test]
    fn stop_filter_spans_tokens() {
        let mut f = StopFilter::new(&["</s>".to_string()]);
        assert_eq!(f.push(b"hello <"), b"hello ");
        assert_eq!(f.push(b"/s"), b"");
        assert_eq!(f.push(b"> more"), b"");
        assert!(f.hit());
        // Nothing after a hit is emitted.
        assert_eq!(f.push(b"tail"), b"");
    }

    #[test]
    fn stop_filter_holdback_without_hit() {
        let mut f = StopFilter::new(&["END".to_string()]);
        assert_eq!(f.push(b"abc E"), b"abc ");
        // "EN" is a prefix of END: still held back.
        assert_eq!(f.push(b"N"), b"");
        assert_eq!(f.push(b"EX"), b"ENEX");
        assert!(!f.hit());
        assert_eq!(f.flush(), b"");
    }

    #[test]
    fn stop_filter_flushes_held_prefix_at_end() {
        let mut f = StopFilter::new(&["END".to_string()]);
        assert_eq!(f.push(b"abc EN"), b"abc ");
        assert_eq!(f.flush(), b"EN");
    }

    #[test]
    fn stop_filter_disabled_emits_everything() {
        let mut f = StopFilter::new(&[]);
        assert_eq!(f.push(b"raw bytes"), b"raw bytes");
        assert!(!f.hit());
    }

    #[test]
    fn util_cap_sleeps_proportionally() {
        use std::time::Duration;
        // 100 ms busy at a 50% cap should sleep ~100 ms.
        let slept = apply_util_cap(0.5, Duration::from_millis(100));
        assert!((slept.as_millis() as i64 - 100).abs() <= 20, "slept {slept:?}");
        // No cap: no sleep.
        assert_eq!(apply_util_cap(1.0, Duration::from_millis(100)), Duration::ZERO);
        // Cap above 1 or zero: no sleep.
        assert_eq!(apply_util_cap(0.0, Duration::from_millis(100)), Duration::ZERO);
    }
}
