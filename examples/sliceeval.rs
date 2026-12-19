// Compare two full logit matrices from `tensorhive logits --full`
// (teacher-forcing): the untouched model against a sliced configuration.
// Prints KL(teacher || slice), top-1 agreement (all / at teacher margin),
// mean |dlogit| and the centered relative L2 of the logit differences.
//
//   sliceeval teacher.bin slice.bin <vocab>

use std::io::Read;

fn load(path: &str) -> Vec<f32> {
    let mut f = std::fs::File::open(path).unwrap();
    let mut b = Vec::new();
    f.read_to_end(&mut b).unwrap();
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: sliceeval teacher.bin slice.bin <vocab>");
        std::process::exit(2);
    }
    let v: usize = a[3].parse().unwrap();
    let t = load(&a[1]);
    let s = load(&a[2]);
    assert_eq!(t.len(), s.len(), "matrix size mismatch {} vs {}", t.len(), s.len());
    assert_eq!(t.len() % v, 0);
    let rows = t.len() / v;
    let mut kl = Vec::with_capacity(rows);
    let mut agree = 0usize;
    let mut agree_m = 0usize;
    let mut n_m = 0usize;
    let mut dlog = 0.0f64;
    let mut rel = 0.0f64;
    for r in 0..rows {
        let tr = &t[r * v..(r + 1) * v];
        let sr = &s[r * v..(r + 1) * v];
        let (mut t1, mut t2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut i1 = 0usize;
        let mut s1 = 0usize;
        let mut st = f32::NEG_INFINITY;
        let mut mt = tr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut ms = sr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for i in 0..v {
            if tr[i] > t1 { t2 = t1; t1 = tr[i]; i1 = i; } else if tr[i] > t2 { t2 = tr[i]; }
            if sr[i] > st { st = sr[i]; s1 = i; }
            dlog += (tr[i] - sr[i]).abs() as f64;
        }
        let (mut zt, mut zs) = (0.0f64, 0.0f64);
        for i in 0..v {
            zt += ((tr[i] - mt) as f64).exp();
            zs += ((sr[i] - ms) as f64).exp();
        }
        let mut k = 0.0f64;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..v {
            let pt = ((tr[i] - mt) as f64).exp() / zt;
            let ps = ((sr[i] - ms) as f64).exp() / zs;
            if pt > 1e-12 {
                k += pt * (pt / ps).ln();
            }
            let d = (tr[i] - sr[i]) as f64;
            num += d * d;
            den += ((tr[i] - mt) as f64).powi(2);
        }
        rel += (num / den.max(1e-12)).sqrt();
        kl.push(k);
        if i1 == s1 { agree += 1; }
        if t1 - t2 > 0.25 {
            n_m += 1;
            if i1 == s1 { agree_m += 1; }
        }
    }
    kl.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let mean = kl.iter().sum::<f64>() / rows as f64;
    let p90 = kl[(rows * 9) / 10];
    println!(
        "rows={rows} KL_mean={mean:.4} KL_median={:.4} KL_p90={p90:.4} KL_max={:.4} agree={}/{} agree@margin0.25={}/{} mean_abs_dlogit={:.3} relL2={:.4}",
        kl[rows / 2],
        kl[rows - 1],
        agree, rows, agree_m, n_m,
        dlog / (rows * v) as f64,
        rel / rows as f64,
    );
}
