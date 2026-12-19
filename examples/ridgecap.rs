// Offline upper-bound test for the low-rank compensation idea
// (docs/CORE-SLICING-CONCEPT-RU.txt, 04.3): can a cheap map of a layer's
// INPUT reconstruct that layer's own contribution to the residual stream?
//
// Inputs are TENSORHIVE_DUMP_HIDDEN=1 files hidden_l{L}_p{P}.bin written by the
// CPU per-token path (x AFTER layer L at position P). For a target layer L:
//   X = x after layer L-1   (input of layer L)
//   D = x after layer L  -  X   (what skipping layer L throws away)
// Ridge regression with random ReLU features, fitted on the train split,
// captured energy 1 - ||D - phi(X) W||^2 / ||D||^2 reported on the test split.
//
//   ridgecap <dir> <layer L> <embd> <n_train_pos> <n_test_pos> [features]

use std::io::Read;

fn load(dir: &str, l: usize, p: usize, d: usize) -> Vec<f32> {
    let mut f = std::fs::File::open(format!("{dir}/hidden_l{l}_p{p}.bin")).unwrap();
    let mut b = Vec::new();
    f.read_to_end(&mut b).unwrap();
    assert_eq!(b.len(), d * 4);
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: ridgecap <dir> <layer> <embd> <n_train> <n_test> [features]");
        std::process::exit(2);
    }
    let dir = &a[1];
    let l: usize = a[2].parse().unwrap();
    let d: usize = a[3].parse().unwrap();
    let nt: usize = a[4].parse().unwrap();
    let ne: usize = a[5].parse().unwrap();
    let m: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(256);

    let pos: Vec<usize> = (0..nt + ne).collect();
    let xs: Vec<Vec<f32>> = pos.iter().map(|&p| load(dir, l - 1, p, d)).collect();
    let ys: Vec<Vec<f32>> = pos.iter().map(|&p| load(dir, l, p, d)).collect();
    let ds: Vec<Vec<f32>> = ys.iter().zip(&xs).map(|(y, x)| y.iter().zip(x).map(|(b, a)| b - a).collect()).collect();

    // Deterministic random features (xorshift), unit-variance / sqrt(3) uniform.
    let mut seed = 0x9E3779B9u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
    };
    let f: Vec<f32> = (0..m * d).map(|_| rnd() * 0.5773503).collect();
    let phi = |x: &[f32]| -> Vec<f32> {
        (0..m).map(|j| {
            let s = tensorhive::simd::dot(&f[j * d..(j + 1) * d], x);
            let t = (0.791_885 * (s + 0.044_715 * s * s * s)).tanh();
            let g = 0.5 * s * (1.0 + t);
            s + g // leaky-ish gelu mix keeps rank high
        }).collect()
    };
    let tr: Vec<Vec<f32>> = xs[..nt].iter().map(|x| phi(x)).collect();
    let te: Vec<Vec<f32>> = xs[nt..].iter().map(|x| phi(x)).collect();

    // W = (Phi^T Phi + lam I)^-1 Phi^T D   (m x d), solved per output column.
    let mut g = vec![0.0f64; m * m];
    for (r, p) in tr.iter().enumerate() {
        for i in 0..m {
            for j in 0..m {
                g[i * m + j] += (p[i] * p[j]) as f64;
            }
        }
        let _ = r;
    }
    let lam = 1e-2 * (0..m).map(|i| g[i * m + i]).sum::<f64>() / m as f64;
    for i in 0..m {
        g[i * m + i] += lam;
    }
    let mut rhs = vec![0.0f64; m * d];
    for (r, p) in tr.iter().enumerate() {
        for i in 0..m {
            let pi = p[i] as f64;
            for j in 0..d {
                rhs[i * d + j] += pi * ds[r][j] as f64;
            }
        }
    }
    // Cholesky solve.
    let mut low = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut s = g[i * m + j];
            for k in 0..j {
                s -= low[i * m + k] * low[j * m + k];
            }
            if i == j {
                low[i * m + j] = s.max(1e-12).sqrt();
            } else {
                low[i * m + j] = s / low[j * m + j];
            }
        }
    }
    let w = (0..d).map(|j| {
        let mut v: Vec<f64> = (0..m).map(|i| rhs[i * d + j]).collect();
        for i in 0..m {
            for k in 0..i {
                v[i] -= low[i * m + k] * v[k];
            }
            v[i] /= low[i * m + i];
        }
        for i in (0..m).rev() {
            for k in (i + 1)..m {
                v[i] -= low[k * m + i] * v[k];
            }
            v[i] /= low[i * m + i];
        }
        v
    }).collect::<Vec<Vec<f64>>>();

    for (name, rows, dx) in [("train", &tr[..], &ds[..nt]), ("test", &te[..], &ds[nt..])] {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        let (mut cd, mut cxy) = (0.0f64, 0.0f64);
        let off = if name == "test" { nt } else { 0 };
        for (r, p) in rows.iter().enumerate() {
            for j in 0..d {
                let mut pred = 0.0f64;
                for i in 0..m {
                    pred += p[i] as f64 * w[j][i];
                }
                let e = dx[r][j] as f64 - pred;
                num += e * e;
                den += (dx[r][j] as f64).powi(2);
                cd += dx[r][j] as f64 * xs[off + r][j] as f64;
                cxy += (xs[off + r][j] as f64).powi(2);
            }
        }
        println!(
            "layer={l} features={m} {name}: captured={:.3} (1-||D-phiW||^2/||D||^2)  cos(D,x_in)={:.3}",
            1.0 - num / den,
            cd / (den.sqrt() * cxy.sqrt()),
        );
    }
}
