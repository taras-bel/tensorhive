// Microbenchmark: per-matvec-equivalent latency of the sync primitives.
// Measures launch+sync cost for a trivial kernel in a loop, mimicking the
// decode critical path's small-gemv round trips.
fn main() {
    let cu = tensorhive::cuda::Cuda::load().expect("cuda init");
    // tiny gemv resident tensor to make it realistic: use upload + raw launch is
    // complex; instead measure pure launch+sync of an empty grid via timing matvec
    // on a tiny resident matrix.
    let cols = 256usize;
    let rows = 8usize;
    // Q8_0 weights: rows*rb bytes of zeros
    let rb = cols / 32 * 34;
    let w = vec![0u8; rows * rb];
    let x = vec![0.1f32; cols];
    // warm
    for _ in 0..50 {
        let _ = cu.matvec("bench", rows, cols, tensorhive::quant::GGML_TYPE_Q8_0, &w, &x);
    }
    let n = 200usize;
    let t = std::time::Instant::now();
    for _ in 0..n {
        let _ = cu.matvec("bench", rows, cols, tensorhive::quant::GGML_TYPE_Q8_0, &w, &x);
    }
    let per = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    println!("full matvec round trip (rows {rows}): {per:.1} us/call");

    // bigger one for comparison
    let rows2 = 2048usize;
    let w2 = vec![0u8; rows2 * rb];
    for _ in 0..20 {
        let _ = cu.matvec("bench2", rows2, cols, tensorhive::quant::GGML_TYPE_Q8_0, &w2, &x);
    }
    let t = std::time::Instant::now();
    for _ in 0..n {
        let _ = cu.matvec("bench2", rows2, cols, tensorhive::quant::GGML_TYPE_Q8_0, &w2, &x);
    }
    let per = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    println!("full matvec round trip (rows {rows2}): {per:.1} us/call");

    // sync-only floor: sync_dev back to back
    let t = std::time::Instant::now();
    for _ in 0..n {
        cu.sync_dev_public();
    }
    let per = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    println!("empty device sync: {per:.1} us/call");
}
