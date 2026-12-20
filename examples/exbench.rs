// Isolated achieved-bandwidth measurement of the production expert gemv_multi
// kernels at exact production shapes. Rotating weight copies keep them L2-cold
// like real decode. Answers: what fraction of memory peak do phase A (q4k
// gate/up) and phase B (q5k/q6k down) kernels actually achieve end-to-end?
use tensorhive::cuda::Cuda;

fn bench_shape(
    cu: &Cuda,
    klabel: &str,
    dtype: u32,
    nmat: usize,
    rows_per: usize,
    cols: usize,
    row_bytes: usize,
    bb: usize,
    copies: usize,
) {
    // weight copies rotating: each copy is nmat row-major matrices
    let mat_bytes = rows_per * row_bytes;
    let copy_bytes = nmat * mat_bytes;
    let mut wsets = Vec::new();
    for _ in 0..copies {
        let mut set = Vec::new();
        for _ in 0..nmat {
            let buf = match cu.alloc_buf(mat_bytes) {
                Some(b) => b,
                None => {
                    eprintln!("alloc fail");
                    return;
                }
            };
            // nonzero fill so dequant math is realistic — upload pattern bytes
            let host = vec![0x5au8; mat_bytes.min(1 << 20)];
            cu.upload_bytes(&buf, &host[..host.len().min(mat_bytes)]);
            set.push(buf);
        }
        wsets.push(set);
    }
    // device pointer tables per copy
    let mut tabs = Vec::new();
    for set in &wsets {
        let ptrs: Vec<u64> = set.iter().map(|b| b.ptr() as u64).collect();
        let nbytes = (nmat * 8 + 255) & !255;
        let tab = match cu.alloc_buf(nbytes.max(256)) {
            Some(b) => b,
            None => return,
        };
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, nmat * 8)
        };
        cu.upload_bytes(&tab, bytes);
        tabs.push(tab);
    }
    let xcols = cols;
    let xq = match cu.alloc_buf((xcols + 15 & !15) + 4096) {
        Some(b) => b,
        None => return,
    };
    cu.upload_bytes(&xq, &vec![3u8; 2048]);
    let y = match cu.alloc_buf(nmat * rows_per * 4 + 4096) {
        Some(b) => b,
        None => return,
    };
    let xq_sc = unsafe { xq.ptr().add((xcols + 15) & !15) };
    // warmup + measure
    let ev0 = cu.evt_new();
    let ev1 = cu.evt_new();
    let iters = 200;
    // warm
    for i in 0..8 {
        let t = &tabs[i % copies];
        cu.gemv_multi_raw(dtype, t.ptr(), rows_per, cols, row_bytes, row_bytes / bb, nmat, xq.ptr(), xq_sc, y.ptr(), 0, 0, rows_per);
    }
    cu.sync_dev();
    cu.evt_mark(ev0);
    for i in 0..iters {
        let t = &tabs[i % copies];
        cu.gemv_multi_raw(dtype, t.ptr(), rows_per, cols, row_bytes, row_bytes / bb, nmat, xq.ptr(), xq_sc, y.ptr(), 0, 0, rows_per);
    }
    cu.evt_mark(ev1);
    cu.sync_dev();
    let ms = cu.evt_ms(ev0, ev1);
    let total_bytes = copies.min(iters) as f64; // silence unused
    let _ = total_bytes;
    // bytes touched per iter: all mats once (assuming rotation covers)
    let bytes_iter = copy_bytes as f64;
    let eff_iter = if iters >= copies {
        bytes_iter // each iter reads a fresh copy until copies exhausted; after that warm — report both
    } else {
        bytes_iter
    };
    let gbs_cold = eff_iter / (ms as f64 / iters as f64 / 1000.0) / 1e9;
    eprintln!(
        "[{klabel}] {}x{}x{} dt{}: {:.2}us/iter, {:.0} GB/s (if cold), {} copies x {:.1}MB",
        nmat,
        rows_per,
        cols,
        dtype,
        ms as f64 * 1000.0 / iters as f64,
        gbs_cold,
        copies,
        copy_bytes as f64 / 1e6
    );
}

fn main() {
    let cu = match Cuda::load() {
        Some(c) => c,
        None => {
            eprintln!("no cuda");
            return;
        }
    };
    // production: embd 2048, ff 512. q4k row = cols/256*144 bytes, q5k 176, q6k 210, q8_0 cols/32*34
    // phase A routed: 16 mats x 512 rows x 2048 cols q4k (row 1152b)
    bench_shape(&cu, "phaseA-q4k-16x512x2048", 12, 16, 512, 2048, 1152, 144, 16);
    // phase B down: 8 mats x 2048 rows x 512 cols q5k (row 352b)
    bench_shape(&cu, "phaseB-q5k-8x2048x512", 13, 8, 2048, 512, 352, 176, 16);
    // phase B q6k (row 420b)
    bench_shape(&cu, "phaseB-q6k-8x2048x512", 14, 8, 2048, 512, 420, 210, 16);
    // reference: pure streaming bandwidth ceiling — big linear gemv q8_0 shape
    // (the up-projection shape known to hit higher rates)
    bench_shape(&cu, "up-q8_0-1x8192x256", 8, 1, 8192, 256, 272, 34, 16);
    // overhead separation: same kernels, 4x work per launch — launch cost
    // amortizes, kernel throughput reveals
    bench_shape(&cu, "phaseA-q4k-64x512x2048", 12, 64, 512, 2048, 1152, 144, 6);
    bench_shape(&cu, "phaseB-q5k-32x2048x512", 13, 32, 2048, 512, 352, 176, 6);
    bench_shape(&cu, "phaseB-q6k-32x2048x512", 14, 32, 2048, 512, 420, 210, 6);
}
