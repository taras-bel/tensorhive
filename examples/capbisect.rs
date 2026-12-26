// CUDA graph capture bisection: which primitive invalidates stream capture
// with rc=901? Each primitive is warmed once outside capture, then captured
// in isolation. Positive control (sync memcpy inside capture) must fail;
// negative control (empty capture) must pass — otherwise the harness itself
// is broken.
use std::path::Path;
use tensorhive::cuda::Cuda;

fn main() {
    let cu = match Cuda::load() {
        Some(c) if c.device_ready() => c,
        _ => {
            println!("no cuda");
            return;
        }
    };
    if !cu.graphs_available() {
        println!("graphs unavailable on this driver");
        return;
    }
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "C:/Users/user/AppData/Local/Temp/llmtest/qwen3-06-q8.gguf".into());
    let g = tensorhive::gguf::Gguf::open(Path::new(&model_path)).expect("gguf");

    // qwen3-0.6B geometry: embd 1024, heads 16x128, kv 8x128, ff 3072.
    let es = 1024usize;
    let nhd = 16 * 128;
    let nkd = 8 * 128;
    let ctx = 256usize;
    let batch = 1usize;

    let x = cu.alloc_buf(batch * es * 4).unwrap();
    let normw = cu.alloc_buf(es * 4).unwrap();
    let norm = cu.alloc_buf(batch * es * 4).unwrap();
    let q = cu.alloc_buf(batch * nhd * 4).unwrap();
    let k = cu.alloc_buf(batch * nkd * 4).unwrap();
    let v = cu.alloc_buf(batch * nkd * 4).unwrap();
    let att = cu.alloc_buf(batch * nhd * 4).unwrap();
    let pos = cu.alloc_buf(batch * 4).unwrap();
    let tbl = cu.alloc_buf(64 * 4).unwrap();
    let kc = cu.alloc_buf(2 * nkd * ctx * 4).unwrap();
    let vc = cu.alloc_buf(2 * nkd * ctx * 4).unwrap();
    let kscr = cu.alloc_buf(nkd * ctx * 4).unwrap();
    let scores = cu.alloc_buf(16 * ctx * 4).unwrap();
    let vscr = cu.alloc_buf(nkd * ctx * 4).unwrap();
    cu.upload(&x, &vec![0.01f32; batch * es]);
    cu.upload(&normw, &vec![1.0f32; es]);
    let posv: Vec<u8> = 5i32.to_le_bytes().to_vec();
    cu.upload_bytes(&pos, &posv);
    let mut tblv = Vec::new();
    for i in 0..64i32 {
        tblv.extend_from_slice(&0i32.to_le_bytes());
        let _ = i;
    }
    cu.upload_bytes(&tbl, &tblv);

    // A real weight tensor for the GEMV probe.
    let t = g.tensors.iter().find(|t| t.name == "blk.0.attn_q.weight").expect("attn_q");
    let wdata = g.tensor_bytes(t).expect("bytes");
    let cols = t.dims[0] as usize;
    let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
    let wout = cu.alloc_buf(batch * rows * 4).unwrap();
    let xin = cu.alloc_buf(batch * cols * 4).unwrap();
    cu.upload(&xin, &vec![0.01f32; batch * cols]);
    let _ = cu.sync_dev();

    // Capture wrapper: warmup closure, then capture closure, report.
    let probe = |label: &str, mut warm: Box<dyn FnMut()>, mut cap: Box<dyn FnMut()>| {
        warm();
        let _ = cu.sync_dev();
        let _guard = cu.capture_lock();
        if !cu.begin_capture() {
            println!("{label}: BEGIN FAIL");
            return;
        }
        cap();
        let st = cu.capture_status();
        match cu.end_capture_instantiate() {
            Some(_) => println!("{label}: capture OK (status-in-cap {st})"),
            None => println!("{label}: capture INVALIDATED (status-in-cap {st})"),
        }
    };

    // Negative control: empty capture must succeed.
    probe("empty", Box::new(|| {}), Box::new(|| {}));

    // Positive control: synchronous memcpy inside capture must fail.
    probe(
        "posctl-syncmemcpy",
        Box::new(|| {}),
        Box::new(|| {
            cu.upload_bytes(&pos, &7i32.to_le_bytes());
        }),
    );

    probe(
        "rmsnorm_batch",
        Box::new(|| {
            cu.rmsnorm_batch(&x, &normw, &norm, es, batch, 1e-6);
        }),
        Box::new(|| {
            cu.rmsnorm_batch(&x, &normw, &norm, es, batch, 1e-6);
        }),
    );

    probe(
        "rmsnorm_add_dev",
        Box::new(|| {
            cu.rmsnorm_add_dev(&x, &norm, &normw, &norm, es, 1e-6);
        }),
        Box::new(|| {
            cu.rmsnorm_add_dev(&x, &norm, &normw, &norm, es, 1e-6);
        }),
    );

    probe(
        "add_batch",
        Box::new(|| {
            cu.add_batch(&x, &norm, es, batch);
        }),
        Box::new(|| {
            cu.add_batch(&x, &norm, es, batch);
        }),
    );

    probe(
        "gemv_dev_batch(attn_q)",
        Box::new(|| {
            cu.gemv_dev_batch("blk.0.attn_q.weight", rows, cols, t.dtype, wdata, &xin, &wout, batch);
        }),
        Box::new(|| {
            cu.gemv_dev_batch("blk.0.attn_q.weight", rows, cols, t.dtype, wdata, &xin, &wout, batch);
        }),
    );

    probe(
        "rope_batch_pos",
        Box::new(|| {
            cu.rope_batch_pos(&q, &k, &pos, 16, 8, 128, 500000.0, batch, true, (0, 1.0, 0.0, 0.0, 1.0));
        }),
        Box::new(|| {
            cu.rope_batch_pos(&q, &k, &pos, 16, 8, 128, 500000.0, batch, true, (0, 1.0, 0.0, 0.0, 1.0));
        }),
    );

    probe(
        "kv_store_paged_batch",
        Box::new(|| {
            cu.kv_store_paged_batch(&k, &v, &kc, &vc, &pos, &tbl, 64, 8, 128, batch, 4);
        }),
        Box::new(|| {
            cu.kv_store_paged_batch(&k, &v, &kc, &vc, &pos, &tbl, 64, 8, 128, batch, 4);
        }),
    );

    probe(
        "kv_gather_paged",
        Box::new(|| {
            cu.kv_gather_paged(&kc, &vc, &kscr, &vscr, &tbl, ctx, 8, 128, 4, 0);
        }),
        Box::new(|| {
            cu.kv_gather_paged(&kc, &vc, &kscr, &vscr, &tbl, ctx, 8, 128, 4, 0);
        }),
    );

    probe(
        "attn_paged_batch",
        Box::new(|| {
            cu.attn_paged_batch(&q, &kc, &vc, &att, &scores, &pos, &tbl, 64, 16, 8, 128, 0.088388, batch, ctx, 4, 0);
        }),
        Box::new(|| {
            cu.attn_paged_batch(&q, &kc, &vc, &att, &scores, &pos, &tbl, 64, 16, 8, 128, 0.088388, batch, ctx, 4, 0);
        }),
    );

    probe(
        "rmsnorm_heads_dev",
        Box::new(|| {
            cu.rmsnorm_heads_dev(&q, &normw, 16, 128, 1e-6);
        }),
        Box::new(|| {
            cu.rmsnorm_heads_dev(&q, &normw, 16, 128, 1e-6);
        }),
    );

    probe(
        "silu_mul_batch",
        Box::new(|| {
            cu.silu_mul_batch(&k, &v, &v, nkd, batch);
        }),
        Box::new(|| {
            cu.silu_mul_batch(&k, &v, &v, nkd, batch);
        }),
    );

    // Full-depth chain: every primitive of a dense qwen3 layer repeated for
    // 28 layers inside ONE capture — probes scale effects individual probes
    // cannot see.
    let chain = |cu: &Cuda| {
        for _ in 0..28 {
            cu.rmsnorm_batch(&x, &normw, &norm, es, batch, 1e-6);
            cu.gemv_dev_batch("blk.0.attn_q.weight", rows, cols, t.dtype, wdata, &xin, &wout, batch);
            cu.rmsnorm_heads_dev(&q, &normw, 16, 128, 1e-6);
            cu.rope_batch_pos(&q, &k, &pos, 16, 8, 128, 500000.0, batch, true, (0, 1.0, 0.0, 0.0, 1.0));
            cu.kv_store_paged_batch(&k, &v, &kc, &vc, &pos, &tbl, 64, 8, 128, batch, 4);
            cu.kv_gather_paged(&kc, &vc, &kscr, &vscr, &tbl, ctx, 8, 128, 4, 0);
            cu.attn_paged_batch(&q, &kc, &vc, &att, &scores, &pos, &tbl, 64, 16, 8, 128, 0.088388, batch, ctx, 4, 0);
            cu.rmsnorm_add_dev(&x, &norm, &normw, &norm, es, 1e-6);
            cu.silu_mul_batch(&k, &v, &v, nkd, batch);
            cu.add_batch(&x, &norm, es, batch);
        }
    };
    probe(
        "chain-28layers",
        Box::new(|| {
            cu.rmsnorm_batch(&x, &normw, &norm, es, batch, 1e-6);
            cu.gemv_dev_batch("blk.0.attn_q.weight", rows, cols, t.dtype, wdata, &xin, &wout, batch);
            cu.rmsnorm_heads_dev(&q, &normw, 16, 128, 1e-6);
            cu.rope_batch_pos(&q, &k, &pos, 16, 8, 128, 500000.0, batch, true, (0, 1.0, 0.0, 0.0, 1.0));
            cu.kv_store_paged_batch(&k, &v, &kc, &vc, &pos, &tbl, 64, 8, 128, batch, 4);
            cu.kv_gather_paged(&kc, &vc, &kscr, &vscr, &tbl, ctx, 8, 128, 4, 0);
            cu.attn_paged_batch(&q, &kc, &vc, &att, &scores, &pos, &tbl, 64, 16, 8, 128, 0.088388, batch, ctx, 4, 0);
            cu.silu_mul_batch(&k, &v, &v, nkd, batch);
        }),
        Box::new(|| chain(&cu)),
    );

    probe(
        "stream_query(flush)",
        Box::new(|| {
            cu.flush_stream();
        }),
        Box::new(|| {
            cu.flush_stream();
        }),
    );

    probe(
        "evt_mark",
        Box::new(|| {
            let e = cu.evt_new();
            cu.evt_mark(e);
        }),
        Box::new(|| {
            let e = cu.evt_new();
            cu.evt_mark(e);
        }),
    );
}
