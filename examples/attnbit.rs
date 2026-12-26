//! Bitwise attention probe: is attn_batch row output bit-identical to the
//! single-token attn kernel for the same inputs? Uses the real model's head
//! geometry (qwen2.5-coder: 28 heads, 4 kv, hd 128) across positions 1..64.
//! Bitwise equality exonerates attention; divergence here is the smoking gun.

use tensorhive::cuda::Cuda;

fn pos_buf(cu: &Cuda, pos: usize) -> tensorhive::cuda::DevBuf {
    let b = cu.alloc_buf(4).unwrap();
    assert!(cu.upload_bytes(&b, &(pos as i32).to_le_bytes()));
    b
}

fn main() {
    let Some(cu) = Cuda::load() else {
        eprintln!("no cuda");
        return;
    };
    if !cu.device_ready() {
        eprintln!("cuda not ready");
        return;
    }
    // qwen2.5-coder-7b geometry
    let (nh, nkv, hd, ctx) = (28usize, 4usize, 128usize, 128usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let kc: Vec<f32> = (0..ctx * nkv * hd).map(|i| ((i as f32) * 0.031).sin() * 0.7).collect();
    let vc: Vec<f32> = (0..ctx * nkv * hd).map(|i| ((i as f32) * 0.043).cos() * 0.6).collect();
    let q: Vec<f32> = (0..nh * hd).map(|i| ((i as f32) * 0.017).sin()).collect();
    let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
    let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
    let d_q = cu.alloc_buf(q.len() * 4).unwrap();
    let d_o1 = cu.alloc_buf(q.len() * 4).unwrap();
    let d_o2 = cu.alloc_buf(q.len() * 4).unwrap();
    let d_s1 = cu.alloc_buf(nh * ctx * 4).unwrap();
    let d_s2 = cu.alloc_buf(nh * ctx * 4).unwrap();
    assert!(cu.upload(&d_k, &kc));
    assert!(cu.upload(&d_v, &vc));
    assert!(cu.upload(&d_q, &q));
    for pos in [1usize, 2, 3, 7, 15, 31, 63, 100] {
        assert!(cu.attn_dev(&d_q, &d_k, &d_v, &d_o1, &d_s1, &pos_buf(&cu, pos), nh, nkv, hd, scale, ctx));
        assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o2, &d_s2, pos, nh, nkv, hd, scale, 1, ctx, 0, 0));
        assert!(cu.sync_dev());
        let mut o1 = vec![0f32; q.len()];
        let mut o2 = vec![0f32; q.len()];
        assert!(cu.download(&d_o1, &mut o1));
        assert!(cu.download(&d_o2, &mut o2));
        let mut ndiff = 0usize;
        let mut worst = 0f32;
        let mut first = None;
        for i in 0..o1.len() {
            if o1[i].to_bits() != o2[i].to_bits() {
                ndiff += 1;
                let d = (o1[i] - o2[i]).abs();
                if first.is_none() {
                    first = Some((i, o1[i], o2[i]));
                }
                worst = worst.max(d);
            }
        }
        if ndiff == 0 {
            println!("pos {pos:3}: BIT-IDENTICAL");
        } else {
            let (i, a, b) = first.unwrap();
            println!("pos {pos:3}: {ndiff}/{} differ worst {worst:.3e} first[{i}] {a} vs {b}", o1.len());
        }
    }
}
