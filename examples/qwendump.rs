// Dump all model tensors as raw f32 files for the numpy reference forward.
// Usage: qwendump <model.gguf> <outdir>
use std::io::Write;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let outdir = &args[2];
    std::fs::create_dir_all(outdir).unwrap();
    let filt = args.get(3).cloned();
    let model = tensorhive::model::Model::open(&std::path::PathBuf::from(path)).unwrap();
    let cfg = &model.cfg;
    eprintln!("arch {} layers {} embd {} heads {}/{} ffn {} theta {} eps {} vocab {}",
        cfg.arch, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.n_ff,
        cfg.rope_theta, cfg.eps, cfg.vocab);
    // write config as json-ish
    let mut cf = std::fs::File::create(format!("{outdir}/config.txt")).unwrap();
    writeln!(cf, "arch {}", cfg.arch).unwrap();
    writeln!(cf, "n_layer {}", cfg.n_layer).unwrap();
    writeln!(cf, "n_embd {}", cfg.n_embd).unwrap();
    writeln!(cf, "n_head {}", cfg.n_head).unwrap();
    writeln!(cf, "n_head_kv {}", cfg.n_head_kv).unwrap();
    writeln!(cf, "n_ff {}", cfg.n_ff).unwrap();
    writeln!(cf, "rope_theta {}", cfg.rope_theta).unwrap();
    writeln!(cf, "eps {}", cfg.eps).unwrap();
    writeln!(cf, "vocab {}", cfg.vocab).unwrap();
    writeln!(cf, "key_len {:?}", cfg.key_len).unwrap();
    writeln!(cf, "value_len {:?}", cfg.value_len).unwrap();
    // dump every tensor as <name>.f32 with a dims sidecar
    for t in &model.gguf.tensors {
        if let Some(f) = &filt {
            if !t.name.contains(f.as_str()) { continue; }
        }
        let bytes = model.gguf.tensor_bytes(t).unwrap();
        let n: usize = t.dims.iter().product::<u64>() as usize;
        let mut buf = vec![0f32; n];
        if tensorhive::quant::dequant(t.dtype, bytes, &mut buf).is_err() {
            eprintln!("skip {} (dequant unsupported type {})", t.name, t.dtype);
            continue;
        }
        let safe = t.name.replace('.', "_");
        let mut f = std::fs::File::create(format!("{outdir}/{safe}.f32")).unwrap();
        for v in &buf {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        let mut d = std::fs::File::create(format!("{outdir}/{safe}.dims")).unwrap();
        writeln!(d, "{:?} dtype{}", t.dims, t.dtype).unwrap();
    }
    eprintln!("dumped");
}
