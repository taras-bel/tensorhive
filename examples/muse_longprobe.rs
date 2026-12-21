use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: muse_longprobe <gguf> <ids.csv> <first_pos> [last_pos]");
        std::process::exit(2);
    }
    let ids_txt = std::fs::read_to_string(&args[2]).unwrap();
    let ids: Vec<u32> = ids_txt.trim().split(',').map(|x| x.trim().parse().unwrap()).collect();
    let first: usize = args[3].parse().unwrap();
    let last: usize = args.get(4).map(|x| x.parse().unwrap()).unwrap_or(first);
    assert!(last < ids.len());
    let model = tensorhive::model::Model::open_device_shares(
        Path::new(&args[1]), tensorhive::gpu::Device::parse("cuda").unwrap(), 1.0, 0.82,
    ).expect("model");
    let vocab = model.cfg.vocab;
    let mut eng = tensorhive::engine::Engine::new(model, ids.len() + 8, false, 0).expect("engine");
    if first > 0 {
        eng.prefill_batched(&ids[..first]).expect("prefill");
    }
    print!("{{\"vocab\":{vocab},\"positions\":[");
    let mut first_out = true;
    for pos in first..=last {
        let row = eng.forward(ids[pos]).expect("forward");
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
        let top: Vec<serde_json::Value> = order.iter().take(10)
            .map(|&j| serde_json::json!([j, row[j]])).collect();
        if !first_out { print!(","); }
        first_out = false;
        print!("{{\"pos\":{pos},\"top\":{}}}", serde_json::to_string(&top).unwrap());
    }
    println!("]}}");
}
