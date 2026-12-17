fn main() {
    let models = tensorhive_mobile_lib::models::scan_local();
    println!("scanned {} local models:", models.len());
    for m in models.iter().take(12) {
        println!("  {} [{} {}] {:.1}GB", m.name, m.arch, m.template, m.size_bytes as f64 / 1e9);
    }
}
